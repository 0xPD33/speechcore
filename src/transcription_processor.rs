use parking_lot::{Mutex, RwLock};
use std::collections::HashSet;
use std::ops::Range;

/// Manual sessions between Stop and their transcript, and the ones the user cancelled.
#[derive(Debug, Default)]
pub struct SessionLedger {
    /// Stopped sessions whose transcript is not out yet, oldest first.
    awaiting: Vec<String>,
    // ponytail: a session cancelled while recording never finishes, so its id
    // stays here; one short string per cancel.
    cancelled: HashSet<String>,
    /// Wakes waiters whenever a session finishes or is cancelled.
    changed: Arc<tokio::sync::Notify>,
}

impl SessionLedger {
    pub(crate) fn stopped(&mut self, session_id: String) {
        self.awaiting.push(session_id);
    }

    /// Cancels the recording session, or else the newest one still being transcribed.
    pub(crate) fn cancel(&mut self, recording: Option<String>) -> Option<String> {
        let session_id = recording.or_else(|| self.awaiting.pop())?;
        self.cancelled.insert(session_id.clone());
        self.changed.notify_waiters();
        Some(session_id)
    }

    /// Whether the stopped session's transcript is not out yet.
    pub(crate) fn is_awaiting(&self, session_id: &str) -> bool {
        self.awaiting.iter().any(|id| id == session_id)
    }

    /// Returns a handle notified whenever a session finishes or is cancelled.
    pub(crate) fn notifier(&self) -> Arc<tokio::sync::Notify> {
        self.changed.clone()
    }

    /// Marks a session's transcript as out. Returns whether it was cancelled.
    fn finish(&mut self, session_id: &str) -> bool {
        self.awaiting.retain(|id| id != session_id);
        let cancelled = self.cancelled.remove(session_id);
        self.changed.notify_waiters();
        cancelled
    }
}
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{broadcast, mpsc};

use crate::backend::{ManualAudioPolicy, TailPadMode, TranscriptionBackend};
use crate::config::SpeechConfig;
use crate::post_processor;
use crate::real_time_transcriber::{ChunkRecord, SessionRecord};
use crate::silero_audio_processor::AudioSegment;
use crate::state::{AudioVisualizationData, BackendStatus, BackendStatusState, ProcessingState};
use crate::transcription_stats::TranscriptionStats;

/// Extract the last N words from text for use as a prompt
fn extract_prompt_context(text: &str, max_words: usize) -> String {
    let word_count = text.split_whitespace().count();
    if word_count <= max_words {
        text.to_string()
    } else {
        text.split_whitespace()
            .skip(word_count - max_words)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Shortest audio that remains after a chunk is cut.
const MIN_CHUNK_SECONDS: f32 = 2.0;
/// Shortest time between two previews; stays below the 320 ms part cadence so
/// inference delay does not skip parts.
const PREVIEW_INTERVAL: std::time::Duration = std::time::Duration::from_millis(240);
/// Real post-VAD audio needed in a preview pass before Stop may reuse it.
const PREVIEW_SETTLE_TAIL_SECONDS: f32 = 0.32;
/// Lock completed preview speech at a pause once the open window grows past this.
const PREVIEW_COMMIT_SECONDS: f32 = 8.0;
/// Audio kept after a preview anchor pause so the newest phrase keeps context.
const PREVIEW_MIN_TAIL_SECONDS: f32 = 2.0;
/// Most audio one preview pass reads when the speaker does not pause.
const PREVIEW_MAX_SECONDS: f32 = 16.0;
/// A pass longer than this ends the previews of the session.
const PREVIEW_GIVE_UP: std::time::Duration = std::time::Duration::from_secs(2);
/// Shortest pause that a chunk may be cut at.
const MIN_PAUSE_SECONDS: f32 = 0.3;
/// Shorter pause fallback used right before a forced hard cut at max chunk length.
const FALLBACK_PAUSE_SECONDS: f32 = 0.15;
/// Preferred pause length for committing a preview span into a real chunk.
const PREVIEW_COMMIT_PAUSE_SECONDS: f32 = 0.45;
/// Silence added after a chunk by default when no backend is loaded.
const TAIL_PAD_SECONDS: f32 = 0.5;
/// Upper bound on the ambient floor matched by `append_tail_pad`.
const MAX_TAIL_PAD_RMS: f32 = 0.01;

fn append_policy_tail_pad(samples: &mut Vec<f32>, mode: TailPadMode, sample_rate: usize) {
    let seconds = |s: f32| (s as f64 * sample_rate as f64).round() as usize;
    match mode {
        TailPadMode::None => {}
        TailPadMode::AmbientFloor { seconds: secs } => {
            append_tail_pad(samples, seconds(secs));
        }
        TailPadMode::Zeros { seconds: secs } => {
            let pad = seconds(secs);
            if pad > 0 {
                samples.resize(samples.len() + pad, 0.0);
            }
        }
    }
}

fn tail_pad_seconds(mode: TailPadMode) -> f32 {
    match mode {
        TailPadMode::None => 0.0,
        TailPadMode::AmbientFloor { seconds } | TailPadMode::Zeros { seconds } => seconds,
    }
}

/// Appends `pad_samples` of quiet tail matching the chunk's ambient noise floor.
/// Exact `0.0` silence creates a `-16.6` log-mel cliff in per-utterance CMVN
/// models like Parakeet when the microphone has a non-zero noise floor.
fn append_tail_pad(samples: &mut Vec<f32>, pad_samples: usize) {
    if pad_samples == 0 {
        return;
    }
    const FRAME: usize = 512;
    let mut rms: Vec<f32> = samples
        .chunks_exact(FRAME)
        .map(|frame| {
            let energy: f32 = frame.iter().map(|&x| x * x).sum();
            (energy / FRAME as f32).sqrt()
        })
        .collect();
    let floor_rms = if rms.is_empty() {
        0.0
    } else {
        let idx = rms.len() / 10;
        let (_, nth, _) = rms.select_nth_unstable_by(idx, f32::total_cmp);
        (*nth).min(MAX_TAIL_PAD_RMS)
    };
    if floor_rms < 1e-6 {
        samples.resize(samples.len() + pad_samples, 0.0);
        return;
    }
    // Sum of two uniform [-1, 1) draws has variance 2/3, so scale by sqrt(1.5).
    let scale = floor_rms * 1.5_f32.sqrt();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_unit = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32) * (2.0 / ((1u32 << 24) as f32)) - 1.0
    };
    samples.reserve(pad_samples);
    for _ in 0..pad_samples {
        samples.push((next_unit() + next_unit()) * scale);
    }
}

/// Slice start inside `carry` after dropping excess leading silence before speech.
fn speech_lead_start(speech: Option<&[Range<usize>]>, from: usize, lead_keep: usize) -> usize {
    speech
        .and_then(|ranges| ranges.iter().find(|r| r.end > from))
        .map_or(from, |first| {
            first.start.saturating_sub(lead_keep).max(from)
        })
}

/// The middles of the pauses in `0..len`, from speech ranges sorted by start:
/// the places to cut a chunk.
fn pause_points(speech: &[Range<usize>], len: usize, min_pause: usize) -> Vec<usize> {
    let mut points = Vec::new();
    let mut silence_start = 0;
    for range in speech.iter().take_while(|range| range.start < len) {
        let pause = range.start.saturating_sub(silence_start);
        if pause >= min_pause {
            points.push(silence_start + pause / 2);
        }
        silence_start = range.end;
    }
    let pause = len.saturating_sub(silence_start);
    if pause >= min_pause {
        points.push(silence_start + pause / 2);
    }
    points
}

/// Hides a phantom trailing period or comma at the live edge while speech continues.
fn trim_mid_speech_punct(word: &str) -> &str {
    let Some(stem) = word.strip_suffix(['.', ',']) else {
        return word;
    };
    if stem.chars().count() >= 2
        && stem
            .chars()
            .all(|c| c.is_alphabetic() || c == '\'' || c == '-')
    {
        stem
    } else {
        word
    }
}

/// Whether two words are the same apart from case and punctuation.
fn same_word(a: &str, b: &str) -> bool {
    fn letters(w: &str) -> impl Iterator<Item = char> + '_ {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
    }
    letters(a).eq(letters(b))
}

/// Finds where the text after `prefix` begins in `words`, tolerating small
/// word-count shifts near the boundary (e.g. "want to" <-> "wanna").
fn suffix_after_words(words: &[&str], prefix: &[&str]) -> usize {
    if prefix.is_empty() {
        return 0;
    }
    let p_len = prefix.len();
    let w_len = words.len();
    let tail_k = p_len.min(3);
    if p_len <= w_len
        && (0..tail_k).all(|i| same_word(words[p_len - tail_k + i], prefix[p_len - tail_k + i]))
    {
        return p_len;
    }
    for k in (1..=tail_k).rev() {
        let tail = &prefix[p_len - k..];
        for delta in [1isize, -1, 2, -2, 3, -3, 4, -4] {
            let end = p_len as isize + delta;
            if end < k as isize || end > w_len as isize {
                continue;
            }
            let end = end as usize;
            if (0..k).all(|i| same_word(words[end - k + i], tail[i])) {
                return end;
            }
        }
    }
    p_len.min(w_len)
}

/// Speech samples of `speech` inside `range`.
fn speech_in(speech: &[Range<usize>], range: &Range<usize>) -> usize {
    speech
        .iter()
        .map(|r| {
            r.end
                .min(range.end)
                .saturating_sub(r.start.max(range.start))
        })
        .sum()
}

/// Removes the ranges before `split` and shifts the rest to start at 0.
/// Returns the speech samples that were before `split`.
fn split_speech(speech: &mut Vec<Range<usize>>, split: usize) -> usize {
    let before = speech
        .iter()
        .map(|range| range.end.min(split).saturating_sub(range.start))
        .sum();
    speech.retain_mut(|range| {
        range.start = range.start.saturating_sub(split);
        range.end = range.end.saturating_sub(split);
        range.end > 0
    });
    before
}

/// Handles the processing of audio segments for transcription
pub struct TranscriptionProcessor {
    backend: Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
    backend_ready: Arc<AtomicBool>,
    language: Arc<RwLock<String>>,
    app_config: Arc<SpeechConfig>,
    running: Arc<AtomicBool>,
    state_notify: Option<Arc<tokio::sync::Notify>>,
    transcription_done_tx: mpsc::UnboundedSender<()>,
    transcription_stats: Arc<Mutex<TranscriptionStats>>,
    audio_visualization_data: Arc<RwLock<AudioVisualizationData>>,
    backend_status: Arc<RwLock<BackendStatus>>,
    session_ledger: Arc<Mutex<SessionLedger>>,
}

impl TranscriptionProcessor {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        backend: Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
        backend_ready: Arc<AtomicBool>,
        language: Arc<RwLock<String>>,
        app_config: Arc<SpeechConfig>,
        running: Arc<AtomicBool>,
        transcription_done_tx: mpsc::UnboundedSender<()>,
        transcription_stats: Arc<Mutex<TranscriptionStats>>,
        audio_visualization_data: Arc<RwLock<AudioVisualizationData>>,
        backend_status: Arc<RwLock<BackendStatus>>,
        session_ledger: Arc<Mutex<SessionLedger>>,
    ) -> Self {
        Self {
            backend,
            backend_ready,
            language,
            app_config,
            running,
            state_notify: None,
            transcription_done_tx,
            transcription_stats,
            audio_visualization_data,
            backend_status,
            session_ledger,
        }
    }

    pub(crate) fn with_state_notify(mut self, state_notify: Arc<tokio::sync::Notify>) -> Self {
        self.state_notify = Some(state_notify);
        self
    }

    /// Transcribe an audio segment using the backend.
    /// Optionally accepts an initial prompt for chunk continuity (whisper.cpp only; CT2 ignores it).
    /// Returns `None` on failure, after reporting the error to `backend_status`.
    #[allow(clippy::too_many_arguments)]
    fn transcribe_segment(
        backend: &Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
        segment: &AudioSegment,
        language: &str,
        app_config: &SpeechConfig,
        stats: &Arc<Mutex<TranscriptionStats>>,
        audio_visualization_data: &Arc<RwLock<AudioVisualizationData>>,
        backend_status: &RwLock<BackendStatus>,
        initial_prompt: Option<&str>,
    ) -> Option<ChunkText> {
        let log_stats_enabled = app_config.debug_config.log_stats_enabled;

        // Set processing state to transcribing
        {
            let mut audio_data = audio_visualization_data.write();
            audio_data.set_processing_state(ProcessingState::Transcribing);
        }

        if log_stats_enabled {
            tracing::info!(
                "Transcribing segment from {:.2}s to {:.2}s{}",
                segment.start_time,
                segment.end_time,
                if initial_prompt.is_some() {
                    " (with prompt)"
                } else {
                    ""
                }
            );
        }

        let start_time = Instant::now();

        let backend_arc = {
            let lock = backend.lock();
            lock.as_ref().map(Arc::clone)
        }; // lock dropped here

        let Some(backend_ref) = backend_arc.as_ref() else {
            let total_duration = start_time.elapsed();
            if log_stats_enabled {
                tracing::info!(
                    "Backend not available (checked in {:.2}s)",
                    total_duration.as_secs_f32()
                );
            }
            {
                let mut audio_data = audio_visualization_data.write();
                audio_data.set_processing_state(ProcessingState::Idle);
            }
            backend_status
                .write()
                .report_error("No model loaded; recording not transcribed");
            return None;
        };

        #[cfg(all(
            not(feature = "backend-ctranslate2"),
            not(feature = "backend-whisper-cpp"),
            not(feature = "backend-moonshine"),
            not(feature = "backend-parakeet"),
            not(feature = "backend-nemotron"),
            not(feature = "backend-granite"),
            not(feature = "backend-tinyasr")
        ))]
        {
            let _ = backend_ref;
            let _ = (language, stats, initial_prompt);
            {
                let mut audio_data = audio_visualization_data.write();
                audio_data.set_processing_state(ProcessingState::Error);
            }
            backend_status
                .write()
                .report_error("No transcription backend feature enabled");
            None
        }

        #[cfg(any(
            feature = "backend-ctranslate2",
            feature = "backend-whisper-cpp",
            feature = "backend-moonshine",
            feature = "backend-parakeet",
            feature = "backend-nemotron",
            feature = "backend-granite",
            feature = "backend-tinyasr"
        ))]
        {
            let inference_start = Instant::now();
            let segment_duration = (segment.end_time - segment.start_time) as f32;

            let infer = || {
                run_backend(
                    backend_ref,
                    &segment.samples,
                    segment.sample_rate,
                    language,
                    app_config,
                    &app_config.common_transcription_options,
                    initial_prompt,
                )
            };
            let mut result = infer();
            if segment.is_manual && result.is_err() {
                tracing::warn!("Retrying failed manual chunk");
                result = infer();
            }

            match result {
                Ok(transcription) => {
                    let inference_duration = inference_start.elapsed();
                    let total_duration = start_time.elapsed();
                    let inference_secs = inference_duration.as_secs_f32();
                    let total_secs = total_duration.as_secs_f32();

                    if let Some(mut stats_lock) = stats.try_lock() {
                        stats_lock.update(segment_duration, inference_secs, total_secs);
                    }

                    if log_stats_enabled {
                        tracing::info!(
                            "Transcription timing: Segment length: {:.2}s, Inference time: {:.2}s, Total: {:.2}s, RTF: {:.2}",
                            segment_duration, inference_secs, total_secs, inference_secs / segment_duration
                        );
                    }

                    let raw = transcription.clone();
                    let processed_transcription = post_processor::post_process_text_for_language(
                        transcription,
                        &app_config.post_process_config,
                        language,
                    );

                    {
                        let mut audio_data = audio_visualization_data.write();
                        audio_data.set_processing_state(ProcessingState::Idle);
                    }

                    Some(ChunkText {
                        raw,
                        text: processed_transcription,
                        inference_secs,
                    })
                }
                Err(e) => {
                    tracing::warn!(
                        "Transcription error after {:.2}s: {}",
                        start_time.elapsed().as_secs_f32(),
                        e
                    );
                    {
                        let mut audio_data = audio_visualization_data.write();
                        audio_data.set_processing_state(ProcessingState::Error);
                    }
                    backend_status
                        .write()
                        .report_error(format!("Transcription failed: {e}"));
                    None
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_segment(
        segment: AudioSegment,
        backend: Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
        language: String,
        app_config: Arc<SpeechConfig>,
        stats: Arc<Mutex<TranscriptionStats>>,
        audio_visualization_data: Arc<RwLock<AudioVisualizationData>>,
        backend_status: Arc<RwLock<BackendStatus>>,
        session_ledger: Arc<Mutex<SessionLedger>>,
        manual_assembly: Arc<Mutex<Option<ManualAssembly>>>,
        transcript_tx: broadcast::Sender<crate::real_time_transcriber::TranscriptionMessage>,
        log_stats_enabled: bool,
        backlog: bool,
    ) {
        let segment_info = format!(
            "Segment {:.2}s-{:.2}s",
            segment.start_time, segment.end_time
        );
        let start_time = Instant::now();
        let session_id = segment.session_id.clone();
        let partial = segment.partial;
        let ends_manual_session = segment.is_manual && !segment.partial;
        let preview_tx = transcript_tx.clone();
        let preview_session = session_id.clone();

        let processing_result = tokio::task::spawn_blocking(move || {
            if segment.is_manual {
                // Skipped while parts wait, so the preview never delays them.
                let preview = (!backlog).then_some(|(text, tentative): (String, String)| {
                    let _ = preview_tx.send(crate::real_time_transcriber::TranscriptionMessage {
                        text,
                        session_id: preview_session.clone(),
                        is_final: false,
                        tentative,
                        record: None,
                    });
                });
                Self::process_manual_part(
                    &manual_assembly,
                    segment,
                    &backend,
                    &language,
                    &app_config,
                    &stats,
                    &audio_visualization_data,
                    &backend_status,
                    preview,
                    None,
                )
            } else {
                Self::transcribe_segment(
                    &backend,
                    &segment,
                    &language,
                    &app_config,
                    &stats,
                    &audio_visualization_data,
                    &backend_status,
                    None,
                )
                .map(|chunk| (chunk.text, None))
            }
        })
        .await;

        // Checked after transcribing: Cancel may arrive while the backend runs.
        let cancelled = ends_manual_session
            && session_id
                .as_deref()
                .is_some_and(|id| session_ledger.lock().finish(id));

        match processing_result {
            Ok(Some((text, record))) if !text.is_empty() => {
                if cancelled {
                    tracing::info!("Dropping transcript of cancelled session {:?}", session_id);
                } else if let Err(e) =
                    transcript_tx.send(crate::real_time_transcriber::TranscriptionMessage {
                        text,
                        session_id,
                        is_final: true,
                        tentative: String::new(),
                        record: record.map(Arc::new),
                    })
                {
                    tracing::warn!("Failed to send transcription: {}", e);
                }
            }
            Ok(_) if !partial => tracing::info!("Transcription produced no text"),
            Ok(_) => {}
            Err(e) => tracing::warn!("Transcription worker task failed: {}", e),
        }

        if log_stats_enabled {
            tracing::info!(
                "Segment processing finished for {} in {:.2}s",
                segment_info,
                start_time.elapsed().as_secs_f32()
            );
        }
    }

    /// Spawn the streaming worker: consumes live-audio `StreamEvent`s and emits
    /// interim (`is_final = false`) transcripts for streaming-capable backends.
    /// Non-streaming backends drain events and stay silent (the segment path
    /// produces their final result as usual).
    pub fn start_streaming(
        &self,
        mut stream_rx: mpsc::Receiver<crate::real_time_transcriber::StreamEvent>,
        transcript_tx: broadcast::Sender<crate::real_time_transcriber::TranscriptionMessage>,
    ) -> tokio::task::JoinHandle<()> {
        use crate::real_time_transcriber::{StreamEvent, TranscriptionMessage};

        let backend = self.backend.clone();
        let backend_ready = self.backend_ready.clone();
        let running = self.running.clone();
        let language = self.language.clone();
        let app_config = self.app_config.clone();

        tokio::spawn(async move {
            let mut session_id: Option<String> = None;
            // Whether the current utterance's backend supports streaming.
            let mut active = false;

            while let Some(event) = stream_rx.recv().await {
                if !running.load(Ordering::Relaxed) {
                    break;
                }
                // Snapshot the loaded backend (None during (re)load).
                let backend_arc = {
                    let lock = backend.lock();
                    lock.as_ref().map(Arc::clone)
                };
                let Some(b) = backend_arc else {
                    continue;
                };
                if !backend_ready.load(Ordering::Relaxed) {
                    continue;
                }

                match event {
                    StreamEvent::Start { session_id: sid } => {
                        session_id = sid;
                        active = b.supports_streaming();
                        if active {
                            let lang = language.read().clone();
                            let cfg = app_config.clone();
                            let _ =
                                tokio::task::spawn_blocking(move || b.stream_reset(&lang, &cfg))
                                    .await;
                        }
                    }
                    StreamEvent::Chunk(samples) => {
                        if !active {
                            continue;
                        }
                        let partial =
                            tokio::task::spawn_blocking(move || b.stream_push(&samples)).await;
                        if let Ok(Ok(raw)) = partial {
                            let lang = language.read().clone();
                            let text = post_processor::finish_live_text_for_language(
                                post_processor::clean_chunk(raw, &app_config.post_process_config),
                                &app_config.post_process_config,
                                &lang,
                            );
                            if !text.is_empty() {
                                let _ = transcript_tx.send(TranscriptionMessage {
                                    text,
                                    session_id: session_id.clone(),
                                    is_final: false,
                                    tentative: String::new(),
                                    record: None,
                                });
                            }
                        }
                    }
                    StreamEvent::End => {
                        if !active {
                            continue;
                        }
                        active = false;
                        let final_partial =
                            tokio::task::spawn_blocking(move || b.stream_finish()).await;
                        if let Ok(Ok(raw)) = final_partial {
                            let lang = language.read().clone();
                            let text = post_processor::finish_live_text_for_language(
                                post_processor::clean_chunk(raw, &app_config.post_process_config),
                                &app_config.post_process_config,
                                &lang,
                            );
                            if !text.is_empty() {
                                // Interim only; the segment path emits the committed final.
                                let _ = transcript_tx.send(TranscriptionMessage {
                                    text,
                                    session_id: session_id.clone(),
                                    is_final: false,
                                    tentative: String::new(),
                                    record: None,
                                });
                            }
                        }
                    }
                }
            }
        })
    }

    pub fn start(
        &self,
        mut segment_rx: mpsc::Receiver<AudioSegment>,
        transcript_tx: broadcast::Sender<crate::real_time_transcriber::TranscriptionMessage>,
    ) -> tokio::task::JoinHandle<()> {
        let backend = self.backend.clone();
        let backend_ready = self.backend_ready.clone();
        let language = self.language.clone();
        let app_config = self.app_config.clone();
        let running = self.running.clone();
        let state_notify = self.state_notify.clone();
        let transcription_done_tx = self.transcription_done_tx.clone();
        let transcription_stats = self.transcription_stats.clone();
        let audio_visualization_data = self.audio_visualization_data.clone();
        let backend_status = self.backend_status.clone();
        let session_ledger = self.session_ledger.clone();
        let manual_assembly = Arc::new(Mutex::new(None));
        let mut skipped_session = None;

        let log_stats_enabled = app_config.debug_config.log_stats_enabled;

        // Spawn a dedicated task for transcription
        tokio::spawn(async move {
            tracing::info!("Transcription task started");

            // When recording is false, no segments are received from AudioProcessor,
            // so this task naturally idles until recording is resumed
            loop {
                let segment = if running.load(Ordering::Acquire) {
                    if let Some(ref notify) = state_notify {
                        let notified = notify.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        if !running.load(Ordering::Acquire) {
                            continue;
                        }
                        tokio::select! {
                            seg = segment_rx.recv() => match seg {
                                Some(segment) => segment,
                                None => break,
                            },
                            _ = notified => continue,
                        }
                    } else {
                        // Fallback poll when constructed without a coordinator notifier.
                        match tokio::time::timeout(
                            std::time::Duration::from_millis(100),
                            segment_rx.recv(),
                        )
                        .await
                        {
                            Ok(Some(segment)) => segment,
                            Ok(None) => break,
                            Err(_) => continue,
                        }
                    }
                } else {
                    // Before shutting down, process any remaining segments
                    match segment_rx.try_recv() {
                        Ok(segment) => segment,
                        Err(_) => break,
                    }
                };

                // Wait out a (re)load, but drop the segment when no model will come,
                // so a failed load cannot back up the audio pipeline.
                while !backend_ready.load(Ordering::Relaxed)
                    && running.load(Ordering::Relaxed)
                    && backend_status.read().state != BackendStatusState::NoModel
                {
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
                let skipped = segment.is_manual
                    && skipped_session.is_some()
                    && skipped_session == segment.session_id;
                if skipped || !backend_ready.load(Ordering::Relaxed) {
                    backend_status
                        .write()
                        .report_error("Model unavailable during recording. No transcript sent.");
                    if segment.is_manual {
                        skipped_session = segment.session_id.clone();
                        *manual_assembly.lock() = None;
                        audio_visualization_data
                            .write()
                            .set_processing_state(ProcessingState::Error);
                    }
                    if let (true, false, Some(id)) = (
                        segment.is_manual,
                        segment.partial,
                        segment.session_id.as_deref(),
                    ) {
                        session_ledger.lock().finish(id);
                    }
                    continue;
                }

                let segment_language = language.read().clone();
                Self::process_segment(
                    segment,
                    backend.clone(),
                    segment_language,
                    app_config.clone(),
                    transcription_stats.clone(),
                    audio_visualization_data.clone(),
                    backend_status.clone(),
                    session_ledger.clone(),
                    manual_assembly.clone(),
                    transcript_tx.clone(),
                    log_stats_enabled,
                    !segment_rx.is_empty(),
                )
                .await;
            }

            tracing::info!("Transcription task shutting down");
            let _ = transcription_done_tx.send(());
        })
    }

    /// Adds a manual segment to its session's assembly. Parts sent while recording
    /// are transcribed chunk by chunk as they fill up; the final segment
    /// transcribes the rest and returns the text of the whole session.
    #[allow(clippy::too_many_arguments)]
    fn process_manual_part(
        assembly: &Mutex<Option<ManualAssembly>>,
        segment: AudioSegment,
        backend: &Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
        language: &str,
        app_config: &SpeechConfig,
        stats: &Arc<Mutex<TranscriptionStats>>,
        audio_visualization_data: &Arc<RwLock<AudioVisualizationData>>,
        backend_status: &RwLock<BackendStatus>,
        preview: Option<impl Fn((String, String))>,
        policy_override: Option<ManualAudioPolicy>,
    ) -> Option<(String, Option<SessionRecord>)> {
        let mut guard = assembly.lock();
        // Sessions arrive in order, so another session's assembly belongs to a
        // session that never finished (it was cancelled).
        if guard
            .as_ref()
            .is_none_or(|current| current.session_id != segment.session_id)
        {
            *guard = Some(ManualAssembly {
                session_id: segment.session_id.clone(),
                carry: Vec::new(),
                carry_speech: Some(Vec::new()),
                texts: Vec::new(),
                raw_chunks: Vec::new(),
                failed: false,
                preview: Preview::default(),
                drained: 0,
                recording: app_config
                    .manual_mode_config
                    .record_sessions
                    .then(Recording::default),
            });
        }
        let state = guard.as_mut()?;
        if state.failed {
            if !segment.partial {
                *guard = None;
                backend_status.write().report_error(
                    "A recording chunk failed twice. No incomplete transcript was sent.",
                );
                audio_visualization_data
                    .write()
                    .set_processing_state(ProcessingState::Error);
            }
            return None;
        }
        let offset = state.carry.len();
        state.carry.extend_from_slice(&segment.samples);
        if let Some(recording) = &mut state.recording {
            recording.add(&segment, state.drained + offset);
        }
        // Once a part comes without speech ranges, speech stays unknown for the session.
        state.carry_speech = match (state.carry_speech.take(), &segment.speech) {
            (Some(mut carry), Some(speech)) => {
                carry.extend(speech.iter().map(|r| r.start + offset..r.end + offset));
                Some(carry)
            }
            _ => None,
        };

        let policy = policy_override.unwrap_or_else(|| {
            backend
                .lock()
                .as_ref()
                .map(|b| b.capabilities().manual_audio_policy)
                .unwrap_or_else(ManualAudioPolicy::legacy_global)
        });
        let chunking = !app_config.manual_mode_config.disable_chunking;
        let transcribe = |samples: Vec<f32>, prompt: Option<&str>| {
            let duration = samples.len() as f64 / segment.sample_rate as f64;
            let chunk = AudioSegment {
                samples,
                start_time: 0.0,
                end_time: duration,
                sample_rate: segment.sample_rate,
                session_id: segment.session_id.clone(),
                is_manual: true,
                partial: false,
                speech: None,
            };
            tracing::info!("Transcribing manual chunk of {:.1}s", duration);
            Self::transcribe_segment(
                backend,
                &chunk,
                language,
                app_config,
                stats,
                audio_visualization_data,
                backend_status,
                prompt,
            )
        };
        let seconds = |s: f32| (s as f64 * segment.sample_rate as f64).round() as usize;

        if chunking {
            let (target_seconds, max_seconds) = Self::chunk_seconds(backend, app_config);
            let max_chunk_samples = seconds(max_seconds);
            // Chunks cut early, at a pause, are transcribed while the user still
            // speaks, so the wait after the stop stays short at any length.
            let target_samples = seconds(target_seconds);
            let min_chunk_samples = seconds(MIN_CHUNK_SECONDS);
            // Cut only with 2 s to spare, so the rest never becomes a tiny chunk
            // that the model hallucinates on.
            while state.carry.len() >= target_samples + min_chunk_samples {
                let len = state.carry.len();
                let pauses = state
                    .carry_speech
                    .as_deref()
                    .map_or_else(Vec::new, |speech| {
                        pause_points(
                            speech,
                            len.min(max_chunk_samples),
                            seconds(MIN_PAUSE_SECONDS),
                        )
                    });
                let early = pauses
                    .iter()
                    .copied()
                    .filter(|&pause| pause >= target_samples && pause <= len - min_chunk_samples)
                    .min();
                let split = match early {
                    Some(pause) => pause,
                    // No pause yet: wait for more audio until the backend limit.
                    None if len < max_chunk_samples + min_chunk_samples => break,
                    // At the limit: the latest natural pause within it, else a shorter
                    // 150 ms dip before falling back to a hard cut.
                    None => pauses
                        .iter()
                        .copied()
                        .filter(|&pause| pause > min_chunk_samples && pause <= max_chunk_samples)
                        .max()
                        .or_else(|| {
                            state.carry_speech.as_deref().and_then(|speech| {
                                pause_points(
                                    speech,
                                    len.min(max_chunk_samples),
                                    seconds(FALLBACK_PAUSE_SECONDS),
                                )
                                .into_iter()
                                .filter(|&pause| {
                                    pause > min_chunk_samples && pause <= max_chunk_samples
                                })
                                .max()
                            })
                        })
                        .unwrap_or(max_chunk_samples),
                };
                let (lead, tail) = if policy.trim_silence {
                    let lead_keep = seconds(policy.lead_keep_secs);
                    let tail_keep = seconds(policy.tail_keep_secs);
                    let lead =
                        speech_lead_start(state.carry_speech.as_deref(), 0, lead_keep).min(split);
                    let tail = state
                        .carry_speech
                        .as_deref()
                        .and_then(|speech| {
                            speech
                                .iter()
                                .filter(|r| r.start < split)
                                .map(|r| r.end.min(split))
                                .max()
                        })
                        .map_or(split, |last_end| (last_end + tail_keep).min(split))
                        .max(lead);
                    (lead, tail)
                } else {
                    (0, split)
                };
                let start = state.drained;
                state.drained += split;
                let speech = state
                    .carry_speech
                    .as_mut()
                    .map(|speech| split_speech(speech, split));
                // Whisper-class models hallucinate "Thank you." on pure silence.
                if policy.skip_silent_chunks && speech == Some(0) {
                    state.carry.drain(..split);
                    tracing::info!(
                        "Skipping a silent chunk of {:.1}s",
                        split as f64 / segment.sample_rate as f64
                    );
                    continue;
                }
                let pad = seconds(tail_pad_seconds(policy.tail_pad));
                let mut chunk = Vec::with_capacity(tail - lead + pad);
                chunk.extend_from_slice(&state.carry[lead..tail]);
                state.carry.drain(..split);
                append_policy_tail_pad(&mut chunk, policy.tail_pad, segment.sample_rate);
                let prompt = state
                    .texts
                    .last()
                    .map(|text| extract_prompt_context(text, PROMPT_CONTEXT_WORDS));
                let Some(chunk) = transcribe(chunk, prompt.as_deref()) else {
                    state.failed = true;
                    return None;
                };
                state.add_chunk(start, split, chunk, segment.sample_rate);
            }
        }

        if segment.partial {
            let live = chunking && app_config.manual_mode_config.live_preview;
            if let Some(send) = preview.filter(|_| live) {
                if let Some(text) =
                    state.preview(backend, language, app_config, segment.sample_rate, policy)
                {
                    send(text);
                }
            }
            return None;
        }

        let mut state = guard.take()?;
        drop(guard);
        let (lead, keep) = match state.carry_speech.as_deref() {
            Some([]) if policy.skip_silent_chunks && !state.carry.is_empty() => {
                tracing::info!(
                    "Skipping a silent rest of {:.1}s",
                    state.carry.len() as f64 / segment.sample_rate as f64
                );
                state.carry.clear();
                (0, 0)
            }
            Some([first, ..]) if policy.trim_silence => {
                let lead_keep = seconds(policy.lead_keep_secs);
                let tail_keep = seconds(policy.tail_keep_secs);
                let last_end = state
                    .carry_speech
                    .as_deref()
                    .and_then(|s| s.last())
                    .map_or(state.carry.len(), |r| r.end);
                let lead = first.start.saturating_sub(lead_keep).min(state.carry.len());
                let keep = (last_end + tail_keep).min(state.carry.len()).max(lead);
                (lead, keep)
            }
            _ => (0, state.carry.len()),
        };
        if keep > lead {
            let reusable_preview = {
                let current_backend = backend.lock().as_ref().map(|b| b.backend_type());
                let speech_tail = state.carry_speech.as_deref().and_then(|speech| {
                    let last = speech.last()?;
                    let samples = speech_in(speech, &(0..keep));
                    Some((last.end, samples))
                });
                let settle_tail = seconds(PREVIEW_SETTLE_TAIL_SECONDS);
                let can_reuse = match (&state.preview.last_pass, current_backend, speech_tail) {
                    (Some(pass), Some(backend_type), Some((last_end, speech_samples))) => {
                        let greedy_matches = app_config.common_transcription_options.beam_size <= 1
                            || !backend_uses_beam_size(backend_type);
                        let tail_settled = if policy.strict_preview_reuse {
                            pass.audio_end == keep
                        } else {
                            pass.audio_end == keep || pass.audio_end >= last_end + settle_tail
                        };
                        greedy_matches
                            && pass.backend_type == backend_type
                            && pass.language == language
                            && pass.drained == state.drained
                            && pass.texts_len == state.texts.len()
                            && state.preview.anchor == state.drained
                            && state.preview.open_start == state.drained
                            && pass.audio_start == lead
                            && pass.speech_end == Some(state.drained + last_end)
                            && pass.speech_samples == speech_samples
                            && tail_settled
                    }
                    _ => false,
                };
                if can_reuse {
                    state.preview.last_pass.take()
                } else {
                    None
                }
            };
            if let Some(pass) = reusable_preview {
                let duration = (keep - lead) as f32 / segment.sample_rate as f32;
                if let Some(mut stats_lock) = stats.try_lock() {
                    stats_lock.update(duration, pass.inference_secs, 0.0);
                }
                if app_config.debug_config.log_stats_enabled {
                    tracing::info!(
                        "Reused settled preview for {:.2}s final chunk (preview: {:.2}s, stop: 0.00s)",
                        duration,
                        pass.inference_secs
                    );
                }
                let start = state.drained;
                state.add_chunk(
                    start,
                    keep,
                    ChunkText {
                        raw: pass.raw,
                        text: pass.text,
                        inference_secs: pass.inference_secs,
                    },
                    segment.sample_rate,
                );
            } else {
                let prompt = state
                    .texts
                    .last()
                    .filter(|_| chunking)
                    .map(|text| extract_prompt_context(text, PROMPT_CONTEXT_WORDS));
                let pad = seconds(tail_pad_seconds(policy.tail_pad));
                let mut rest = Vec::with_capacity(keep - lead + pad);
                rest.extend_from_slice(&state.carry[lead..keep]);
                append_policy_tail_pad(&mut rest, policy.tail_pad, segment.sample_rate);
                let chunk = transcribe(rest, prompt.as_deref())?;
                let start = state.drained;
                state.add_chunk(start, keep, chunk, segment.sample_rate);
            }
        }
        let record = state.recording.take().map(|recording| {
            let backend = backend
                .lock()
                .as_ref()
                .map_or_else(String::new, |b| b.capabilities().name.to_string());
            recording.finish(segment.sample_rate, backend, language)
        });
        // A replacement or sentence can span a cut. Never run replacements twice.
        let config = &app_config.post_process_config;
        let chunks = state
            .raw_chunks
            .into_iter()
            .map(|raw| post_processor::clean_chunk(raw, config))
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>();
        let text = post_processor::finish_text_for_language(chunks.join(" "), config, language);
        Some((text, record))
    }

    /// The chunk length to aim for and the longest audio one backend call gets.
    fn chunk_seconds(
        backend: &Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
        app_config: &SpeechConfig,
    ) -> (f32, f32) {
        let caps = backend.lock().as_ref().map(|b| b.capabilities());
        let target = app_config
            .manual_mode_config
            .chunk_duration_seconds
            .or(caps.as_ref().map(|c| c.chunk_duration))
            .unwrap_or(DEFAULT_CHUNK_SECONDS);
        match caps.and_then(|c| c.max_audio_duration) {
            // The last chunk can grow by MIN_CHUNK_SECONDS and the tail pad,
            // so the target leaves room for both below the backend limit.
            Some(max) => (target.min(max - MIN_CHUNK_SECONDS - TAIL_PAD_SECONDS), max),
            None => (target, target),
        }
    }
}

/// Chunk length when no backend is loaded.
const DEFAULT_CHUNK_SECONDS: f32 = 29.0;

/// One backend call, without the UI state, stats, and error reports of
/// `transcribe_segment`.
#[cfg_attr(
    not(any(
        feature = "backend-ctranslate2",
        feature = "backend-whisper-cpp",
        feature = "backend-moonshine",
        feature = "backend-parakeet",
        feature = "backend-nemotron",
        feature = "backend-granite",
        feature = "backend-tinyasr"
    )),
    allow(unused_variables)
)]
fn run_backend(
    backend: &TranscriptionBackend,
    samples: &[f32],
    sample_rate: usize,
    language: &str,
    app_config: &SpeechConfig,
    common_options: &crate::config::CommonTranscriptionOptions,
    initial_prompt: Option<&str>,
) -> Result<String, crate::backend::TranscriptionError> {
    let _ = (app_config, initial_prompt);
    #[cfg(feature = "backend-whisper-cpp")]
    let whisper_cpp_options = {
        let mut options = app_config.whisper_cpp_options.clone();
        if let Some(prompt) = initial_prompt.filter(|prompt| !prompt.is_empty()) {
            // Keep the configured vocabulary ahead of the chunk context.
            options.initial_prompt = Some(
                match options.initial_prompt.as_deref().filter(|v| !v.is_empty()) {
                    Some(vocabulary) => format!("{vocabulary} {prompt}"),
                    None => prompt.to_string(),
                },
            );
        }
        options
    };
    match backend {
        #[cfg(feature = "backend-ctranslate2")]
        crate::backend::TranscriptionBackend::CTranslate2(ct2_backend) => ct2_backend.transcribe(
            samples,
            language,
            common_options,
            &app_config.ctranslate2_options,
            sample_rate,
        ),
        #[cfg(feature = "backend-whisper-cpp")]
        crate::backend::TranscriptionBackend::WhisperCpp(whisper_cpp_backend) => {
            whisper_cpp_backend.transcribe(
                samples,
                language,
                common_options,
                &whisper_cpp_options,
                sample_rate,
            )
        }
        #[cfg(feature = "backend-moonshine")]
        crate::backend::TranscriptionBackend::Moonshine(moonshine_backend) => moonshine_backend
            .transcribe(
                samples,
                language,
                common_options,
                &app_config.moonshine_options,
                sample_rate,
            ),
        #[cfg(feature = "backend-parakeet")]
        crate::backend::TranscriptionBackend::Parakeet(parakeet_backend) => parakeet_backend
            .transcribe(
                samples,
                language,
                common_options,
                &app_config.parakeet_options,
                sample_rate,
            ),
        #[cfg(feature = "backend-nemotron")]
        crate::backend::TranscriptionBackend::Nemotron(nemotron_backend) => nemotron_backend
            .transcribe(
                samples,
                language,
                common_options,
                &app_config.nemotron_options,
                sample_rate,
            ),
        #[cfg(feature = "backend-granite")]
        crate::backend::TranscriptionBackend::Granite(granite_backend) => {
            granite_backend.transcribe(samples, language, common_options, sample_rate)
        }
        #[cfg(feature = "backend-tinyasr")]
        crate::backend::TranscriptionBackend::TinyAsr(tinyasr_backend) => {
            tinyasr_backend.transcribe(samples, language, common_options, sample_rate)
        }
        #[cfg(not(any(
            feature = "backend-ctranslate2",
            feature = "backend-whisper-cpp",
            feature = "backend-moonshine",
            feature = "backend-parakeet",
            feature = "backend-nemotron",
            feature = "backend-granite",
            feature = "backend-tinyasr"
        )))]
        _ => unreachable!("no transcription backend variants are enabled"),
    }
}

/// Words of the previous chunk given to whisper.cpp as context for the next one.
const PROMPT_CONTEXT_WORDS: usize = 30;

/// Audio and text of the manual session being transcribed while it records.
struct ManualAssembly {
    session_id: Option<String>,
    /// Audio not yet transcribed.
    carry: Vec<f32>,
    /// Speech ranges in `carry`. `None` when the live VAD did not run.
    carry_speech: Option<Vec<Range<usize>>>,
    texts: Vec<String>,
    raw_chunks: Vec<String>,
    failed: bool,
    preview: Preview,
    /// Session samples already cut from the front of `carry`.
    drained: usize,
    /// Kept only when `record_sessions` is on.
    recording: Option<Recording>,
}

/// Whether a backend changes decoding behavior when `beam_size > 1`.
fn backend_uses_beam_size(backend_type: crate::backend::BackendType) -> bool {
    matches!(
        backend_type,
        crate::backend::BackendType::WhisperCpp
            | crate::backend::BackendType::CTranslate2
            | crate::backend::BackendType::TinyAsr
    )
}

/// Full output of the last unsplit preview pass, reusable on Stop when unchanged.
struct PreviewPass {
    raw: String,
    text: String,
    inference_secs: f32,
    audio_start: usize,
    audio_end: usize,
    drained: usize,
    texts_len: usize,
    speech_end: Option<usize>,
    speech_samples: usize,
    backend_type: crate::backend::BackendType,
    language: String,
}

/// Live text of the session while it records.
#[derive(Default)]
struct Preview {
    /// No preview before this time, so a slow model keeps up with the audio.
    next_at: Option<Instant>,
    /// Value of `ManualAssembly::drained` when preview state was last synced.
    drained: usize,
    /// Session sample where the open preview audio starts (at or after `drained`).
    anchor: usize,
    /// Preview text locked at pauses between `drained` and `anchor`. Kept
    /// preview-only so Stop transcribes the full unsplit chunk window.
    locked_raw: Vec<String>,
    /// Session sample where the previewed audio starts.
    open_start: usize,
    /// Number of committed chunks seen by the last preview pass.
    last_raw_len: usize,
    /// Number of locked preview spans seen by the last preview pass.
    last_locked_len: usize,
    /// Session sample where the last VAD speech ended at the previous pass.
    last_speech_end: Option<usize>,
    /// Speech sample count in the preview window at the previous pass.
    last_speech_samples: usize,
    /// Carry end index transcribed by the previous preview pass (for tail settling).
    last_pass_audio_end: Option<usize>,
    /// Full unsplit output of the last preview pass, for zero-latency Stop reuse.
    last_pass: Option<PreviewPass>,
    /// Full post-processed session words from the previous preview pass.
    prev_words: Vec<String>,
    /// Confirmed words currently shown as solid in the live preview.
    stable: Vec<String>,
    /// The last stable and tentative text sent.
    sent: (String, String),
    /// A pass took too long; no more previews in this session.
    off: bool,
}

impl ManualAssembly {
    fn format_preview(
        &self,
        open_raw: &str,
        config: &crate::config::PostProcessConfig,
        language: &str,
    ) -> (usize, Vec<String>) {
        let mut chunks: Vec<String> = self
            .raw_chunks
            .iter()
            .chain(&self.preview.locked_raw)
            .map(|raw| post_processor::clean_chunk(raw.clone(), config))
            .filter(|text| !text.is_empty())
            .collect();
        let prefix_words: Vec<String> = if chunks.is_empty() {
            Vec::new()
        } else {
            post_processor::finish_live_text_for_language(chunks.join(" "), config, language)
                .split_whitespace()
                .map(str::to_owned)
                .collect()
        };
        let open_clean = post_processor::clean_chunk(open_raw.to_string(), config);
        if !open_clean.is_empty() {
            chunks.push(open_clean);
        }
        let words: Vec<String> =
            post_processor::finish_live_text_for_language(chunks.join(" "), config, language)
                .split_whitespace()
                .map(str::to_owned)
                .collect();
        let committed_len = prefix_words
            .iter()
            .zip(&words)
            .take_while(|(a, b)| same_word(a, b))
            .count();
        (committed_len, words)
    }

    /// The session text so far, and the newest words that may still change.
    /// Locks completed phrases for preview only, so inference stays bounded
    /// while the final transcript keeps the full unsplit chunk window.
    fn preview(
        &mut self,
        backend: &Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
        language: &str,
        app_config: &SpeechConfig,
        sample_rate: usize,
        policy: ManualAudioPolicy,
    ) -> Option<(String, String)> {
        let started = Instant::now();
        if self.preview.off || self.preview.next_at.is_some_and(|at| started < at) {
            return None;
        }
        let backend = backend.lock().as_ref().map(Arc::clone)?;
        let seconds = |s: f32| (s as f64 * sample_rate as f64).round() as usize;
        let first = self.preview.next_at.is_none();

        // A real chunk was committed externally: drop preview locks and sync to carry start.
        if self.preview.drained != self.drained {
            let had_slid = self.preview.open_start > self.preview.anchor;
            self.preview.drained = self.drained;
            self.preview.anchor = self.drained;
            self.preview.locked_raw.clear();
            self.preview.open_start = self.drained;
            if had_slid {
                self.preview.stable.clear();
                self.preview.prev_words.clear();
            }
            self.preview.last_speech_end = None;
            self.preview.last_speech_samples = 0;
            self.preview.last_pass_audio_end = None;
            self.preview.last_pass = None;
        }

        // Force greedy decoding for interim previews; final transcription keeps beam_size.
        let mut preview_options = app_config.common_transcription_options.clone();
        preview_options.beam_size = 1;

        let len = self.carry.len();
        let anchor_in_carry = self.preview.anchor - self.drained;
        let min_tail = seconds(PREVIEW_MIN_TAIL_SECONDS);
        let commit_trigger = seconds(PREVIEW_COMMIT_SECONDS) + min_tail;
        let lead_keep = seconds(policy.lead_keep_secs);
        let tail_keep = seconds(policy.tail_keep_secs);

        // Lock completed phrases at a VAD pause for preview only so preview
        // inference stays bounded without slicing the final chunk audio.
        let pause_commit = if len - anchor_in_carry >= commit_trigger {
            self.carry_speech.as_deref().and_then(|speech| {
                let min_commit = anchor_in_carry + seconds(4.0);
                let max_commit = len - min_tail;
                let find_pause = |min_pause: f32| {
                    pause_points(speech, len, seconds(min_pause))
                        .into_iter()
                        .filter(|&p| p >= min_commit && p <= max_commit)
                        .max()
                };
                let split = find_pause(PREVIEW_COMMIT_PAUSE_SECONDS)
                    .or_else(|| find_pause(MIN_PAUSE_SECONDS))?;
                let has_speech = !policy.skip_silent_chunks
                    || speech_in(speech, &(anchor_in_carry..split)) >= seconds(0.1);
                let (lock_start, lock_end) = if policy.trim_silence {
                    let lock_start =
                        speech_lead_start(Some(speech), anchor_in_carry, lead_keep).min(split);
                    let lock_end = speech
                        .iter()
                        .filter(|r| r.start < split && r.end > anchor_in_carry)
                        .map(|r| r.end.min(split))
                        .max()
                        .map_or(split, |last_end| (last_end + tail_keep).min(split))
                        .max(lock_start);
                    (lock_start, lock_end)
                } else {
                    (anchor_in_carry, split)
                };
                Some((split, has_speech, lock_start, lock_end))
            })
        } else {
            None
        };
        if let Some((split, has_speech, lock_start, lock_end)) = pause_commit {
            let lock_result = if has_speech {
                let pad = seconds(tail_pad_seconds(policy.tail_pad));
                let mut samples = Vec::with_capacity(lock_end - lock_start + pad);
                samples.extend_from_slice(&self.carry[lock_start..lock_end]);
                append_policy_tail_pad(&mut samples, policy.tail_pad, sample_rate);
                let prompt = self
                    .preview
                    .locked_raw
                    .last()
                    .or(self.texts.last())
                    .map(|text| extract_prompt_context(text, PROMPT_CONTEXT_WORDS));
                run_backend(
                    &backend,
                    &samples,
                    sample_rate,
                    language,
                    app_config,
                    &preview_options,
                    prompt.as_deref(),
                )
            } else {
                Ok(String::new())
            };
            if let Ok(raw) = lock_result {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    self.preview.locked_raw.push(trimmed.to_string());
                }
                self.preview.anchor = self.drained + split;
                self.preview.open_start = self.preview.anchor;
                self.preview.last_speech_end = None;
                self.preview.last_speech_samples = 0;
                self.preview.last_pass_audio_end = None;
                self.preview.last_pass = None;
            }
        }

        let len = self.carry.len();
        let anchor_in_carry = self.preview.anchor - self.drained;
        // Only a long run without a pause exceeds this; then the start is not shown.
        let from = anchor_in_carry.max(len.saturating_sub(seconds(PREVIEW_MAX_SECONDS)));
        let open_start = self.drained + from;

        // Skip re-transcribing the same audio during silent pauses after one settled
        // pass, and promote the full settled pass to solid at zero inference cost.
        if let Some(speech) = self.carry_speech.as_deref() {
            let speech_samples = speech_in(speech, &(from..len));
            let speech_end = speech
                .iter()
                .filter(|r| r.end > from)
                .map(|r| self.drained + r.end.min(len))
                .max();
            let settle_tail = seconds(PREVIEW_SETTLE_TAIL_SECONDS);
            let needs_settle = speech_samples >= seconds(0.1)
                && speech_end.is_some_and(|end| {
                    let end_in_carry = end.saturating_sub(self.drained);
                    let settled_before = self
                        .preview
                        .last_pass_audio_end
                        .is_some_and(|prev_end| prev_end >= end_in_carry + settle_tail);
                    !settled_before && len >= end_in_carry + settle_tail
                });
            if !needs_settle
                && self.preview.next_at.is_some()
                && self.preview.open_start == open_start
                && self.preview.last_raw_len == self.raw_chunks.len()
                && self.preview.last_locked_len == self.preview.locked_raw.len()
                && speech_end == self.preview.last_speech_end
                && speech_samples == self.preview.last_speech_samples
            {
                self.preview.next_at = Some(started + PREVIEW_INTERVAL);
                if self.preview.stable != self.preview.prev_words || !self.preview.sent.1.is_empty()
                {
                    self.preview.stable = self.preview.prev_words.clone();
                    let update = (self.preview.stable.join(" "), String::new());
                    if update != self.preview.sent {
                        self.preview.sent = update.clone();
                        return Some(update);
                    }
                }
                return None;
            }
            self.preview.last_speech_end = speech_end;
            self.preview.last_speech_samples = speech_samples;
        }
        self.preview.last_raw_len = self.raw_chunks.len();
        self.preview.last_locked_len = self.preview.locked_raw.len();

        let pass_started = Instant::now();
        let heard = !policy.skip_silent_chunks
            || self
                .carry_speech
                .as_deref()
                .is_none_or(|speech| speech_in(speech, &(from..len)) >= seconds(0.1));
        let open_raw = if heard {
            let (preview_start, preview_end) = if policy.trim_silence {
                let preview_start =
                    speech_lead_start(self.carry_speech.as_deref(), from, lead_keep);
                let preview_end = self
                    .carry_speech
                    .as_deref()
                    .and_then(|speech| speech.last())
                    .map(|last| (last.end + tail_keep).min(len))
                    .unwrap_or(len)
                    .max(preview_start);
                (preview_start, preview_end)
            } else {
                (from, len)
            };
            let pad = seconds(tail_pad_seconds(policy.tail_pad));
            let mut samples = Vec::with_capacity(preview_end - preview_start + pad);
            samples.extend_from_slice(&self.carry[preview_start..preview_end]);
            append_policy_tail_pad(&mut samples, policy.tail_pad, sample_rate);
            let prompt = self
                .preview
                .locked_raw
                .last()
                .or(self.texts.last())
                .map(|text| extract_prompt_context(text, PROMPT_CONTEXT_WORDS));
            match run_backend(
                &backend,
                &samples,
                sample_rate,
                language,
                app_config,
                &preview_options,
                prompt.as_deref(),
            ) {
                Ok(raw) => {
                    let inference_secs = pass_started.elapsed().as_secs_f32();
                    self.preview.last_pass_audio_end = Some(preview_end);
                    if from == 0 && self.preview.anchor == self.drained {
                        let processed = post_processor::post_process_text_for_language(
                            raw.clone(),
                            &app_config.post_process_config,
                            language,
                        );
                        self.preview.last_pass = Some(PreviewPass {
                            raw: raw.clone(),
                            text: processed,
                            inference_secs,
                            audio_start: preview_start,
                            audio_end: preview_end,
                            drained: self.drained,
                            texts_len: self.texts.len(),
                            speech_end: self.preview.last_speech_end,
                            speech_samples: self.preview.last_speech_samples,
                            backend_type: backend.backend_type(),
                            language: language.to_string(),
                        });
                    } else {
                        self.preview.last_pass = None;
                    }
                    raw
                }
                Err(e) => {
                    tracing::debug!("Preview failed: {e}");
                    self.preview.last_pass = None;
                    String::new()
                }
            }
        } else {
            self.preview.last_pass = None;
            String::new()
        };

        // The preview window slid past anchor during uninterrupted speech: reset tracking.
        let slid = open_start > self.preview.anchor;
        if self.preview.open_start != open_start {
            self.preview.open_start = open_start;
            if slid {
                self.preview.stable.clear();
                self.preview.prev_words.clear();
            }
        }

        let (committed_len, words) =
            self.format_preview(&open_raw, &app_config.post_process_config, language);
        let tentative_words: Vec<&str> = if words.is_empty() {
            self.preview.stable.clear();
            Vec::new()
        } else {
            let exact_agreed = self
                .preview
                .prev_words
                .iter()
                .zip(&words)
                .take_while(|(a, b)| a == b)
                .count();
            let loose_agreed = self
                .preview
                .prev_words
                .iter()
                .zip(&words)
                .take_while(|(a, b)| same_word(a, b))
                .count();
            // Require exact spelling near the live edge, but never let a punctuation
            // wobble stall tentative words more than 3 words behind the frontier.
            let pass_agreed = exact_agreed.max(loose_agreed.min(words.len().saturating_sub(3)));
            let agreed = pass_agreed.max(committed_len);
            let shrunk_confirmed = !self.preview.prev_words.is_empty()
                && exact_agreed == self.preview.prev_words.len()
                && exact_agreed <= words.len();
            if agreed >= self.preview.stable.len() || shrunk_confirmed {
                let mut next_stable = Vec::with_capacity(agreed);
                for (i, word) in words.iter().take(agreed).enumerate() {
                    if i < exact_agreed || i < committed_len {
                        next_stable.push(word.clone());
                    } else if let Some(old) = self
                        .preview
                        .stable
                        .get(i)
                        .filter(|old| same_word(old, word))
                    {
                        next_stable.push(old.clone());
                    } else {
                        next_stable.push(word.clone());
                    }
                }
                self.preview.stable = next_stable;
                words[agreed..].iter().map(String::as_str).collect()
            } else {
                // Hold the shown solid prefix for one pass against single-pass glitches;
                // if the revision persists on the next pass, `exact_agreed` accepts it.
                let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
                let stable_refs: Vec<&str> =
                    self.preview.stable.iter().map(String::as_str).collect();
                let rest_start = suffix_after_words(&word_refs, &stable_refs);
                word_refs[rest_start..].to_vec()
            }
        };
        let text = self.preview.stable.join(" ");
        let settle_tail = seconds(PREVIEW_SETTLE_TAIL_SECONDS);
        let settled = self.preview.last_speech_end.is_some_and(|end| {
            let end_in_carry = end.saturating_sub(self.drained);
            len >= end_in_carry + settle_tail
        });
        let tentative = if settled || tentative_words.is_empty() {
            tentative_words.join(" ")
        } else {
            let last_idx = tentative_words.len() - 1;
            tentative_words
                .iter()
                .enumerate()
                .map(|(i, &w)| {
                    if i == last_idx {
                        trim_mid_speech_punct(w)
                    } else {
                        w
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        self.preview.prev_words = words;

        let open_cost = pass_started.elapsed();
        let total_cost = started.elapsed();
        self.preview.next_at = Some(started + PREVIEW_INTERVAL.max(2 * total_cost));
        if first {
            tracing::info!(
                "Live preview: first pass took {} ms",
                total_cost.as_millis()
            );
        }
        // Stop waits for a running pass, so a slow model must not keep previewing.
        if open_cost > PREVIEW_GIVE_UP {
            self.preview.off = true;
            tracing::info!(
                "Live preview: off for this session, a pass took {} ms",
                open_cost.as_millis()
            );
        }
        let update = (text, tentative);
        if update == self.preview.sent {
            return None;
        }
        self.preview.sent = update.clone();
        Some(update)
    }

    /// Keeps a transcribed chunk that starts `start` samples into the session.
    fn add_chunk(&mut self, start: usize, len: usize, chunk: ChunkText, sample_rate: usize) {
        let raw = chunk.raw.trim();
        if !raw.is_empty() {
            self.raw_chunks.push(raw.to_string());
        }
        let text = chunk.text.trim().to_string();
        if let Some(recording) = &mut self.recording {
            let at = |sample: usize| sample as f64 / sample_rate as f64;
            recording.chunks.push(ChunkRecord {
                start: at(start),
                end: at(start + len),
                raw_text: chunk.raw,
                text: text.clone(),
                inference_secs: chunk.inference_secs,
            });
        }
        if !text.is_empty() {
            self.texts.push(text);
        }
    }
}

/// The text of one backend call.
struct ChunkText {
    raw: String,
    text: String,
    inference_secs: f32,
}

/// The audio and chunks of a session, kept for its `SessionRecord`.
struct Recording {
    audio: Vec<i16>,
    /// Speech ranges in session samples. `None` once a part came without them.
    speech: Option<Vec<Range<usize>>>,
    chunks: Vec<ChunkRecord>,
}

impl Default for Recording {
    fn default() -> Self {
        Self {
            audio: Vec::new(),
            speech: Some(Vec::new()),
            chunks: Vec::new(),
        }
    }
}

impl Recording {
    /// Adds a part that starts `at` samples into the session.
    fn add(&mut self, segment: &AudioSegment, at: usize) {
        self.audio.extend(
            segment
                .samples
                .iter()
                .map(|s| (s * 32767.0).clamp(-32768.0, 32767.0) as i16),
        );
        match (&mut self.speech, &segment.speech) {
            (Some(all), Some(part)) => {
                for range in part {
                    let range = range.start + at..range.end + at;
                    // A range that crosses a part end comes in both parts.
                    match all.last_mut() {
                        Some(last) if last.end >= range.start => last.end = last.end.max(range.end),
                        _ => all.push(range),
                    }
                }
            }
            _ => self.speech = None,
        }
    }

    fn finish(self, sample_rate: usize, backend: String, language: &str) -> SessionRecord {
        let at = |sample: usize| sample as f64 / sample_rate as f64;
        SessionRecord {
            audio: self.audio,
            sample_rate: sample_rate as u32,
            backend,
            language: language.to_string(),
            speech: self
                .speech
                .map(|speech| speech.iter().map(|r| (at(r.start), at(r.end))).collect()),
            chunks: self.chunks,
        }
    }
}

/// Result of replaying a recording through the real manual-mode pipeline.
#[derive(Debug, Clone)]
pub struct ManualPipelineEvalResult {
    /// Final post-processed transcript.
    pub text: String,
    /// Detailed session record (chunks, raw texts, VAD speech ranges).
    pub record: Option<SessionRecord>,
    /// Live preview updates emitted while simulated parts arrived.
    pub preview_updates: Vec<(String, String)>,
    /// Wall time for the entire simulated session (VAD + parts + Stop).
    pub total_secs: f32,
    /// Wall time spent specifically in the final Stop flush.
    pub stop_latency_secs: f32,
}

/// Replays mono 16 kHz PCM audio through the exact manual-mode pipeline
/// (`SileroVad::speech_frames` + 320 ms manual parts + `ManualAssembly` +
/// optional live preview + post-processing).
///
/// Pass `policy_override = Some(ManualAudioPolicy::legacy_global())` to A/B
/// compare the legacy global pipeline against a backend's adaptive policy on
/// identical audio and model weights.
pub fn replay_manual_session(
    backend: Arc<TranscriptionBackend>,
    vad: &mut crate::silero_audio_processor::SileroVad,
    samples: &[f32],
    sample_rate: usize,
    language: &str,
    config: &SpeechConfig,
    policy_override: Option<ManualAudioPolicy>,
) -> ManualPipelineEvalResult {
    const PART_SAMPLES: usize = 5120;
    const CAPTURE_BUFFER: usize = 1024;
    const VAD_FRAME: usize = 512;

    let started = Instant::now();
    vad.reset();

    let mut eval_config = config.clone();
    eval_config.manual_mode_config.record_sessions = true;

    let backend_slot = Arc::new(Mutex::new(Some(backend)));
    let stats = Arc::new(Mutex::new(TranscriptionStats::new()));
    let viz = Arc::new(RwLock::new(AudioVisualizationData::with_capacity(
        CAPTURE_BUFFER,
    )));
    let status = Arc::new(RwLock::new(BackendStatus::new(
        String::new(),
        eval_config.general_config.model.clone(),
    )));
    let assembly: Mutex<Option<ManualAssembly>> = Mutex::new(None);
    let preview_updates = Mutex::new(Vec::<(String, String)>::new());

    let mut vad_ranges: Vec<Range<usize>> = Vec::new();
    let mut vad_frames_done: usize = 0;
    let mut part_start: usize = 0;
    let mut offset: usize = 0;

    let mut feed_part =
        |part_samples: &[f32], partial: bool| -> Option<(String, Option<SessionRecord>)> {
            for chunk in part_samples.chunks(CAPTURE_BUFFER) {
                if let Ok(frames) = vad.speech_frames(chunk) {
                    let base = vad_frames_done * VAD_FRAME;
                    for (i, &speaking) in frames.iter().enumerate() {
                        if speaking {
                            let range = base + i * VAD_FRAME..base + (i + 1) * VAD_FRAME;
                            match vad_ranges.last_mut() {
                                Some(last) if last.end == range.start => last.end = range.end,
                                _ => vad_ranges.push(range),
                            }
                        }
                    }
                    vad_frames_done += frames.len();
                }
            }

            let start = part_start;
            let end = start + part_samples.len();
            part_start = end;
            let mut part_speech = Vec::new();
            vad_ranges.retain_mut(|range| {
                if range.start < end {
                    part_speech.push(range.start.max(start) - start..range.end.min(end) - start);
                }
                range.start = range.start.max(end);
                range.end > end
            });

            // Simulate 320 ms elapsed between parts so offline replay exercises live preview
            // cadence without wall-clock sleeps.
            if partial && eval_config.manual_mode_config.live_preview {
                if let Some(state) = assembly.lock().as_mut() {
                    if state.preview.next_at.is_some() {
                        state.preview.next_at = Some(Instant::now());
                    }
                }
            }

            let seg = AudioSegment {
                samples: part_samples.to_vec(),
                start_time: 0.0,
                end_time: part_samples.len() as f64 / sample_rate as f64,
                sample_rate,
                session_id: Some("eval".to_string()),
                is_manual: true,
                partial,
                speech: Some(part_speech),
            };
            let preview_cb = eval_config.manual_mode_config.live_preview.then_some(|u| {
                preview_updates.lock().push(u);
            });
            TranscriptionProcessor::process_manual_part(
                &assembly,
                seg,
                &backend_slot,
                language,
                &eval_config,
                &stats,
                &viz,
                &status,
                preview_cb,
                policy_override,
            )
        };

    while offset + PART_SAMPLES <= samples.len() {
        feed_part(&samples[offset..offset + PART_SAMPLES], true);
        offset += PART_SAMPLES;
    }

    let stop_started = Instant::now();
    let final_res = feed_part(&samples[offset..], false);
    let stop_latency_secs = stop_started.elapsed().as_secs_f32();
    let (text, record) = final_res.unwrap_or_else(|| (String::new(), None));

    ManualPipelineEvalResult {
        text,
        record,
        preview_updates: preview_updates.into_inner(),
        total_secs: started.elapsed().as_secs_f32(),
        stop_latency_secs,
    }
}
