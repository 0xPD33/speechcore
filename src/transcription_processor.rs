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
}

impl SessionLedger {
    pub(crate) fn stopped(&mut self, session_id: String) {
        self.awaiting.push(session_id);
    }

    /// Cancels the recording session, or else the newest one still being transcribed.
    pub(crate) fn cancel(&mut self, recording: Option<String>) -> Option<String> {
        let session_id = recording.or_else(|| self.awaiting.pop())?;
        self.cancelled.insert(session_id.clone());
        Some(session_id)
    }

    /// Whether the stopped session's transcript is not out yet.
    pub(crate) fn is_awaiting(&self, session_id: &str) -> bool {
        self.awaiting.iter().any(|id| id == session_id)
    }

    /// Marks a session's transcript as out. Returns whether it was cancelled.
    fn finish(&mut self, session_id: &str) -> bool {
        self.awaiting.retain(|id| id != session_id);
        self.cancelled.remove(session_id)
    }
}
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{broadcast, mpsc};

use crate::backend::TranscriptionBackend;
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
/// Shortest time between two previews, and the most audio one preview reads.
const PREVIEW_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);
const PREVIEW_MAX_SECONDS: f32 = 25.0;
/// A pass longer than this ends the previews of the session.
const PREVIEW_GIVE_UP: std::time::Duration = std::time::Duration::from_secs(2);
/// With live text, chunks aim for this length, so each preview pass stays short.
const LIVE_CHUNK_SECONDS: f32 = 20.0;
/// Shortest pause that a chunk may be cut at.
const MIN_PAUSE_SECONDS: f32 = 0.3;
/// Silence added after the last chunk of a session: models such as Parakeet
/// drop a word that ends right at the end of the audio.
const TAIL_PAD_SECONDS: f32 = 0.5;
/// Audio kept after the last speech of a session; the silence after it is dropped.
const TAIL_KEEP_SECONDS: f32 = 1.0;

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

/// Whether two words are the same apart from case and punctuation.
fn same_word(a: &str, b: &str) -> bool {
    let letters = |w: &str| {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    letters(a) == letters(b)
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
            transcription_done_tx,
            transcription_stats,
            audio_visualization_data,
            backend_status,
            session_ledger,
        }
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
            not(feature = "backend-parakeet")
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
            feature = "backend-parakeet"
        ))]
        {
            let inference_start = Instant::now();
            let segment_duration = (segment.end_time - segment.start_time) as f32;

            let result = run_backend(
                backend_ref,
                &segment.samples,
                segment.sample_rate,
                language,
                app_config,
                initial_prompt,
            );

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
                        tracing::info!("Transcription (raw): '{}'", transcription);
                    }

                    let raw = transcription.clone();
                    let processed_transcription = post_processor::post_process_text(
                        transcription,
                        &app_config.post_process_config,
                    );

                    if log_stats_enabled {
                        tracing::info!("Transcription (processed): '{}'", processed_transcription);
                    }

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
                            let opts = app_config.nemotron_options.clone();
                            let _ =
                                tokio::task::spawn_blocking(move || b.stream_reset(&lang, &opts))
                                    .await;
                        }
                    }
                    StreamEvent::Chunk(samples) => {
                        if !active {
                            continue;
                        }
                        let partial =
                            tokio::task::spawn_blocking(move || b.stream_push(&samples)).await;
                        if let Ok(Ok(text)) = partial {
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
                        if let Ok(Ok(text)) = final_partial {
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
        let transcription_done_tx = self.transcription_done_tx.clone();
        let transcription_stats = self.transcription_stats.clone();
        let audio_visualization_data = self.audio_visualization_data.clone();
        let backend_status = self.backend_status.clone();
        let session_ledger = self.session_ledger.clone();
        let manual_assembly = Arc::new(Mutex::new(None));

        let log_stats_enabled = app_config.debug_config.log_stats_enabled;

        // Spawn a dedicated task for transcription
        tokio::spawn(async move {
            tracing::info!("Transcription task started");

            // When recording is false, no segments are received from AudioProcessor,
            // so this task naturally idles until recording is resumed
            loop {
                let segment = if running.load(Ordering::Relaxed) {
                    // Wakes up to notice shutdown; the senders outlive this task.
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
                if !backend_ready.load(Ordering::Relaxed) {
                    backend_status
                        .write()
                        .report_error("No model loaded; recording not transcribed");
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
                preview: Preview::default(),
                drained: 0,
                recording: app_config
                    .manual_mode_config
                    .record_sessions
                    .then(Recording::default),
            });
        }
        let state = guard.as_mut()?;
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
                    // At the limit: the latest natural pause within it, else a hard cut.
                    None => pauses
                        .iter()
                        .copied()
                        .filter(|&pause| pause > min_chunk_samples && pause <= max_chunk_samples)
                        .max()
                        .unwrap_or(max_chunk_samples),
                };
                let chunk: Vec<f32> = state.carry.drain(..split).collect();
                let start = state.drained;
                state.drained += split;
                let speech = state
                    .carry_speech
                    .as_mut()
                    .map(|speech| split_speech(speech, split));
                // Silence makes models write "Thank you." or "[BLANK_AUDIO]".
                if speech == Some(0) {
                    tracing::info!(
                        "Skipping a silent chunk of {:.1}s",
                        split as f64 / segment.sample_rate as f64
                    );
                    continue;
                }
                let prompt = state
                    .texts
                    .last()
                    .map(|text| extract_prompt_context(text, PROMPT_CONTEXT_WORDS));
                if let Some(chunk) = transcribe(chunk, prompt.as_deref()) {
                    state.add_chunk(start, split, chunk, segment.sample_rate);
                }
            }
        }

        if segment.partial {
            let live = chunking && app_config.manual_mode_config.live_preview;
            if let Some(send) = preview.filter(|_| live) {
                if let Some(text) =
                    state.preview(backend, language, app_config, segment.sample_rate)
                {
                    send(text);
                }
            }
            return None;
        }

        let mut state = guard.take()?;
        drop(guard);
        match state.carry_speech.as_deref() {
            Some([]) if !state.carry.is_empty() => {
                tracing::info!(
                    "Skipping a silent rest of {:.1}s",
                    state.carry.len() as f64 / segment.sample_rate as f64
                );
                state.carry.clear();
            }
            Some([.., last]) => {
                let keep = last.end + seconds(TAIL_KEEP_SECONDS);
                state.carry.truncate(keep);
            }
            _ => {}
        }
        if !state.carry.is_empty() {
            let prompt = state
                .texts
                .last()
                .filter(|_| chunking)
                .map(|text| extract_prompt_context(text, PROMPT_CONTEXT_WORDS));
            let mut rest = std::mem::take(&mut state.carry);
            let len = rest.len();
            rest.resize(len + seconds(TAIL_PAD_SECONDS), 0.0);
            if let Some(chunk) = transcribe(rest, prompt.as_deref()) {
                let start = state.drained;
                state.add_chunk(start, len, chunk, segment.sample_rate);
            }
        }
        let record = state.recording.take().map(|recording| {
            let backend = backend
                .lock()
                .as_ref()
                .map_or_else(String::new, |b| b.capabilities().name.to_string());
            recording.finish(segment.sample_rate, backend, language)
        });
        Some((state.texts.join(" "), record))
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
        // The preview reads the whole next chunk on each pass.
        let preview = app_config.manual_mode_config.live_preview
            && !caps.as_ref().is_some_and(|c| c.supports_streaming);
        let target = if preview {
            target.min(LIVE_CHUNK_SECONDS)
        } else {
            target
        };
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
        feature = "backend-nemotron"
    )),
    allow(unused_variables)
)]
fn run_backend(
    backend: &TranscriptionBackend,
    samples: &[f32],
    sample_rate: usize,
    language: &str,
    app_config: &SpeechConfig,
    initial_prompt: Option<&str>,
) -> Result<String, crate::backend::TranscriptionError> {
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
            &app_config.common_transcription_options,
            &app_config.ctranslate2_options,
            sample_rate,
        ),
        #[cfg(feature = "backend-whisper-cpp")]
        crate::backend::TranscriptionBackend::WhisperCpp(whisper_cpp_backend) => {
            whisper_cpp_backend.transcribe(
                samples,
                language,
                &app_config.common_transcription_options,
                &whisper_cpp_options,
                sample_rate,
            )
        }
        #[cfg(feature = "backend-moonshine")]
        crate::backend::TranscriptionBackend::Moonshine(moonshine_backend) => moonshine_backend
            .transcribe(
                samples,
                language,
                &app_config.common_transcription_options,
                &app_config.moonshine_options,
                sample_rate,
            ),
        #[cfg(feature = "backend-parakeet")]
        crate::backend::TranscriptionBackend::Parakeet(parakeet_backend) => parakeet_backend
            .transcribe(
                samples,
                language,
                &app_config.common_transcription_options,
                &app_config.parakeet_options,
                sample_rate,
            ),
        #[cfg(feature = "backend-nemotron")]
        crate::backend::TranscriptionBackend::Nemotron(nemotron_backend) => nemotron_backend
            .transcribe(
                samples,
                language,
                &app_config.common_transcription_options,
                &app_config.nemotron_options,
                sample_rate,
            ),
        #[cfg(not(any(
            feature = "backend-ctranslate2",
            feature = "backend-whisper-cpp",
            feature = "backend-moonshine",
            feature = "backend-parakeet",
            feature = "backend-nemotron"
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
    preview: Preview,
    /// Session samples already cut from the front of `carry`.
    drained: usize,
    /// Kept only when `record_sessions` is on.
    recording: Option<Recording>,
}

/// Live text of the session while it records.
#[derive(Default)]
struct Preview {
    /// No preview before this time, so a slow model keeps up with the audio.
    next_at: Option<Instant>,
    /// Session sample where the previewed audio starts.
    open_start: usize,
    /// Words of the previewed audio that two passes in a row agreed on. They
    /// stay until the chunk that holds them is transcribed.
    stable: Vec<String>,
    /// The words after `stable` in the last pass.
    last_rest: Vec<String>,
    /// The last stable and tentative text sent.
    sent: (String, String),
    /// A pass took too long; no more previews in this session.
    off: bool,
}

impl ManualAssembly {
    /// The session text so far, and the newest words that may still change.
    /// The preview transcribes the same audio as the next chunk, or the rest
    /// at Stop, so the live text and the final text match closely. `None` when
    /// nothing changed, or when the next preview is not due yet.
    fn preview(
        &mut self,
        backend: &Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
        language: &str,
        app_config: &SpeechConfig,
        sample_rate: usize,
    ) -> Option<(String, String)> {
        let started = Instant::now();
        if self.preview.off || self.preview.next_at.is_some_and(|at| started < at) {
            return None;
        }
        let backend = backend.lock().as_ref().map(Arc::clone)?;
        // A streaming backend sends its own live text.
        if backend.supports_streaming() {
            return None;
        }
        let seconds = |s: f32| (s as f64 * sample_rate as f64).round() as usize;
        let first = self.preview.next_at.is_none();
        let len = self.carry.len();
        // Only a long run without a pause exceeds this; then the start is not shown.
        let from = len.saturating_sub(seconds(PREVIEW_MAX_SECONDS));
        let heard = self
            .carry_speech
            .as_deref()
            .is_none_or(|speech| speech_in(speech, &(from..len)) >= seconds(0.1));
        let open = if heard {
            let mut samples = self.carry[from..].to_vec();
            samples.resize(samples.len() + seconds(TAIL_PAD_SECONDS), 0.0);
            let prompt = self
                .texts
                .last()
                .map(|text| extract_prompt_context(text, PROMPT_CONTEXT_WORDS));
            match run_backend(
                &backend,
                &samples,
                sample_rate,
                language,
                app_config,
                prompt.as_deref(),
            ) {
                Ok(text) => {
                    post_processor::post_process_text(text, &app_config.post_process_config)
                }
                Err(e) => {
                    tracing::debug!("Preview failed: {e}");
                    String::new()
                }
            }
        } else {
            String::new()
        };

        // A chunk was cut: the old words belong to audio that is transcribed now.
        if self.preview.open_start != self.drained + from {
            self.preview.open_start = self.drained + from;
            self.preview.stable.clear();
            self.preview.last_rest.clear();
        }
        // The newest words change from pass to pass. A word is shown as stable
        // once two passes in a row agree on it, and it is not taken back.
        let rest: Vec<String> = open
            .split_whitespace()
            .skip(self.preview.stable.len())
            .map(str::to_string)
            .collect();
        let agreed = rest
            .iter()
            .zip(&self.preview.last_rest)
            .take_while(|(a, b)| same_word(a, b))
            .count();
        self.preview.stable.extend_from_slice(&rest[..agreed]);
        self.preview.last_rest = rest[agreed..].to_vec();
        let text = self
            .texts
            .iter()
            .cloned()
            .chain((!self.preview.stable.is_empty()).then(|| self.preview.stable.join(" ")))
            .collect::<Vec<_>>()
            .join(" ");
        let tentative = self.preview.last_rest.join(" ");

        let cost = started.elapsed();
        self.preview.next_at = Some(started + PREVIEW_INTERVAL.max(2 * cost));
        if first {
            tracing::info!("Live preview: first pass took {} ms", cost.as_millis());
        }
        // Stop waits for a running pass, so a slow model must not keep previewing.
        if cost > PREVIEW_GIVE_UP {
            self.preview.off = true;
            tracing::info!(
                "Live preview: off for this session, a pass took {} ms",
                cost.as_millis()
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
