use parking_lot::{Mutex, RwLock};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::time::Duration;

use crate::config::{AudioProcessorConfig, SpeechConfig};
use crate::real_time_transcriber::{ManualSessionCommand, StreamEvent, TranscriptionMode};
use crate::silero_audio_processor::{AudioSegment, SileroVad, VadState};
use crate::state::AudioVisualizationData;
use crate::transcription_stats::TranscriptionStats;

/// How much manual audio gathers before it goes to transcription as a part.
/// 5120 samples (320 ms, 5 capture buffers) keeps live preview responsive.
const MANUAL_PART_SAMPLES: usize = 5120;
/// Samples per live VAD frame.
const VAD_FRAME: usize = 512;
/// Non-speech frames (160 ms) after which the speaker counts as quiet.
const QUIET_FRAMES: usize = 5;
/// Speech frames (256 ms) in a row that count as talking for the silence
/// stop, so a click or a cough does not keep a forgotten session open.
const TALK_FRAMES: usize = 8;

/// Samples of a manual part and its speech ranges, counted from its first sample.
type ManualPart = (Vec<f32>, Option<Vec<Range<usize>>>);

/// Audio of the current manual session not yet sent for transcription, and
/// where the live VAD heard speech in the session.
#[derive(Default)]
struct ManualBuffer {
    samples: Vec<f32>,
    /// Session sample index of `samples[0]`.
    start: usize,
    /// Speech ranges in session samples. `None` when the VAD failed this session.
    speech: Option<Vec<Range<usize>>>,
    /// Speech frames in a row so far.
    speech_run: usize,
    /// Session sample index where the last talk ended.
    last_talk: usize,
    /// Frames the live VAD classified this session.
    speech_frames_done: usize,
    silence_stop_sent: bool,
}

impl ManualBuffer {
    fn new_session() -> Self {
        Self {
            speech: Some(Vec::new()),
            ..Self::default()
        }
    }

    /// Adds the VAD result of the next frames, which start at session sample `at`.
    fn add_frames(&mut self, frames: &[bool], at: usize) {
        for (i, &speaking) in frames.iter().enumerate() {
            let frame = at + i * VAD_FRAME..at + (i + 1) * VAD_FRAME;
            if speaking {
                if let Some(speech) = &mut self.speech {
                    match speech.last_mut() {
                        Some(last) if last.end == frame.start => last.end = frame.end,
                        _ => speech.push(frame.clone()),
                    }
                }
                self.speech_run += 1;
                if self.speech_run >= TALK_FRAMES {
                    self.last_talk = frame.end;
                }
            } else {
                self.speech_run = 0;
            }
        }
    }

    /// Takes the samples and their speech ranges, counted from the first sample.
    fn take(&mut self) -> ManualPart {
        let samples = std::mem::take(&mut self.samples);
        let (start, end) = (self.start, self.start + samples.len());
        self.start = end;
        let speech = self.speech.as_mut().map(|ranges| {
            let mut taken = Vec::new();
            ranges.retain_mut(|range| {
                if range.start < end {
                    taken.push(range.start.max(start) - start..range.end.min(end) - start);
                }
                range.start = range.start.max(end);
                range.end > end
            });
            taken
        });
        (samples, speech)
    }
}

/// Handles audio processing and voice activity detection
pub struct AudioProcessor {
    running: Arc<AtomicBool>,
    recording: Arc<AtomicBool>,
    state_notify: Option<Arc<tokio::sync::Notify>>,
    transcript_history: Arc<RwLock<String>>,
    audio_processor: Arc<Mutex<SileroVad>>,
    audio_visualization_data: Arc<RwLock<AudioVisualizationData>>,
    segment_tx: mpsc::Sender<AudioSegment>,
    stream_tx: mpsc::Sender<crate::real_time_transcriber::StreamEvent>,
    buffer_size: usize,
    config: AudioProcessorConfig,
    transcription_stats: Arc<Mutex<TranscriptionStats>>,

    // Manual mode fields
    transcription_mode: Arc<AtomicU8>,
    manual_audio_buffer: Arc<Mutex<ManualBuffer>>,
    /// Cap in samples on audio that waits for Stop; recording stops there.
    /// Parts leave every `MANUAL_PART_SAMPLES`, so only `disable_chunking` reaches it.
    manual_buffer_max_size: usize,
    /// Buffer length at which a part goes to transcription while recording.
    manual_part_samples: usize,
    /// Session samples without talk after which the session stops; 0 = never.
    silence_stop_samples: usize,
    /// Live VAD frames since the speaker last spoke.
    quiet_frames: Arc<AtomicUsize>,
    manual_session_tx: mpsc::Sender<crate::real_time_transcriber::ManualSessionCommand>,

    // Session tracking for preventing cross-session contamination
    current_session_id: Arc<RwLock<Option<String>>>,

    // Debug configuration
    sample_rate: usize,

    // Sample tracking for drain detection
    samples_received: Arc<AtomicUsize>,
}

impl AudioProcessor {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        running: Arc<AtomicBool>,
        recording: Arc<AtomicBool>,
        transcript_history: Arc<RwLock<String>>,
        audio_processor: Arc<Mutex<SileroVad>>,
        audio_visualization_data: Arc<RwLock<AudioVisualizationData>>,
        segment_tx: mpsc::Sender<AudioSegment>,
        transcription_mode: Arc<AtomicU8>,
        transcription_stats: Arc<Mutex<TranscriptionStats>>,
        manual_session_tx: mpsc::Sender<crate::real_time_transcriber::ManualSessionCommand>,
        stream_tx: mpsc::Sender<crate::real_time_transcriber::StreamEvent>,
        app_config: SpeechConfig,
    ) -> Self {
        let manual_buffer_max_size = (app_config.manual_mode_config.max_recording_duration_secs
            as usize)
            * crate::config::SAMPLE_RATE;
        // Parts let long recordings transcribe while the user still speaks, so
        // Stop only waits for the last part. Without chunking, all audio waits for Stop.
        let manual_part_samples = if app_config.manual_mode_config.disable_chunking {
            usize::MAX
        } else {
            MANUAL_PART_SAMPLES
        };
        let manual_audio_buffer = Arc::new(Mutex::new(ManualBuffer {
            samples: Vec::with_capacity(manual_part_samples.min(manual_buffer_max_size)),
            ..ManualBuffer::default()
        }));
        let silence_stop_samples =
            app_config.manual_mode_config.silence_stop_secs as usize * crate::config::SAMPLE_RATE;

        // Initialize session ID based on transcription mode
        let initial_session_id =
            match TranscriptionMode::from_u8(transcription_mode.load(Ordering::Relaxed)) {
                TranscriptionMode::RealTime => Some("realtime".to_string()),
                TranscriptionMode::Manual => None, // Will be set when session starts
            };

        Self {
            running,
            recording,
            state_notify: None,
            transcript_history,
            audio_processor,
            audio_visualization_data,
            segment_tx,
            stream_tx,
            buffer_size: app_config.audio_processor_config.buffer_size,
            config: app_config.audio_processor_config.clone(),
            transcription_stats,
            transcription_mode,
            manual_audio_buffer,
            manual_buffer_max_size,
            manual_part_samples,
            silence_stop_samples,
            quiet_frames: Arc::new(AtomicUsize::new(usize::MAX)),
            manual_session_tx,
            current_session_id: Arc::new(RwLock::new(initial_session_id)),
            sample_rate: crate::config::SAMPLE_RATE,
            samples_received: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub(crate) fn with_state_notify(mut self, state_notify: Arc<tokio::sync::Notify>) -> Self {
        self.state_notify = Some(state_notify);
        self
    }

    /// Starts audio processing
    pub fn start(&self, mut rx: mpsc::Receiver<Vec<f32>>) -> tokio::task::JoinHandle<()> {
        let running = self.running.clone();
        let recording = self.recording.clone();
        let state_notify = self.state_notify.clone();
        let transcript_history = self.transcript_history.clone();
        let audio_processor = self.audio_processor.clone();
        let audio_visualization_data = self.audio_visualization_data.clone();
        let segment_tx = self.segment_tx.clone();
        let stream_tx = self.stream_tx.clone();
        let _config = self.config.clone();
        let buffer_size = self.buffer_size;
        let transcription_mode = self.transcription_mode.clone();
        let manual_audio_buffer = self.manual_audio_buffer.clone();
        let manual_buffer_max_size = self.manual_buffer_max_size;
        let manual_part_samples = self.manual_part_samples;
        let silence_stop_samples = self.silence_stop_samples;
        let quiet_frames = self.quiet_frames.clone();
        let transcription_stats = self.transcription_stats.clone();
        let session_id_ref = self.current_session_id.clone();
        let sample_rate = self.sample_rate;
        let samples_received = self.samples_received.clone();
        let manual_session_tx = self.manual_session_tx.clone();

        // Create thread-local buffer
        let mut audio_buffer = Vec::with_capacity(buffer_size);
        let preroll_max_samples = ((sample_rate * 150) / 1000).max(buffer_size);
        let mut preroll_buffer: VecDeque<f32> = VecDeque::with_capacity(preroll_max_samples);
        let mut visualization_buffer = Vec::with_capacity(buffer_size);

        // Start audio processing task
        tokio::spawn(async move {
            let mut _last_vad_state = VadState::Silence;
            let mut latest_is_speaking = false;
            // Tracks whether a streaming utterance is currently open.
            let mut stream_active = false;

            while running.load(Ordering::Acquire) {
                // Check if we should be processing audio or just doing decay animation
                let is_recording = recording.load(Ordering::Acquire);

                if !is_recording {
                    // Recording stopped mid-utterance: close any open stream.
                    if stream_active {
                        let _ = stream_tx.send(StreamEvent::End).await;
                        stream_active = false;
                    }

                    // When paused, decay spectrogram to zero instead of clearing immediately.
                    // Only keep the tight 60 Hz loop while there is data to animate.
                    let should_animate = {
                        // Use minimal lock scope for performance
                        let mut audio_data = audio_visualization_data.write();

                        let animate = if !audio_data.samples.is_empty() {
                            // Gradually decay samples toward zero for smooth fade-out effect
                            for sample in &mut audio_data.samples {
                                *sample *= 0.95; // Exponential decay factor
                            }

                            // Check if samples are essentially zero (below threshold)
                            let max_amplitude = audio_data
                                .samples
                                .iter()
                                .map(|&x| x.abs())
                                .fold(0.0, f32::max);

                            if max_amplitude < 0.001 {
                                // Samples have decayed enough, clear them
                                audio_data.samples.clear();
                                false
                            } else {
                                // Keep animating while decay is visible
                                true
                            }
                        } else {
                            false
                        };

                        audio_data.is_speaking = false; // No longer speaking when paused
                        animate
                    }; // Release lock before waiting

                    preroll_buffer.clear();
                    if should_animate {
                        tokio::time::sleep(Duration::from_millis(16)).await;
                    } else if let Some(ref notify) = state_notify {
                        let notified = notify.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        if running.load(Ordering::Acquire) && !recording.load(Ordering::Acquire) {
                            notified.await;
                        }
                    } else {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    continue;
                }

                // When recording is active, try to receive audio data with timeout
                match tokio::time::timeout(Duration::from_millis(50), rx.recv()).await {
                    Ok(Some(samples)) => {
                        // Reuse buffer by clearing and extending
                        audio_buffer.clear();
                        audio_buffer.extend_from_slice(&samples);

                        // Maintain rolling history for leading context
                        preroll_buffer.extend(samples.iter().copied());
                        if preroll_buffer.len() > preroll_max_samples {
                            let excess = preroll_buffer.len() - preroll_max_samples;
                            preroll_buffer.drain(0..excess);
                        }

                        // Route to appropriate processing based on current mode
                        let current_mode =
                            TranscriptionMode::from_u8(transcription_mode.load(Ordering::Relaxed));
                        match current_mode {
                            TranscriptionMode::RealTime => {
                                Self::process_realtime_audio(
                                    &audio_buffer,
                                    &audio_processor,
                                    &audio_visualization_data,
                                    &segment_tx,
                                    &transcript_history,
                                    &transcription_stats,
                                    buffer_size,
                                    &mut latest_is_speaking,
                                    &mut preroll_buffer,
                                    preroll_max_samples,
                                    sample_rate,
                                    &session_id_ref,
                                    &mut visualization_buffer,
                                )
                                .await;
                            }
                            TranscriptionMode::Manual => {
                                let session_id = session_id_ref.read().clone();
                                let (stop, part) = Self::process_manual_audio(
                                    &audio_buffer,
                                    &manual_audio_buffer,
                                    &audio_processor,
                                    &quiet_frames,
                                    &audio_visualization_data,
                                    buffer_size,
                                    manual_buffer_max_size,
                                    manual_part_samples,
                                    silence_stop_samples,
                                    &session_id,
                                    &recording,
                                    sample_rate,
                                    &mut visualization_buffer,
                                );

                                if let Some((samples, speech)) = part {
                                    let duration = samples.len() as f64 / sample_rate as f64;
                                    let part = AudioSegment {
                                        samples,
                                        start_time: 0.0,
                                        end_time: duration,
                                        sample_rate,
                                        session_id,
                                        is_manual: true,
                                        partial: true,
                                        speech,
                                    };
                                    if let Err(e) = segment_tx.send(part).await {
                                        tracing::warn!("Failed to send manual audio part: {}", e);
                                    }
                                }

                                if let Some(stop) = stop {
                                    if let Some(ref notify) = state_notify {
                                        notify.notify_waiters();
                                    }
                                    let _ = manual_session_tx.send(stop).await;
                                }
                            }
                        }

                        // Emit streaming events for streaming-capable backends in
                        // REALTIME mode only (utterance follows VAD speech). Manual
                        // mode is batch — it transcribes the whole recording once on
                        // stop; streaming there would duplicate that as a preview
                        // then a final ("transcribes twice"). (No-op downstream when
                        // the active backend doesn't support streaming.)
                        let utterance_active = match current_mode {
                            TranscriptionMode::RealTime => latest_is_speaking,
                            TranscriptionMode::Manual => false,
                        };
                        // Start/End are control events and must be delivered (await).
                        // Chunks are best-effort: drop on a full channel via try_send
                        // so a lagging streaming worker can never stall this audio
                        // loop (which would delay capture reads -> gappy audio/VAD).
                        // Dropped chunks only stale the live preview; the segment path
                        // still produces the authoritative final.
                        if utterance_active && !stream_active {
                            let sid = session_id_ref.read().clone();
                            let _ = stream_tx.send(StreamEvent::Start { session_id: sid }).await;
                            // Seed with preroll context (already includes this chunk).
                            let preroll: Vec<f32> = preroll_buffer.iter().copied().collect();
                            if !preroll.is_empty() {
                                let _ = stream_tx.try_send(StreamEvent::Chunk(preroll));
                            }
                            stream_active = true;
                        } else if utterance_active {
                            let _ = stream_tx.try_send(StreamEvent::Chunk(audio_buffer.clone()));
                        } else if stream_active {
                            let _ = stream_tx.send(StreamEvent::End).await;
                            stream_active = false;
                        }

                        // Counted only once handled, parts included, so the drain after
                        // Stop cannot send the final segment ahead of the last part.
                        samples_received.fetch_add(1, Ordering::Release);
                    }
                    Ok(None) => {
                        // Channel closed
                        break;
                    }
                    Err(_) => {
                        // Timeout - continue loop to check recording flag again
                        // This allows the decay logic to run when recording stops
                        continue;
                    }
                }
            }
        })
    }

    /// Process audio in real-time mode (existing behavior)
    #[allow(clippy::too_many_arguments)]
    async fn process_realtime_audio(
        audio_buffer: &[f32],
        audio_processor: &Arc<Mutex<SileroVad>>,
        audio_visualization_data: &Arc<RwLock<AudioVisualizationData>>,
        segment_tx: &mpsc::Sender<AudioSegment>,
        transcript_history: &Arc<RwLock<String>>,
        transcription_stats: &Arc<Mutex<TranscriptionStats>>,
        buffer_size: usize,
        latest_is_speaking: &mut bool,
        preroll_buffer: &mut VecDeque<f32>,
        preroll_max_samples: usize,
        sample_rate: usize,
        session_id_ref: &Arc<RwLock<Option<String>>>,
        visualization_buffer: &mut Vec<f32>,
    ) {
        let (segments_result, vad_speaking) = {
            let mut processor = audio_processor.lock();
            let result = processor.process_audio(audio_buffer);
            let speaking = processor.is_speaking();
            (result, speaking)
        };

        let was_speaking = *latest_is_speaking;

        let mut reset_history = false;
        {
            let mut audio_data = audio_visualization_data.write();

            visualization_buffer.clear();
            visualization_buffer
                .extend_from_slice(&audio_buffer[..buffer_size.min(audio_buffer.len())]);
            if audio_data.samples != *visualization_buffer {
                audio_data.samples.clear();
                audio_data.samples.extend_from_slice(visualization_buffer);
            }

            match &segments_result {
                Ok(_) => {
                    *latest_is_speaking = vad_speaking;
                    audio_data.is_speaking = *latest_is_speaking;
                }
                Err(_) => {
                    *latest_is_speaking = false;
                    audio_data.is_speaking = false;
                }
            }

            if audio_data.reset_requested {
                audio_data.reset_requested = false;
                audio_data.transcript.clear();
                reset_history = true;
            }
        }

        if reset_history {
            transcript_history.write().clear();
        }

        match segments_result {
            Ok(segments) => {
                if segments.is_empty() {
                    return;
                }

                let total = segments.len();
                let mut prepend_preroll = !was_speaking;
                let current_session_id = session_id_ref.read().clone();
                for (idx, mut segment) in segments.into_iter().enumerate() {
                    if prepend_preroll && !preroll_buffer.is_empty() {
                        let mut combined =
                            Vec::with_capacity(preroll_buffer.len() + segment.samples.len());
                        combined.extend(preroll_buffer.iter().copied());
                        combined.extend_from_slice(&segment.samples);

                        let preroll_duration = preroll_buffer.len() as f64 / sample_rate as f64;
                        segment.samples = combined;
                        segment.start_time = (segment.start_time - preroll_duration).max(0.0);
                        prepend_preroll = false;
                    }

                    // Set session ID for this segment
                    segment.session_id = current_session_id.clone();

                    if let Err(e) = segment_tx.send(segment).await {
                        tracing::warn!("Failed to send audio segment: {}", e);
                        let dropped = (total - idx) as u64;
                        if dropped > 0 {
                            if let Some(mut stats) = transcription_stats.try_lock() {
                                let total_drops = stats.record_segment_drop(dropped);
                                tracing::warn!(
                                    "Dropped {} audio segments (total: {}) due to channel error",
                                    dropped,
                                    total_drops
                                );
                            } else {
                                tracing::warn!(
                                    "Dropped {} audio segments but could not update stats",
                                    dropped
                                );
                            }
                        }
                        break;
                    }
                }

                if preroll_buffer.len() > preroll_max_samples {
                    let excess = preroll_buffer.len() - preroll_max_samples;
                    preroll_buffer.drain(0..excess);
                }
            }
            Err(e) => {
                tracing::warn!("Error processing audio: {}", e);
            }
        }
    }

    /// Process audio in manual mode (accumulate for batch processing).
    /// Returns a command that stops the session, and a full part to send.
    #[allow(clippy::too_many_arguments)]
    fn process_manual_audio(
        audio_buffer: &[f32],
        manual_audio_buffer: &Mutex<ManualBuffer>,
        vad: &Mutex<SileroVad>,
        quiet_frames: &AtomicUsize,
        audio_visualization_data: &Arc<RwLock<AudioVisualizationData>>,
        buffer_size: usize,
        manual_buffer_max_size: usize,
        manual_part_samples: usize,
        silence_stop_samples: usize,
        session_id: &Option<String>,
        recording: &Arc<AtomicBool>,
        sample_rate: usize,
        visualization_buffer: &mut Vec<f32>,
    ) -> (Option<ManualSessionCommand>, Option<ManualPart>) {
        // Update visualization data
        if let Some(mut audio_data) = audio_visualization_data.try_write() {
            visualization_buffer.clear();
            visualization_buffer
                .extend_from_slice(&audio_buffer[..buffer_size.min(audio_buffer.len())]);
            if audio_data.samples != *visualization_buffer {
                audio_data.samples.clear();
                audio_data.samples.extend_from_slice(visualization_buffer);
            }
            // In manual mode, show recording indicator
            audio_data.is_speaking = true;
        }

        let frames = vad.lock().speech_frames(audio_buffer);

        // Accumulate audio in manual buffer with overflow protection
        // Use lock() instead of try_lock() to guarantee no audio samples are dropped
        let mut manual_buffer = manual_audio_buffer.lock();
        match frames {
            Ok(frames) => {
                if manual_buffer.speech.is_some() {
                    let classified = manual_buffer.speech_frames_done * VAD_FRAME;
                    manual_buffer.add_frames(&frames, classified);
                    manual_buffer.speech_frames_done += frames.len();
                    let quiet = match frames.iter().rposition(|&speaking| speaking) {
                        Some(last) => frames.len() - 1 - last,
                        None => quiet_frames
                            .load(Ordering::Relaxed)
                            .saturating_add(frames.len()),
                    };
                    quiet_frames.store(quiet, Ordering::Relaxed);
                }
            }
            Err(e) => {
                if manual_buffer.speech.take().is_some() {
                    tracing::warn!("Live VAD failed, so speech is unknown this session: {}", e);
                }
                quiet_frames.store(usize::MAX, Ordering::Relaxed);
            }
        }

        let current_size = manual_buffer.samples.len();
        let overflow = if current_size + audio_buffer.len() > manual_buffer_max_size {
            tracing::warn!(
                "Manual buffer full ({:.1}s). Recording stopped.",
                manual_buffer_max_size as f64 / sample_rate as f64
            );

            // Stop recording to prevent buffer overflow
            recording.store(false, Ordering::Relaxed);

            // Add as much as we can without exceeding the limit
            let space_remaining = manual_buffer_max_size.saturating_sub(current_size);
            manual_buffer
                .samples
                .extend_from_slice(&audio_buffer[..space_remaining]);
            true
        } else {
            manual_buffer.samples.extend_from_slice(audio_buffer);
            false
        };

        let session_samples = manual_buffer.start + manual_buffer.samples.len();
        let silent = manual_buffer.speech.is_some()
            && silence_stop_samples > 0
            && session_samples.saturating_sub(manual_buffer.last_talk) >= silence_stop_samples;
        let stop = if overflow {
            Some(ManualSessionCommand::StopSession { responder: None })
        } else if silent && !manual_buffer.silence_stop_sent {
            manual_buffer.silence_stop_sent = true;
            session_id
                .clone()
                .map(|session_id| ManualSessionCommand::StopSilentSession { session_id })
        } else {
            None
        };

        let part = (!overflow && manual_buffer.samples.len() >= manual_part_samples)
            .then(|| manual_buffer.take());
        (stop, part)
    }

    /// Waits until the speaker is quiet, at most `max`, so Stop does not cut
    /// off the last word. Always waits a short floor (`160 ms`, capped by `max`)
    /// so buffered PipeWire/CPAL audio finishes arriving before the mic closes.
    pub async fn wait_until_quiet(&self, max: Duration) -> bool {
        let quiet = || self.quiet_frames.load(Ordering::Relaxed) >= QUIET_FRAMES;
        let now = tokio::time::Instant::now();
        let floor = now + max.min(Duration::from_millis(160));
        let deadline = now + max;
        let mut talking = !quiet();
        loop {
            let t = tokio::time::Instant::now();
            let is_quiet = quiet();
            if !is_quiet {
                talking = true;
            }
            if t >= deadline || (t >= floor && is_quiet) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        talking
    }

    /// Process accumulated manual audio when session ends
    /// Manual mode transcribes the entire buffer without VAD filtering to guarantee
    /// that no speech is missed. User controls start/stop explicitly.
    ///
    /// The final segment goes out even when empty: it tells the transcription
    /// processor that the parts sent while recording are complete.
    pub async fn process_accumulated_manual_audio(
        &self,
        sample_rate: usize,
        expected_session_id: Option<String>,
    ) -> Result<(), anyhow::Error> {
        let (accumulated_audio, speech) = self.manual_audio_buffer.lock().take();

        let duration_secs = accumulated_audio.len() as f64 / sample_rate as f64;
        tracing::info!(
            "Processing manual audio: {} samples ({:.2}s)",
            accumulated_audio.len(),
            duration_secs
        );

        // Create a single audio segment for transcription with ALL audio
        // No VAD filtering - guarantees every sample is transcribed
        let segment = AudioSegment {
            samples: accumulated_audio,
            start_time: 0.0,
            end_time: duration_secs,
            sample_rate,
            session_id: expected_session_id,
            is_manual: true, // Manual mode segment
            partial: false,
            speech,
        };

        // Send to transcription processor
        if let Err(e) = self.segment_tx.send(segment).await {
            tracing::warn!("Failed to send manual audio segment: {}", e);
            if let Some(mut stats) = self.transcription_stats.try_lock() {
                let total = stats.record_segment_drop(1);
                tracing::warn!(
                    "Manual segment dropped (total drops: {}) due to channel error",
                    total
                );
            }
            return Err(anyhow::anyhow!(
                "Failed to send manual audio segment: {}",
                e
            ));
        }

        // Update visualization to show processing state
        if let Some(mut audio_data) = self.audio_visualization_data.try_write() {
            audio_data.is_speaking = false;
            // Clear visualization samples since recording stopped
            audio_data.samples.clear();
        }

        Ok(())
    }

    /// Clear the manual audio buffer
    pub fn clear_manual_buffer(&self) {
        *self.manual_audio_buffer.lock() = ManualBuffer::default();
    }

    /// Atomically start a new manual session by clearing buffer and setting session ID
    /// This prevents race conditions where audio could be processed with inconsistent state
    pub fn start_new_manual_session(&self, session_id: String) {
        // Acquire both locks in consistent order to prevent race conditions
        let mut buffer = self.manual_audio_buffer.lock();
        let mut session_id_lock = self.current_session_id.write();

        *buffer = ManualBuffer::new_session();
        self.audio_processor.lock().reset();
        self.quiet_frames.store(0, Ordering::Relaxed);
        *session_id_lock = Some(session_id);
    }

    /// Reset the VAD state for a new session
    /// This clears all internal buffers and state to prevent audio from previous sessions
    /// from leaking into new sessions
    pub fn reset_vad_state(&self) {
        let mut vad = self.audio_processor.lock();
        vad.reset();
    }

    /// Trigger manual transcription of accumulated audio
    pub async fn trigger_manual_transcription(
        &self,
        sample_rate: usize,
        expected_session_id: Option<String>,
    ) -> Result<(), anyhow::Error> {
        self.process_accumulated_manual_audio(sample_rate, expected_session_id)
            .await
    }

    /// Update the current session ID
    pub fn set_session_id(&self, session_id: Option<String>) {
        *self.current_session_id.write() = session_id;
    }

    /// Get the current session ID
    pub fn get_session_id(&self) -> Option<String> {
        self.current_session_id.read().clone()
    }

    /// Gets the count of audio samples received from the channel
    pub fn get_samples_received_count(&self) -> Arc<AtomicUsize> {
        self.samples_received.clone()
    }
}
