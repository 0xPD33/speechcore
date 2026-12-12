use chrono::Utc;
use parking_lot::{Mutex, RwLock};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, mpsc, oneshot};

// Use local modules
use crate::audio_capture::AudioCapture;
use crate::audio_processor::AudioProcessor;
use crate::backend::TranscriptionBackend;
use crate::backend_manager::{BackendCommand, BackendManager};
use crate::config::SpeechConfig;
use crate::feedback::{FeedbackEvent, FeedbackSink};
use crate::silero_audio_processor::{AudioSegment, SileroVad};
use crate::state::{AudioVisualizationData, BackendStatus, BackendStatusState, ProcessingState};
use crate::stats_reporter::StatsReporter;
use crate::transcription_processor::{SessionLedger, TranscriptionProcessor};
use crate::transcription_stats::TranscriptionStats;

/// Longest wait for a stopped manual session's transcript; a backstop only.
const MANUAL_TRANSCRIPT_WAIT: Duration = Duration::from_secs(600);
/// Longest time the mic stays open after Stop while the speaker still talks.
const MAX_STOP_TAIL: Duration = Duration::from_millis(500);

/// Transcription mode enumeration
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TranscriptionMode {
    /// Continuous real-time transcription (existing behavior)
    RealTime,
    /// On-demand manual transcription sessions
    Manual,
}

impl TranscriptionMode {
    /// Convert to u8 for atomic storage
    pub fn as_u8(self) -> u8 {
        match self {
            TranscriptionMode::RealTime => 0,
            TranscriptionMode::Manual => 1,
        }
    }

    /// Convert from u8 for atomic retrieval
    pub fn from_u8(val: u8) -> Self {
        match val {
            1 => TranscriptionMode::Manual,
            _ => TranscriptionMode::RealTime, // Default to RealTime for safety
        }
    }
}

/// Transcription with session tracking.
///
/// `is_final == false` marks an interim streaming hypothesis: consumers should
/// display it as a live preview but not commit it (no history append, clipboard,
/// or enhancement). A final message with the same `session_id` supersedes it.
#[derive(Debug, Clone)]
pub struct TranscriptionMessage {
    pub text: String,
    pub session_id: Option<String>,
    pub is_final: bool,
    /// Interim only: words after `text` that the model may still change.
    pub tentative: String,
    /// The audio and chunk details of a manual session, on its final message,
    /// when `ManualModeConfig::record_sessions` is on.
    pub record: Option<Arc<SessionRecord>>,
}

/// One manual session as the model heard it.
#[derive(Clone)]
pub struct SessionRecord {
    /// The whole session as 16-bit PCM.
    pub audio: Vec<i16>,
    pub sample_rate: u32,
    /// Display name of the backend.
    pub backend: String,
    pub language: String,
    /// Where the live VAD heard speech, in seconds. `None` when the VAD did not run.
    pub speech: Option<Vec<(f64, f64)>>,
    /// The transcribed chunks in order. Silent chunks are not transcribed.
    pub chunks: Vec<ChunkRecord>,
}

impl std::fmt::Debug for SessionRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionRecord")
            .field(
                "seconds",
                &(self.audio.len() as f64 / self.sample_rate as f64),
            )
            .field("backend", &self.backend)
            .field("chunks", &self.chunks.len())
            .finish_non_exhaustive()
    }
}

/// One backend call of a manual session.
#[derive(Debug, Clone)]
pub struct ChunkRecord {
    /// Position in the session audio, in seconds.
    pub start: f64,
    pub end: f64,
    /// The backend's text before post-processing.
    pub raw_text: String,
    pub text: String,
    pub inference_secs: f32,
}

/// Live-audio events sent from the audio pipeline to the streaming worker.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// A new utterance started (speech onset in realtime, recording start in manual).
    Start { session_id: Option<String> },
    /// A chunk of utterance audio (16 kHz mono f32).
    Chunk(Vec<f32>),
    /// The utterance ended; flush and reset streaming state.
    End,
}

impl From<&str> for TranscriptionMode {
    fn from(mode: &str) -> Self {
        match mode.to_lowercase().as_str() {
            "manual" => TranscriptionMode::Manual,
            _ => TranscriptionMode::RealTime, // Default to real-time
        }
    }
}

/// Status of a manual transcription session
#[derive(Debug, Clone)]
pub struct ManualSessionStatus {
    pub session_id: String,
    pub is_recording: bool,
    pub is_processing: bool,
    pub duration_secs: u32,
}

/// Manual transcription session data
#[derive(Debug, Clone)]
pub struct ManualSession {
    pub session_id: String,
    pub start_time: Instant,
    pub is_recording: bool,
    pub is_processing: bool,
}

impl ManualSession {
    fn new() -> Self {
        let session_id = format!("session_{}", Utc::now().timestamp_micros());
        Self {
            session_id,
            start_time: Instant::now(),
            is_recording: true,
            is_processing: false,
        }
    }

    fn get_duration_secs(&self) -> u32 {
        self.start_time.elapsed().as_secs() as u32
    }

    fn get_status(&self) -> ManualSessionStatus {
        ManualSessionStatus {
            session_id: self.session_id.clone(),
            is_recording: self.is_recording,
            is_processing: self.is_processing,
            duration_secs: self.get_duration_secs(),
        }
    }
}

/// Manual session currently being processed (no longer recording)
#[derive(Debug, Clone)]
pub struct ManualProcessingSession {
    pub session: ManualSession,
    pub processing_start_time: Instant,
}

impl ManualProcessingSession {
    fn new(mut session: ManualSession) -> Self {
        session.is_recording = false;
        session.is_processing = true;
        Self {
            session,
            processing_start_time: Instant::now(),
        }
    }

    fn get_status(&self) -> ManualSessionStatus {
        let mut status = self.session.get_status();
        status.is_recording = false;
        status.is_processing = true;
        status.duration_secs = self.processing_start_time.elapsed().as_secs() as u32;
        status
    }

    fn session_id(&self) -> &str {
        &self.session.session_id
    }
}

/// Commands for manual session management
#[derive(Debug)]
pub enum ManualSessionCommand {
    StartSession {
        responder: Option<oneshot::Sender<anyhow::Result<String>>>,
    },
    StopSession {
        responder: Option<oneshot::Sender<anyhow::Result<()>>>,
    },
    CancelSession {
        responder: Option<oneshot::Sender<anyhow::Result<()>>>,
    },
    /// Start or stop a manual session, or pause or resume realtime capture.
    /// The transcriber decides from its own session state, so a press during
    /// the drain after Stop starts a new session instead of stopping again.
    Toggle,
    SwitchMode(TranscriptionMode),
    /// Stops the session if it still records. The audio processor sends it
    /// when a session stays silent for `silence_stop_secs`.
    StopSilentSession {
        session_id: String,
    },
}

/// RAII guard to automatically reset finalizing flag when dropped
struct FinalizingGuard {
    flag: Arc<AtomicBool>,
}

impl FinalizingGuard {
    fn new(flag: Arc<AtomicBool>) -> Self {
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        Self { flag }
    }
}

impl Drop for FinalizingGuard {
    fn drop(&mut self) {
        self.flag.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Main transcription coordinator that integrates all components
pub struct RealTimeTranscriber {
    // Audio capture (wrapped in Arc<Mutex> for sharing with command processor)
    audio_capture: Arc<Mutex<AudioCapture>>,

    // Audio processing
    tx: mpsc::Sender<Vec<f32>>,
    rx: Option<mpsc::Receiver<Vec<f32>>>,

    // Transcription
    pub transcript_tx: broadcast::Sender<TranscriptionMessage>,
    pub transcript_rx: broadcast::Receiver<TranscriptionMessage>,

    // State control
    running: Arc<AtomicBool>,
    recording: Arc<AtomicBool>,
    state_notify: Arc<tokio::sync::Notify>,

    // Model and parameters
    backend: Arc<Mutex<Option<Arc<TranscriptionBackend>>>>,
    backend_ready: Arc<AtomicBool>,
    language: Arc<RwLock<String>>,
    app_config: Arc<SpeechConfig>,

    // Processing components
    audio_processor: Arc<Mutex<SileroVad>>,

    // Data storage and visualization
    transcript_history: Arc<RwLock<String>>,
    audio_visualization_data: Arc<RwLock<AudioVisualizationData>>,

    // Communication channels for sub-components
    segment_tx: mpsc::Sender<AudioSegment>,
    segment_rx: Option<mpsc::Receiver<AudioSegment>>,
    stream_tx: mpsc::Sender<StreamEvent>,
    stream_rx: Option<mpsc::Receiver<StreamEvent>>,
    transcription_done_tx: mpsc::UnboundedSender<()>,
    _transcription_done_rx: Option<mpsc::UnboundedReceiver<()>>,

    // Statistics
    transcription_stats: Arc<Mutex<TranscriptionStats>>,
    stats_reporter: Option<StatsReporter>,

    // Task handles for graceful shutdown
    transcription_handle: Option<tokio::task::JoinHandle<()>>,
    streaming_handle: Option<tokio::task::JoinHandle<()>>,
    audio_handle: Option<tokio::task::JoinHandle<()>>,
    backend_manager_handle: Option<tokio::task::JoinHandle<()>>,
    manual_session_handle: Option<tokio::task::JoinHandle<()>>,
    recording_monitor_handle: Option<tokio::task::JoinHandle<()>>,

    // Audio processor reference for manual transcription
    audio_processor_ref: Option<Arc<crate::audio_processor::AudioProcessor>>,

    // Manual mode specific fields
    transcription_mode: Arc<AtomicU8>,
    current_manual_session: Arc<Mutex<Option<ManualSession>>>,
    processing_manual_session: Arc<Mutex<Option<ManualProcessingSession>>>,
    finalizing_manual_session: Arc<AtomicBool>,
    /// Stopped sessions awaiting their transcript, and cancelled ones.
    session_ledger: Arc<Mutex<SessionLedger>>,
    manual_session_tx: mpsc::Sender<ManualSessionCommand>,
    manual_session_rx: Option<mpsc::Receiver<ManualSessionCommand>>,

    // Optional app-owned feedback sink
    feedback_sink: Option<Arc<dyn FeedbackSink>>,

    // Backend management
    pub backend_status: Arc<RwLock<BackendStatus>>,
    backend_command_tx: Option<mpsc::UnboundedSender<BackendCommand>>,
}

impl RealTimeTranscriber {
    async fn wait_for_task(mut handle: tokio::task::JoinHandle<()>, name: &str, timeout: Duration) {
        match tokio::time::timeout(timeout, &mut handle).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!("{} task panicked: {:?}", name, e),
            Err(_) => {
                tracing::warn!("{} shutdown timed out; aborting task", name);
                handle.abort();
            }
        }
    }

    /// Creates a new RealTimeTranscriber instance
    ///
    /// # Arguments
    /// * `model_path` - Path to the transcription model file or directory. With
    ///   `None`, the model named in the config is resolved in the background and
    ///   its download progress shows in `backend_status`.
    /// * `app_config` - Application configuration
    /// * `feedback_sink` - Optional app-owned feedback hook
    ///
    /// # Returns
    /// Result containing the new instance or an error
    pub fn new(
        model_path: Option<PathBuf>,
        app_config: SpeechConfig,
        feedback_sink: Option<Arc<dyn FeedbackSink>>,
    ) -> Result<Self, anyhow::Error> {
        // Use bounded channels with larger capacities for better performance
        let (tx, rx) = mpsc::channel(400);
        let (transcript_tx, transcript_rx) = broadcast::channel(100);
        let (segment_tx, segment_rx) = mpsc::channel(400);
        let (stream_tx, stream_rx) = mpsc::channel(400);
        let (transcription_done_tx, transcription_done_rx) = mpsc::unbounded_channel();
        let (manual_session_tx, manual_session_rx) = mpsc::channel(10);

        // Get the Silero model from the model cache directory.
        let models_dir = crate::download::model_cache_dir()?;
        let silero_model_path = models_dir.join("silero_vad.onnx");

        if !silero_model_path.exists() {
            return Err(anyhow::anyhow!(
                "Silero VAD model not found at {}. Please run the application again to download it.",
                silero_model_path.display()
            ));
        }

        tracing::info!("Using Silero VAD model at: {:?}", silero_model_path);

        let running = Arc::new(AtomicBool::new(true));
        let recording = Arc::new(AtomicBool::new(false));
        let transcript_history = Arc::new(RwLock::new(String::new()));
        let backend = Arc::new(Mutex::new(None));
        let transcription_stats = Arc::new(Mutex::new(TranscriptionStats::new()));

        let audio_buffer_size = app_config.audio_processor_config.buffer_size;
        let audio_visualization_data = Arc::new(RwLock::new(
            AudioVisualizationData::with_capacity(audio_buffer_size),
        ));

        let audio_processor = match SileroVad::new(
            (
                app_config.vad_config.clone(),
                app_config.realtime_mode_config.clone(),
                audio_buffer_size,
                crate::config::SAMPLE_RATE,
            )
                .into(),
            &silero_model_path,
        ) {
            Ok(vad) => Arc::new(Mutex::new(vad)),
            Err(e) => {
                tracing::warn!(
                    "Failed to initialize SileroVad: {}. Using default configuration might help.",
                    e
                );
                return Err(anyhow::anyhow!("VAD initialization failed: {}", e));
            }
        };

        let backend_ready = Arc::new(AtomicBool::new(false));
        let backend_type = app_config.backend_config.backend;

        // Create backend status (shared with UI status bar)
        let backend_status = Arc::new(RwLock::new(BackendStatus::new(
            crate::backend_manager::backend_display_name(backend_type).to_string(),
            app_config.general_config.model.clone(),
        )));
        backend_status.write().state = BackendStatusState::Loading("Initializing...".to_string());

        // The startup load goes through the manager's queue like any reload.
        let mut backend_manager = BackendManager::new(
            backend.clone(),
            backend_ready.clone(),
            backend_status.clone(),
            audio_visualization_data.clone(),
        );
        let backend_manager_handle = backend_manager.start();
        let backend_command_tx = backend_manager.command_sender();
        audio_visualization_data
            .write()
            .set_processing_state(ProcessingState::Loading);
        let backend_config = app_config.backend_config.clone();
        let _ = backend_command_tx.send(match model_path {
            Some(model_path) => BackendCommand::Load {
                backend_config,
                model_path,
            },
            None => BackendCommand::Reload {
                backend_config,
                model_name: app_config.general_config.model.clone(),
            },
        });

        // Initialize transcription mode from config
        let transcription_mode = Arc::new(AtomicU8::new(
            TranscriptionMode::from(app_config.general_config.transcription_mode.as_str()).as_u8(),
        ));
        let current_manual_session = Arc::new(Mutex::new(None));
        let processing_manual_session = Arc::new(Mutex::new(None));

        let app_config = Arc::new(app_config);

        Ok(Self {
            audio_capture: Arc::new(Mutex::new(
                AudioCapture::with_buffer_size(audio_buffer_size)
                    .with_input_device(app_config.audio_processor_config.input_device.clone()),
            )),
            tx,
            rx: Some(rx),
            transcript_tx,
            transcript_rx,
            running,
            recording,
            state_notify: Arc::new(tokio::sync::Notify::new()),
            backend,
            backend_ready,
            language: Arc::new(RwLock::new(app_config.general_config.language.clone())),
            app_config,
            audio_processor,
            transcript_history,
            audio_visualization_data,
            segment_tx,
            segment_rx: Some(segment_rx),
            stream_tx,
            stream_rx: Some(stream_rx),
            transcription_done_tx,
            _transcription_done_rx: Some(transcription_done_rx),
            transcription_stats,
            stats_reporter: None,
            transcription_handle: None,
            streaming_handle: None,
            audio_handle: None,
            backend_manager_handle: Some(backend_manager_handle),
            manual_session_handle: None,
            recording_monitor_handle: None,
            audio_processor_ref: None,

            // Manual mode fields
            transcription_mode,
            current_manual_session,
            processing_manual_session,
            finalizing_manual_session: Arc::new(AtomicBool::new(false)),
            session_ledger: Arc::new(Mutex::new(SessionLedger::default())),
            manual_session_tx,
            manual_session_rx: Some(manual_session_rx),

            // App-owned feedback sink
            feedback_sink,

            // Backend management
            backend_status,
            backend_command_tx: Some(backend_command_tx),
        })
    }

    /// Starts the audio capture and transcription process
    ///
    /// Sets up PortAudio for capturing audio and spawns worker tasks for processing
    ///
    /// # Returns
    /// Result indicating success or an error with detailed message
    pub fn start(&mut self) -> Result<(), anyhow::Error> {
        // Ensure recording is initially set to false
        self.recording.store(false, Ordering::Relaxed);

        // Set running to true
        self.running.store(true, Ordering::Relaxed);

        // Start audio capture
        self.audio_capture.lock().start(
            self.tx.clone(),
            self.running.clone(),
            self.recording.clone(),
            self.transcription_stats.clone(),
        )?;

        // Initialize statistics reporter
        let stats_reporter = StatsReporter::new(
            self.transcription_stats.clone(),
            self.running.clone(),
            self.app_config.debug_config.log_stats_enabled,
        );
        stats_reporter.start_periodic_reporting();
        self.stats_reporter = Some(stats_reporter);

        // Initialize transcription processor
        let transcription_processor = TranscriptionProcessor::new(
            self.backend.clone(),
            self.backend_ready.clone(),
            self.language.clone(),
            self.app_config.clone(),
            self.running.clone(),
            self.transcription_done_tx.clone(),
            self.transcription_stats.clone(),
            self.audio_visualization_data.clone(),
            self.backend_status.clone(),
            self.session_ledger.clone(),
        )
        .with_state_notify(self.state_notify.clone());

        // Initialize audio processor
        let audio_processor = Arc::new(
            AudioProcessor::new(
                self.running.clone(),
                self.recording.clone(),
                self.transcript_history.clone(),
                self.audio_processor.clone(),
                self.audio_visualization_data.clone(),
                self.segment_tx.clone(),
                self.transcription_mode.clone(),
                self.transcription_stats.clone(),
                self.manual_session_tx.clone(),
                self.stream_tx.clone(),
                (*self.app_config).clone(),
            )
            .with_state_notify(self.state_notify.clone()),
        );

        // Store reference for manual transcription
        self.audio_processor_ref = Some(audio_processor.clone());

        // Take ownership of the receivers and pass them to the processors
        if let (Some(segment_rx), Some(rx), Some(manual_session_rx)) = (
            self.segment_rx.take(),
            self.rx.take(),
            self.manual_session_rx.take(),
        ) {
            self.transcription_handle =
                Some(transcription_processor.start(segment_rx, self.transcript_tx.clone()));
            if let Some(stream_rx) = self.stream_rx.take() {
                self.streaming_handle = Some(
                    transcription_processor.start_streaming(stream_rx, self.transcript_tx.clone()),
                );
            }
            self.audio_handle = Some(audio_processor.start(rx));
            self.start_recording_monitor();
            self.start_manual_session_processor(manual_session_rx);
        } else {
            return Err(anyhow::anyhow!(
                "Failed to take ownership of receivers for processors"
            ));
        }

        Ok(())
    }

    /// Starts the manual session command processor
    fn start_manual_session_processor(
        &mut self,
        mut manual_session_rx: mpsc::Receiver<ManualSessionCommand>,
    ) {
        let current_manual_session = self.current_manual_session.clone();
        let processing_manual_session = self.processing_manual_session.clone();
        let finalizing_manual_session = self.finalizing_manual_session.clone();
        let transcription_mode = self.transcription_mode.clone(); // Shared reference
        let running = self.running.clone();
        let recording = self.recording.clone();
        let state_notify = self.state_notify.clone();
        let transcript_history = self.transcript_history.clone();
        let audio_visualization_data = self.audio_visualization_data.clone();
        let audio_processor_ref = self.audio_processor_ref.clone();
        let audio_capture = self.audio_capture.clone(); // Share audio capture for stream control
        let feedback_sink = self.feedback_sink.clone();
        let transcription_stats = self.transcription_stats.clone(); // For drain detection
        let manual_mode_config = self.app_config.manual_mode_config.clone();
        let sample_rate = crate::config::SAMPLE_RATE;
        let backend_status = self.backend_status.clone();
        let session_ledger = self.session_ledger.clone();

        self.manual_session_handle = Some(tokio::spawn(async move {
            while running.load(Ordering::Acquire) {
                let notified = state_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if !running.load(Ordering::Acquire) {
                    break;
                }
                tokio::select! {
                    command = manual_session_rx.recv() => {
                        if let Some(cmd) = command {
                            let cmd = match cmd {
                                ManualSessionCommand::Toggle => {
                                    let mode = TranscriptionMode::from_u8(transcription_mode.load(Ordering::Relaxed));
                                    if mode == TranscriptionMode::RealTime {
                                        Self::toggle_capture(&audio_capture, &recording, &state_notify, feedback_sink.as_deref(), &backend_status);
                                        continue;
                                    }
                                    if current_manual_session.lock().is_some() {
                                        ManualSessionCommand::StopSession { responder: None }
                                    } else {
                                        ManualSessionCommand::StartSession { responder: None }
                                    }
                                }
                                ManualSessionCommand::StopSilentSession { session_id } => {
                                    let recording_id = current_manual_session
                                        .lock()
                                        .as_ref()
                                        .map(|session| session.session_id.clone());
                                    // A late request must not stop a newer session.
                                    if recording_id.as_deref() != Some(session_id.as_str()) {
                                        continue;
                                    }
                                    tracing::info!("Stopping session {} after a long silence", session_id);
                                    ManualSessionCommand::StopSession { responder: None }
                                }
                                cmd => cmd,
                            };
                            match cmd {
                                ManualSessionCommand::StartSession { mut responder } => {
                                    let current_mode = TranscriptionMode::from_u8(transcription_mode.load(Ordering::Relaxed));
                                    if current_mode == TranscriptionMode::Manual {
                                        // A new session clears the audio buffer, so wait until the
                                        // previous session has taken its audio. The drain gives up
                                        // after 2 s, so 3 s only trips on a stuck drain.
                                        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
                                        while finalizing_manual_session.load(Ordering::Relaxed)
                                            && tokio::time::Instant::now() < deadline
                                        {
                                            tokio::time::sleep(Duration::from_millis(10)).await;
                                        }
                                        if finalizing_manual_session.load(Ordering::Relaxed) {
                                            tracing::warn!("Cannot start new session: previous session is still finalizing");
                                            if let Some(responder) = responder.take() {
                                                let _ = responder.send(Err(anyhow::anyhow!(
                                                    "Cannot start new session while previous session is finalizing"
                                                )));
                                            }
                                            continue;
                                        }

                                        let new_session = ManualSession::new();
                                        let session_id = new_session.session_id.clone();

                                        let can_start = {
                                            let mut session_lock = current_manual_session.lock();
                                            if let Some(existing) = session_lock.as_ref() {
                                                // Check both the session state AND the actual recording flag
                                                // The recording flag may have been cleared by buffer overflow
                                                let actually_recording = recording.load(Ordering::Relaxed);
                                                if existing.is_recording && actually_recording {
                                                    tracing::warn!(
                                                        "Cannot start new session: existing session {} is still recording",
                                                        existing.session_id
                                                    );
                                                    if let Some(responder) = responder.take() {
                                                        let _ = responder.send(Err(anyhow::anyhow!(
                                                            "Cannot start new session: existing session {} is still recording",
                                                            existing.session_id
                                                        )));
                                                    }
                                                    false
                                                } else {
                                                    // Session exists but recording stopped (e.g. buffer overflow)
                                                    // Clear the old session and start fresh
                                                    if existing.is_recording && !actually_recording {
                                                        tracing::info!(
                                                            "Clearing stale session {} (recording flag is false)",
                                                            existing.session_id
                                                        );
                                                    }
                                                    *session_lock = Some(new_session);
                                                    true
                                                }
                                            } else {
                                                *session_lock = Some(new_session);
                                                true
                                            }
                                        };

                                        if !can_start {
                                            continue;
                                        }

                                        // Open the mic before touching the buffer or transcript,
                                        // so a failure leaves both alone.
                                        let mic_started = audio_capture.lock().start_recording();
                                        if let Err(e) = mic_started {
                                            tracing::warn!("Failed to start audio recording: {}", e);
                                            let _ = audio_capture.lock().stop_recording();
                                            *current_manual_session.lock() = None;
                                            backend_status.write().report_error(format!("Microphone failed: {e}"));
                                            if let Some(responder) = responder.take() {
                                                let _ = responder.send(Err(e));
                                            }
                                            continue;
                                        }

                                        // Atomically clear buffer and set session ID under both locks
                                        if let Some(ref audio_processor) = audio_processor_ref {
                                            audio_processor.start_new_manual_session(session_id.clone());
                                            tracing::info!("Set session ID to: {}", session_id);
                                        }

                                        // Clear transcript if configured to do so
                                        if manual_mode_config.clear_on_new_session {
                                            let mut transcript_history_lock = transcript_history.write();
                                            transcript_history_lock.clear();

                                            let mut audio_data = audio_visualization_data.write();
                                            audio_data.transcript.clear();
                                            audio_data.reset_requested = true;
                                        }

                                        // Set the flag only after the stream runs (prevents dropping initial audio)
                                        recording.store(true, Ordering::Release);
                                        state_notify.notify_waiters();

                                        // Play session start sound
                                        if let Some(player) = &feedback_sink {
                                            player.play(FeedbackEvent::SessionStart);
                                        }

                                        if let Some(responder) = responder.take() {
                                            let _ = responder.send(Ok(session_id));
                                        }
                                    } else {
                                        tracing::warn!("Cannot start manual session when not in manual mode");
                                        if let Some(responder) = responder.take() {
                                            let _ = responder.send(Err(anyhow::anyhow!(
                                                "Cannot start manual session when not in manual mode"
                                            )));
                                        }
                                    }
                                }
                                ManualSessionCommand::StopSession { mut responder } => {
                                    let current_mode = TranscriptionMode::from_u8(transcription_mode.load(Ordering::Relaxed));
                                    if current_mode == TranscriptionMode::Manual {
                                        // Move active session into processing state so a new one can begin immediately
                                        let session_id_opt = Self::move_session_to_processing(
                                            &current_manual_session,
                                            &processing_manual_session,
                                        );

                                        let session_id_opt = match session_id_opt {
                                            Some(session_id) => {
                                                session_ledger.lock().stopped(session_id.clone());
                                                // The task below closes the mic once the last word ends.
                                                Some(session_id)
                                            }
                                            None => {
                                                let processing_id =
                                                    Self::get_processing_session_id(&processing_manual_session);
                                                if let Some(session_id) = processing_id.clone() {
                                                    // Stop the audio stream FIRST
                                                    if let Err(e) = audio_capture.lock().stop_recording() {
                                                        tracing::warn!("Warning: Failed to stop audio recording: {}", e);
                                                    }

                                                    // Keep recording=true to allow channel to drain into manual_audio_buffer
                                                    // Will be set to false inside async task after sleep

                                                    Some(session_id)
                                                } else {
                                                    tracing::warn!("No active session to stop");
                                                    if let Some(responder) = responder.take() {
                                                        let _ = responder
                                                            .send(Err(anyhow::anyhow!("No active manual session to stop")));
                                                    }
                                                    None
                                                }
                                            }
                                        };

                                        if let Some(session_id) = session_id_opt.clone() {
                                            if let Some(audio_processor) = &audio_processor_ref {
                                                let audio_processor = audio_processor.clone();
                                                let processing_manual_session =
                                                    processing_manual_session.clone();
                                                let feedback_sink_for_task = feedback_sink.clone();
                                                let session_ledger_for_task = session_ledger.clone();
                                                let audio_viz_data = audio_visualization_data.clone();
                                                let captured_session_id = session_id.clone(); // Capture before spawning
                                                let recording_for_task = recording.clone();
                                                let state_notify_for_task = state_notify.clone();
                                                let audio_capture_for_drain = audio_capture.clone();
                                                let transcription_stats_for_drain = transcription_stats.clone();
                                                // Raised before the spawn, so a Start queued right behind
                                                // this Stop already waits for the drain.
                                                let finalizing_guard =
                                                    FinalizingGuard::new(finalizing_manual_session.clone());
                                                tokio::spawn(async move {
                                                    // People press Stop while the last word still sounds.
                                                    let tail_start = tokio::time::Instant::now();
                                                    let talking = audio_processor.wait_until_quiet(MAX_STOP_TAIL).await;
                                                    if let Err(e) = audio_capture_for_drain.lock().stop_recording() {
                                                        tracing::warn!("Warning: Failed to stop audio recording: {}", e);
                                                    }
                                                    tracing::info!(
                                                        "Stop: talking at stop: {}, mic closed after {} ms",
                                                        talking,
                                                        tail_start.elapsed().as_millis()
                                                    );

                                                    // Wait for channel to drain using sample counters
                                                    let sent_count = audio_capture_for_drain.lock().get_samples_sent_count();
                                                    let received_count = audio_processor.get_samples_received_count();

                                                    let start_time = tokio::time::Instant::now();
                                                    let max_wait = Duration::from_millis(2000); // 2-second timeout

                                                    loop {
                                                        let sent = sent_count.load(Ordering::Acquire);
                                                        let received = received_count.load(Ordering::Acquire);

                                                        if received >= sent {
                                                            tracing::info!("Channel drained: {} samples processed", received);
                                                            break;
                                                        }

                                                        if start_time.elapsed() > max_wait {
                                                            let lost = sent - received;
                                                            tracing::warn!(
                                                                "Warning: Channel drain timeout - {} samples still in flight",
                                                                lost
                                                            );
                                                            // Update stats
                                                            if let Some(mut stats) = transcription_stats_for_drain.try_lock() {
                                                                stats.record_audio_drop(lost as u64);
                                                            }
                                                            break;
                                                        }

                                                        tokio::time::sleep(Duration::from_millis(10)).await;
                                                    }

                                                    // NOW set recording=false after channel has drained
                                                    recording_for_task.store(false, Ordering::Release);
                                                    state_notify_for_task.notify_waiters();

                                                    // Set processing state to transcribing for manual session
                                                    {
                                                        let mut audio_data = audio_viz_data.write();
                                                        audio_data.set_processing_state(ProcessingState::Transcribing);
                                                    }

                                                    let transcription_result = audio_processor
                                                        .trigger_manual_transcription(sample_rate, Some(captured_session_id.clone()))
                                                        .await;

                                                    // The audio is taken now, so a new session may clear the
                                                    // buffer while this one is still being transcribed.
                                                    drop(finalizing_guard);

                                                    // The audio is only queued. Wait for its transcript, so
                                                    // `Completed` and the sound mean the text is out.
                                                    if transcription_result.is_ok() {
                                                        let changed = session_ledger_for_task.lock().notifier();
                                                        let deadline = tokio::time::Instant::now() + MANUAL_TRANSCRIPT_WAIT;
                                                        loop {
                                                            let notified = changed.notified();
                                                            tokio::pin!(notified);
                                                            notified.as_mut().enable();
                                                            if !session_ledger_for_task.lock().is_awaiting(&session_id) {
                                                                break;
                                                            }
                                                            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                                                                break;
                                                            }
                                                        }
                                                    }

                                                    if let Err(e) = transcription_result {
                                                        tracing::warn!(
                                                            "Failed to trigger manual transcription for session {}: {}",
                                                            session_id, e
                                                        );
                                                        Self::mark_processing_session_failed(
                                                            &processing_manual_session,
                                                            &session_id,
                                                        );

                                                        // Set processing state to error on manual transcription failure
                                                        {
                                                            let mut audio_data = audio_viz_data.write();
                                                            audio_data.set_processing_state(ProcessingState::Error);
                                                        }
                                                    } else if Self::clear_processing_session_if_matches(
                                                        &processing_manual_session,
                                                        &session_id,
                                                    ) {
                                                        // The queue accepted the audio, but inference may have failed.
                                                        {
                                                            let mut audio_data = audio_viz_data.write();
                                                            if audio_data.processing_state == ProcessingState::Error {
                                                                return;
                                                            }
                                                            audio_data.set_processing_state(ProcessingState::Completed);
                                                        }
                                                        if let Some(player) = &feedback_sink_for_task {
                                                            player.play(FeedbackEvent::SessionComplete);
                                                        }

                                                        // Brief delay then return to idle
                                                        tokio::time::sleep(Duration::from_millis(2000)).await;
                                                        {
                                                            let mut audio_data = audio_viz_data.write();
                                                            if audio_data.processing_state == ProcessingState::Completed
                                                                && audio_data.processing_state_duration() >= Duration::from_secs(2)
                                                            {
                                                                audio_data.set_processing_state(ProcessingState::Idle);
                                                            }
                                                        }
                                                    }
                                                });
                                                if let Some(responder) = responder.take() {
                                                    let _ = responder.send(Ok(()));
                                                }
                                            } else {
                                                tracing::warn!("Audio processor reference not available for manual transcription");
                                                if let Err(e) = audio_capture.lock().stop_recording() {
                                                    tracing::warn!("Warning: Failed to stop audio recording: {}", e);
                                                }
                                                Self::mark_processing_session_failed(
                                                    &processing_manual_session,
                                                    &session_id,
                                                );
                                                if let Some(responder) = responder.take() {
                                                    let _ = responder.send(Err(anyhow::anyhow!(
                                                        "Audio processor unavailable for manual transcription"
                                                    )));
                                                }
                                            }
                                        } else {
                                            if let Some(responder) = responder.take() {
                                                let _ = responder.send(Err(anyhow::anyhow!(
                                                    "No active manual session to stop"
                                                )));
                                            }
                                        }
                                    } else {
                                        tracing::warn!("Cannot stop manual session when not in manual mode");
                                        if let Some(responder) = responder.take() {
                                            let _ = responder.send(Err(anyhow::anyhow!(
                                                "Cannot stop manual session when not in manual mode"
                                            )));
                                        }
                                    }
                                }
                                ManualSessionCommand::CancelSession { mut responder } => {
                                    let current_mode = TranscriptionMode::from_u8(transcription_mode.load(Ordering::Relaxed));
                                    if current_mode == TranscriptionMode::Manual {
                                        // Cancel the newest session only: the recording one, or
                                        // else the last one stopped whose transcript is not out.
                                        let recording_id = current_manual_session
                                            .lock()
                                            .take()
                                            .map(|session| session.session_id);
                                        let cancelled = session_ledger.lock().cancel(recording_id);

                                        if let Some(session_id) = cancelled {
                                            Self::clear_processing_session_if_matches(
                                                &processing_manual_session,
                                                &session_id,
                                            );


                                            // Stop stream first, then clear flag
                                            if let Err(e) = audio_capture.lock().stop_recording() {
                                                tracing::warn!("Warning: Failed to stop audio recording: {}", e);
                                            }

                                            recording.store(false, Ordering::Release);
                                            state_notify.notify_waiters();

                                            // Play session cancel sound
                                            if let Some(player) = &feedback_sink {
                                                player.play(FeedbackEvent::SessionCancel);
                                            }

                                            if let Some(responder) = responder.take() {
                                                let _ = responder.send(Ok(()));
                                            }
                                        } else {
                                            tracing::warn!("No active session to cancel");
                                            if let Some(responder) = responder.take() {
                                                let _ = responder.send(Err(anyhow::anyhow!(
                                                    "No manual session to cancel"
                                                )));
                                            }
                                        }
                                    } else {
                                        tracing::warn!("Cannot cancel manual session when not in manual mode");
                                        if let Some(responder) = responder.take() {
                                            let _ = responder.send(Err(anyhow::anyhow!(
                                                "Cannot cancel manual session when not in manual mode"
                                            )));
                                        }
                                    }
                                }
                                ManualSessionCommand::SwitchMode(new_mode) => {
                                    let old_mode = TranscriptionMode::from_u8(transcription_mode.load(Ordering::Relaxed));
                                    transcription_mode.store(new_mode.as_u8(), Ordering::Relaxed);

                                    // The UI will detect this change and update the button layout automatically

                                    // Handle mode-specific cleanup
                                    match (old_mode, new_mode) {
                                        // Switching FROM RealTime TO Manual - stop realtime recording
                                        (TranscriptionMode::RealTime, TranscriptionMode::Manual) => {
                                            // Update session ID to None (will be set when session starts)
                                            if let Some(ref audio_processor) = audio_processor_ref {
                                                audio_processor.set_session_id(None);
                                                audio_processor.reset_vad_state();
                                                tracing::info!("Cleared session ID and reset VAD for manual mode");
                                            }

                                            // Stop the audio capture stream to ensure clean state
                                            if let Err(e) = audio_capture.lock().stop_recording() {
                                                tracing::warn!("Warning: Failed to stop audio recording during mode switch: {}", e);
                                            }

                                            recording.store(false, Ordering::Release);
                                            state_notify.notify_waiters();

                                            // Clear visualization to show we're now in manual mode
                                            let mut audio_data = audio_visualization_data.write();
                                            audio_data.is_speaking = false;
                                        }
                                        // Switching FROM Manual TO RealTime - cancel any manual session and start realtime recording
                                        (TranscriptionMode::Manual, TranscriptionMode::RealTime) => {
                                            // Promote any active session into processing state
                                            let session_id_opt = Self::move_session_to_processing(
                                                &current_manual_session,
                                                &processing_manual_session,
                                            );

                                            // Clear manual audio buffer BEFORE spawning task
                                            if let Some(audio_processor) = &audio_processor_ref {
                                                audio_processor.clear_manual_buffer();
                                                audio_processor.reset_vad_state();
                                            }

                                            if let Some(audio_processor) = &audio_processor_ref {
                                                if let Some(session_id) = session_id_opt {
                                                    let audio_processor = audio_processor.clone();
                                                    let processing_manual_session = processing_manual_session.clone();
                                                    let captured_session_id = session_id.clone(); // Capture before spawning
                                                    tokio::spawn(async move {
                                                        // Wait for any in-flight audio samples to be processed
                                                        tokio::time::sleep(Duration::from_millis(100)).await;

                                                        if let Err(e) =
                                                            audio_processor.trigger_manual_transcription(sample_rate, Some(captured_session_id.clone())).await
                                                        {
                                                            tracing::warn!(
                                                                "Failed to process final manual session during mode switch: {}",
                                                                e
                                                            );
                                                            Self::mark_processing_session_failed(
                                                                &processing_manual_session,
                                                                &session_id,
                                                            );
                                                        } else if Self::clear_processing_session_if_matches(
                                                            &processing_manual_session,
                                                            &session_id,
                                                        ) {
                                                            // Session completed during mode switch
                                                        }

                                                        // Update to realtime AFTER transcription completes
                                                        audio_processor.set_session_id(Some("realtime".to_string()));
                                                        tracing::info!("Set session ID to: realtime (after manual transcription completed)");
                                                    });
                                                } else {
                                                    // No pending session, update immediately
                                                    audio_processor.set_session_id(Some("realtime".to_string()));
                                                    tracing::info!("Set session ID to: realtime");
                                                }
                                            }

                                            // RealTime mode should start recording by default
                                            // First ensure clean state by stopping any existing stream
                                            if let Err(e) = audio_capture.lock().stop_recording() {
                                                tracing::warn!("Warning: Failed to stop audio recording during mode switch: {}", e);
                                            }

                                            Self::start_realtime_capture(&audio_capture, &recording, &state_notify, &backend_status);
                                        }
                                        // Same mode - no action needed
                                        _ => {}
                                    }
                                }
                                ManualSessionCommand::Toggle
                                | ManualSessionCommand::StopSilentSession { .. } => {
                                    unreachable!("converted to Start or Stop above")
                                }
                            }
                        } else {
                            // Channel closed, exit loop
                            break;
                        }
                    }
                    _ = notified => {
                        if !running.load(Ordering::Acquire) {
                            break;
                        }
                    }
                }
            }
        }));
    }

    fn move_session_to_processing(
        current_manual_session: &Arc<Mutex<Option<ManualSession>>>,
        processing_manual_session: &Arc<Mutex<Option<ManualProcessingSession>>>,
    ) -> Option<String> {
        let mut session_lock = current_manual_session.lock();
        if let Some(session) = session_lock.take() {
            let session_id = session.session_id.clone();
            let mut processing_lock = processing_manual_session.lock();
            let _ = processing_lock.replace(ManualProcessingSession::new(session));
            Some(session_id)
        } else {
            None
        }
    }

    fn get_processing_session_id(
        processing_manual_session: &Arc<Mutex<Option<ManualProcessingSession>>>,
    ) -> Option<String> {
        processing_manual_session
            .lock()
            .as_ref()
            .map(|processing| processing.session_id().to_string())
    }

    fn clear_processing_session_if_matches(
        processing_manual_session: &Arc<Mutex<Option<ManualProcessingSession>>>,
        session_id: &str,
    ) -> bool {
        let mut processing_lock = processing_manual_session.lock();
        if processing_lock
            .as_ref()
            .map(|processing| processing.session_id() == session_id)
            .unwrap_or(false)
        {
            processing_lock.take();
            true
        } else {
            false
        }
    }

    fn mark_processing_session_failed(
        processing_manual_session: &Arc<Mutex<Option<ManualProcessingSession>>>,
        session_id: &str,
    ) {
        let mut processing_lock = processing_manual_session.lock();
        if let Some(processing) = processing_lock.as_mut() {
            if processing.session_id() == session_id {
                processing.session.is_processing = false;
            }
        }
    }

    /// Starts a monitoring task that watches for recording state changes
    /// and manages the audio stream accordingly
    fn start_recording_monitor(&mut self) {
        let running = self.running.clone();
        let recording = self.recording.clone();
        let state_notify = self.state_notify.clone();
        let audio_capture = self.audio_capture.clone();

        self.recording_monitor_handle = Some(tokio::spawn(async move {
            let mut last_recording_state = false;

            while running.load(Ordering::Acquire) {
                let current_recording_state = recording.load(Ordering::Acquire);

                if current_recording_state != last_recording_state {
                    tracing::info!(
                        "Recording state changed: {} -> {}",
                        last_recording_state,
                        current_recording_state
                    );
                    last_recording_state = current_recording_state;
                    if current_recording_state {
                        // Wait one tick so normal startup is not treated as a stall.
                        let notified = state_notify.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        if running.load(Ordering::Acquire) && recording.load(Ordering::Acquire) {
                            let _ =
                                tokio::time::timeout(Duration::from_millis(100), notified).await;
                        }
                    }
                    continue;
                }

                // Watch for the device dying mid-session (unplug, audio server
                // restart, suspend). While idle, sleep until state changes.
                if current_recording_state {
                    if let Err(e) = audio_capture.lock().recover_if_stalled() {
                        tracing::error!("Failed to recover audio input: {}", e);
                    }
                    let notified = state_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    if running.load(Ordering::Acquire) && recording.load(Ordering::Acquire) {
                        let _ = tokio::time::timeout(Duration::from_millis(100), notified).await;
                    }
                } else {
                    let notified = state_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    if running.load(Ordering::Acquire) && !recording.load(Ordering::Acquire) {
                        notified.await;
                    }
                }
            }

            tracing::info!("Recording monitor task stopped");
        }));
    }

    /// Stops the audio capture and transcription process
    ///
    /// Terminates all audio processing and releases resources
    ///
    /// # Returns
    /// Result indicating success or an error with detailed message
    pub async fn stop(&mut self) -> Result<(), anyhow::Error> {
        // Stop the audio stream to save CPU when not recording
        if let Err(e) = self.audio_capture.lock().stop_recording() {
            tracing::warn!("Warning: Failed to stop audio recording: {}", e);
        }

        self.recording.store(false, Ordering::Release);
        self.state_notify.notify_waiters();

        Ok(())
    }

    /// Resumes audio processing after it has been stopped
    ///
    /// # Returns
    /// Result indicating success or error
    pub async fn resume(&mut self) -> Result<(), anyhow::Error> {
        if let Err(e) = self.audio_capture.lock().resume() {
            tracing::warn!("Failed to resume audio capture: {}", e);
            // Even if resume fails, we proceed since state is now "recording"
        }

        self.recording.store(true, Ordering::Release);
        self.state_notify.notify_waiters();
        Ok(())
    }

    /// Completely shuts down the audio capture and transcription process
    ///
    /// Terminates all audio processing and releases resources
    ///
    /// # Returns
    /// Result indicating success or an error with detailed message
    pub async fn shutdown(&mut self) -> Result<(), anyhow::Error> {
        tracing::info!("Shutting down transcriber...");
        self.running.store(false, Ordering::Release);
        self.recording.store(false, Ordering::Release);
        self.state_notify.notify_waiters();

        // Shutdown backend manager
        if let Some(tx) = self.backend_command_tx.take() {
            let _ = tx.send(BackendCommand::Shutdown);
        }

        // Stop audio capture
        self.audio_capture.lock().stop();

        let shutdown_timeout = Duration::from_secs(3);

        if let Some(handle) = self.recording_monitor_handle.take() {
            Self::wait_for_task(handle, "Recording monitor", shutdown_timeout).await;
        }

        if let Some(handle) = self.manual_session_handle.take() {
            Self::wait_for_task(handle, "Manual session processor", shutdown_timeout).await;
        }

        if let Some(handle) = self.audio_handle.take() {
            Self::wait_for_task(handle, "Audio processor", shutdown_timeout).await;
        }

        // Streaming worker holds no durable state; abort rather than waiting on
        // its blocking recv loop.
        if let Some(handle) = self.streaming_handle.take() {
            handle.abort();
        }

        if let Some(handle) = self.transcription_handle.take() {
            Self::wait_for_task(handle, "Transcription processor", shutdown_timeout).await;
        }

        if let Some(handle) = self.backend_manager_handle.take() {
            Self::wait_for_task(handle, "Backend manager", shutdown_timeout).await;
        }

        // Clean up transcription backend resources
        *self.backend.lock() = None;

        tracing::info!("Transcriber shut down successfully.");
        Ok(())
    }

    /// Toggles realtime capture between active and paused.
    pub fn toggle_recording(&mut self) {
        Self::toggle_capture(
            &self.audio_capture,
            &self.recording,
            &self.state_notify,
            self.feedback_sink.as_deref(),
            &self.backend_status,
        );
    }

    fn toggle_capture(
        audio_capture: &Mutex<AudioCapture>,
        recording: &AtomicBool,
        state_notify: &tokio::sync::Notify,
        feedback_sink: Option<&dyn FeedbackSink>,
        backend_status: &RwLock<BackendStatus>,
    ) {
        let was_recording = recording.load(Ordering::Acquire);

        // Stream and flag change in this order so no audio is dropped.
        if was_recording {
            if let Err(e) = audio_capture.lock().stop_recording() {
                tracing::warn!("Warning: Failed to stop audio recording: {}", e);
            }
            recording.store(false, Ordering::Release);
            state_notify.notify_waiters();
        } else {
            Self::start_realtime_capture(audio_capture, recording, state_notify, backend_status);
        }

        tracing::info!("Recording toggled: {} -> {}", was_recording, !was_recording);

        if let Some(feedback_sink) = feedback_sink {
            feedback_sink.play(if was_recording {
                FeedbackEvent::RecordStop
            } else {
                FeedbackEvent::RecordStart
            });
        }
    }

    /// Starts the stream, then raises the flag. The flag stays up on failure,
    /// so stall recovery keeps trying to reopen the device.
    fn start_realtime_capture(
        audio_capture: &Mutex<AudioCapture>,
        recording: &AtomicBool,
        state_notify: &tokio::sync::Notify,
        backend_status: &RwLock<BackendStatus>,
    ) {
        let started = audio_capture.lock().start_recording();
        if let Err(e) = started {
            tracing::warn!("Failed to start audio recording: {}", e);
            backend_status
                .write()
                .report_error(format!("Microphone failed: {e}"));
        }
        recording.store(true, Ordering::Release);
        state_notify.notify_waiters();
    }

    /// Returns the current transcript history
    ///
    /// # Returns
    /// A string containing all transcribed text so far
    pub fn get_transcript(&self) -> String {
        match self.transcript_history.try_read() {
            Some(history) => history.clone(),
            None => self.transcript_history.read().clone(),
        }
    }

    /// Returns the transcription statistics
    ///
    /// # Returns
    /// A formatted string containing transcription performance statistics
    pub fn get_stats_report(&self) -> String {
        match self.transcription_stats.try_lock() {
            Some(stats) => stats.report(),
            None => self.transcription_stats.lock().report(),
        }
    }

    /// Prints the current transcription statistics to console
    ///
    /// Useful for debugging or on-demand performance reporting
    pub fn print_stats(&self) {
        if let Some(stats_reporter) = &self.stats_reporter {
            stats_reporter.print_stats();
        }
    }

    /// Get the audio visualization data reference
    pub fn get_audio_visualization_data(&self) -> Arc<RwLock<AudioVisualizationData>> {
        self.audio_visualization_data.clone()
    }

    /// Get the running state reference
    pub fn get_running(&self) -> Arc<AtomicBool> {
        self.running.clone()
    }

    /// Get the recording state reference
    pub fn get_recording(&self) -> Arc<AtomicBool> {
        self.recording.clone()
    }

    /// Get the transcript history reference
    pub fn get_transcript_history(&self) -> Arc<RwLock<String>> {
        self.transcript_history.clone()
    }

    /// Get the transcript receiver for listening to new transcriptions
    pub fn get_transcript_rx(&self) -> broadcast::Receiver<TranscriptionMessage> {
        self.transcript_tx.subscribe()
    }

    /// Shared transcription language. A write applies from the next recording on.
    pub fn get_language(&self) -> Arc<RwLock<String>> {
        self.language.clone()
    }

    /// Get the current transcription mode
    pub fn get_transcription_mode(&self) -> TranscriptionMode {
        TranscriptionMode::from_u8(self.transcription_mode.load(Ordering::Relaxed))
    }

    /// Set processing state in the audio visualization data
    pub fn set_processing_state(&self, state: ProcessingState) {
        let mut audio_data = self.audio_visualization_data.write();
        audio_data.set_processing_state(state);
    }

    pub fn get_manual_session_sender(&self) -> mpsc::Sender<ManualSessionCommand> {
        self.manual_session_tx.clone()
    }

    pub fn get_transcription_mode_ref(&self) -> Arc<AtomicU8> {
        self.transcription_mode.clone()
    }

    /// Get audio processor reference for direct control
    pub fn get_audio_processor(&self) -> Option<Arc<AudioProcessor>> {
        self.audio_processor_ref.clone()
    }

    /// Get the shared backend status reference
    pub fn get_backend_status(&self) -> Arc<RwLock<BackendStatus>> {
        self.backend_status.clone()
    }

    /// Get a command sender for backend operations (reload, shutdown)
    pub fn backend_command_sender(&self) -> Option<mpsc::UnboundedSender<BackendCommand>> {
        self.backend_command_tx.clone()
    }

    /// Set the transcription mode
    pub fn set_transcription_mode(&mut self, mode: TranscriptionMode) {
        self.transcription_mode
            .store(mode.as_u8(), Ordering::Relaxed);
        tracing::info!("Transcription mode changed to: {:?}", mode);
    }

    /// Start a new manual transcription session
    pub async fn start_manual_session(&self) -> Result<String, anyhow::Error> {
        if TranscriptionMode::from_u8(self.transcription_mode.load(Ordering::Relaxed))
            != TranscriptionMode::Manual
        {
            return Err(anyhow::anyhow!(
                "Cannot start manual session when not in manual mode"
            ));
        }

        let (tx, rx) = oneshot::channel();
        self.manual_session_tx
            .send(ManualSessionCommand::StartSession {
                responder: Some(tx),
            })
            .await
            .map_err(|e| anyhow::anyhow!("Failed to send start session command: {}", e))?;

        rx.await
            .map_err(|_| anyhow::anyhow!("Start session response channel closed"))?
    }

    /// Stop the current manual transcription session and trigger processing
    pub async fn stop_manual_session(&self) -> Result<(), anyhow::Error> {
        if TranscriptionMode::from_u8(self.transcription_mode.load(Ordering::Relaxed))
            != TranscriptionMode::Manual
        {
            return Err(anyhow::anyhow!(
                "Cannot stop manual session when not in manual mode"
            ));
        }

        let (tx, rx) = oneshot::channel();
        self.manual_session_tx
            .send(ManualSessionCommand::StopSession {
                responder: Some(tx),
            })
            .await
            .map_err(|e| anyhow::anyhow!("Failed to send stop session command: {}", e))?;

        rx.await
            .map_err(|_| anyhow::anyhow!("Stop session response channel closed"))?
    }

    /// Cancel the current manual transcription session
    pub async fn cancel_manual_session(&self) -> Result<(), anyhow::Error> {
        if TranscriptionMode::from_u8(self.transcription_mode.load(Ordering::Relaxed))
            != TranscriptionMode::Manual
        {
            return Err(anyhow::anyhow!(
                "Cannot cancel manual session when not in manual mode"
            ));
        }

        let (tx, rx) = oneshot::channel();
        self.manual_session_tx
            .send(ManualSessionCommand::CancelSession {
                responder: Some(tx),
            })
            .await
            .map_err(|e| anyhow::anyhow!("Failed to send cancel session command: {}", e))?;

        rx.await
            .map_err(|_| anyhow::anyhow!("Cancel session response channel closed"))?
    }

    /// Get the status of the current manual session
    pub fn get_manual_session_status(&self) -> Option<ManualSessionStatus> {
        if TranscriptionMode::from_u8(self.transcription_mode.load(Ordering::Relaxed))
            != TranscriptionMode::Manual
        {
            return None;
        }

        {
            let current_session = self.current_manual_session.lock();
            if let Some(session) = current_session.as_ref() {
                return Some(session.get_status());
            }
        }

        let processing_session = self.processing_manual_session.lock();
        processing_session
            .as_ref()
            .map(|session| session.get_status())
    }

    /// Check if there's an active manual session
    pub fn has_active_manual_session(&self) -> bool {
        if TranscriptionMode::from_u8(self.transcription_mode.load(Ordering::Relaxed))
            != TranscriptionMode::Manual
        {
            return false;
        }

        {
            let current_session = self.current_manual_session.lock();
            if let Some(session) = current_session.as_ref() {
                if session.is_recording || session.is_processing {
                    return true;
                }
            }
        }

        self.processing_manual_session.lock().is_some()
    }
}
