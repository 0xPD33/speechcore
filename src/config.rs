use crate::backend::BackendConfig;
#[cfg(feature = "vad-silero")]
use crate::silero_audio_processor::VadConfig as SileroVadConfig;
#[cfg(feature = "backend-ctranslate2")]
use ct2rs::WhisperOptions;
use serde::{Deserialize, Serialize};

/// Audio sample rate in Hz - hardcoded to 16000 (required by Silero VAD)
pub const SAMPLE_RATE: usize = 16000;

/// Audio processor configuration parameters for general audio processing
/// This is separate from the VAD-specific settings
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioProcessorConfig {
    /// The global buffer size used throughout the application
    /// This is the fundamental audio processing block size in samples
    /// Also used for visualization sample count
    pub buffer_size: usize,
    /// Microphone to record from: part of its name, matched without case.
    /// The system default input when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_device: Option<String>,
}

impl Default for AudioProcessorConfig {
    fn default() -> Self {
        Self {
            buffer_size: 1024,
            input_device: None,
        }
    }
}

/// Configuration for general core settings
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralConfig {
    /// Main model to use for transcription
    pub model: String,
    /// Language for transcription
    pub language: String,
    /// Transcription mode: "realtime" or "manual"
    pub transcription_mode: String,
}

impl Default for GeneralConfig {
    fn default() -> Self {
        Self {
            model: "small.en".to_string(),
            language: "en".to_string(),
            transcription_mode: "manual".to_string(),
        }
    }
}

/// Configuration for real-time transcription mode
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RealtimeModeConfig {
    /// Maximum audio buffer duration in seconds for VAD history
    pub max_buffer_duration_sec: f32,

    /// Maximum number of speech segments to keep in buffer
    pub max_segment_count: usize,
}

impl Default for RealtimeModeConfig {
    fn default() -> Self {
        Self {
            max_buffer_duration_sec: 30.0,
            max_segment_count: 20,
        }
    }
}

/// Configuration for manual transcription mode
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ManualModeConfig {
    /// Longest audio in seconds that waits for Stop (default: 600). Only
    /// `disable_chunking` keeps audio until Stop, so only then it limits a session.
    pub max_recording_duration_secs: u32,

    /// Seconds without speech after which a chunked session stops by itself
    /// (default: 300). 0 turns the stop off. Silent chunks are not transcribed.
    pub silence_stop_secs: u32,

    /// Whether to clear previous transcript when starting new session
    pub clear_on_new_session: bool,

    /// Keep each session's audio and chunk details, and send them with the final
    /// transcript as a `SessionRecord` (default: false).
    pub record_sessions: bool,

    /// Send the session text while it records, as non-final messages that
    /// change at each update (default: false). It costs model time while the
    /// user speaks, so it suits a fast model on a GPU. A pass longer than 2 s
    /// ends the previews of the session.
    pub live_preview: bool,

    /// Seconds of audio that each chunk aims for. `None` uses the value of the
    /// loaded model: 29 s for Whisper's 30 s window, 60 s for Parakeet.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_duration_seconds: Option<f32>,

    /// EXPERIMENTAL: Disable chunking for manual mode transcription (default: false)
    /// When enabled, processes entire recording as single segment (no chunk limit)
    /// Note: May consume more memory for very long recordings
    /// Note: many transcription models are trained on short chunks, so very long audio may have issues
    pub disable_chunking: bool,
}

impl Default for ManualModeConfig {
    fn default() -> Self {
        Self {
            max_recording_duration_secs: 600,
            silence_stop_secs: 300,
            clear_on_new_session: true,
            record_sessions: false,
            live_preview: false,
            chunk_duration_seconds: None, // The loaded model decides
            disable_chunking: false,      // Chunking enabled by default
        }
    }
}

/// Configuration for debugging and development
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DebugConfig {
    /// Whether to log statistics
    pub log_stats_enabled: bool,
}

/// Configuration for transcription post-processing
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PostProcessConfig {
    /// Enable post-processing of transcriptions
    pub enabled: bool,
    /// Remove leading dashes from transcriptions
    pub remove_leading_dashes: bool,
    /// Remove trailing dashes from transcriptions
    pub remove_trailing_dashes: bool,
    /// Normalize whitespace (collapse multiple spaces, remove leading/trailing)
    pub normalize_whitespace: bool,
    /// Drop standalone filler words such as "um" and "uh"
    pub remove_fillers: bool,
    /// Collapse an immediately repeated word ("the the" -> "the").
    /// Off by default: doubles like "had had" and "that that" are legitimate.
    pub collapse_repeated_words: bool,
    /// Capitalize the first letter of each sentence.
    /// Off by default: every current backend already capitalizes, and it is
    /// wrong when dictating shell commands.
    pub capitalize_sentences: bool,
    /// Append a full stop when the text ends without terminal punctuation.
    /// Off by default for the same reason as `capitalize_sentences`.
    pub ensure_terminal_punctuation: bool,
    /// Whole-word replacements, matched without case: `"nix os" = "NixOS"`.
    /// Fixes names and jargon for every backend.
    pub replacements: std::collections::BTreeMap<String, String>,
}

impl Default for PostProcessConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            remove_leading_dashes: true,
            remove_trailing_dashes: true,
            normalize_whitespace: true,
            remove_fillers: true,
            collapse_repeated_words: false,
            capitalize_sentences: false,
            ensure_terminal_punctuation: false,
            replacements: Default::default(),
        }
    }
}

/// VAD sensitivity presets for different acoustic environments
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum VadSensitivity {
    /// Less sensitive - reduces false positives in noisy environments
    Low,
    /// Balanced - good for most environments (default)
    #[default]
    Medium,
    /// More sensitive - catches quiet speech, may trigger on background noise
    High,
    /// Most sensitive - for very quiet or distant speech in a quiet room
    VeryHigh,
}

impl VadSensitivity {
    /// Get the speech detection threshold for this sensitivity level.
    /// Low is the upstream Silero default.
    pub fn threshold(&self) -> f32 {
        match self {
            VadSensitivity::Low => 0.5,
            VadSensitivity::Medium => 0.4,
            VadSensitivity::High => 0.3,
            VadSensitivity::VeryHigh => 0.2,
        }
    }

    /// Get the speech end threshold (hysteresis) for this sensitivity level
    pub fn speech_end_threshold(&self) -> f32 {
        match self {
            VadSensitivity::Low => 0.35,
            VadSensitivity::Medium => 0.25,
            VadSensitivity::High => 0.15,
            VadSensitivity::VeryHigh => 0.1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SpeechConfig {
    /// General core configuration
    pub general_config: GeneralConfig,

    /// Backend configuration (includes backend selection)
    pub backend_config: BackendConfig,

    /// Audio processing configuration
    pub audio_processor_config: AudioProcessorConfig,

    /// Real-time transcription mode configuration
    pub realtime_mode_config: RealtimeModeConfig,

    /// Manual transcription mode configuration
    pub manual_mode_config: ManualModeConfig,

    /// Voice Activity Detection configuration
    pub vad_config: VadConfigSerde,

    /// Common transcription options shared across all backends
    pub common_transcription_options: CommonTranscriptionOptions,

    /// CTranslate2-specific options
    pub ctranslate2_options: CT2Options,

    /// Whisper.cpp-specific options
    pub whisper_cpp_options: WhisperCppOptions,

    /// Moonshine-specific options
    pub moonshine_options: MoonshineOptions,

    /// Parakeet TDT-specific options
    pub parakeet_options: ParakeetOptions,

    /// Nemotron 3.5 ASR-specific options
    pub nemotron_options: NemotronOptions,

    /// Debug and development configuration
    pub debug_config: DebugConfig,

    /// Transcription post-processing configuration
    pub post_process_config: PostProcessConfig,

    /// Deprecated legacy field - use backend_config instead
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_type: Option<String>,

    /// Deprecated legacy field - use backend_config instead
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

/// Common transcription options shared across all backends
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CommonTranscriptionOptions {
    /// Beam search width (1 = greedy/fastest, higher = more accurate but slower)
    pub beam_size: usize,
    /// Beam search patience factor
    pub patience: f32,
    /// Custom vocabulary words/phrases to bias during decoding (supported by Whisper and Moonshine v2).
    #[serde(default)]
    pub vocabulary: Vec<String>,
}

impl Default for CommonTranscriptionOptions {
    fn default() -> Self {
        Self {
            beam_size: 5,
            patience: 1.0,
            vocabulary: Vec::new(),
        }
    }
}

/// CTranslate2-specific transcription options
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CT2Options {
    /// Penalty for repeated tokens
    pub repetition_penalty: f32,
}

impl Default for CT2Options {
    fn default() -> Self {
        Self {
            repetition_penalty: 1.25,
        }
    }
}

/// Whisper.cpp internal thresholds - hardcoded to whisper.cpp defaults
pub const WHISPER_ENTROPY_THOLD: f32 = 2.4;
pub const WHISPER_LOGPROB_THOLD: f32 = -1.0;
pub const WHISPER_NO_SPEECH_THOLD: f32 = 0.6;

/// Whisper.cpp-specific transcription options
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WhisperCppOptions {
    pub temperature: f32,
    pub suppress_blank: bool,
    pub no_context: bool,
    pub max_tokens: i32,
    /// Words and names to bias recognition toward (custom vocabulary).
    /// Long recordings append each chunk's context after it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_prompt: Option<String>,
}

impl Default for WhisperCppOptions {
    fn default() -> Self {
        Self {
            temperature: 0.2,     // Gentle sampling bump to match packaged config
            suppress_blank: true, // Skip blank segments
            no_context: true,     // Disable context to prevent double transcriptions
            max_tokens: 0,        // No limit
            initial_prompt: None,
        }
    }
}

/// Moonshine-specific options
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MoonshineOptions {
    /// Whether to use cached decoder (prefill + decode steps) for faster inference
    pub enable_cache: bool,
    /// Minimum milliseconds between decoder passes during live streaming (Moonshine v2).
    pub decode_interval_ms: u32,
}

impl Default for MoonshineOptions {
    fn default() -> Self {
        Self {
            enable_cache: false,
            decode_interval_ms: 500,
        }
    }
}

/// Parakeet TDT-specific options
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ParakeetOptions {}

/// Nemotron 3.5 ASR-specific options
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NemotronOptions {
    /// Target language locale for the lang-ID prompt (e.g. "en-US", "de-DE",
    /// or "auto" for built-in language detection). Empty falls back to en-US.
    pub language: String,
}

impl Default for NemotronOptions {
    fn default() -> Self {
        Self {
            language: "en-US".to_string(),
        }
    }
}

/// Configuration for Voice Activity Detection
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfigSerde {
    /// VAD sensitivity preset for different acoustic environments
    /// Low: Reduces false positives in noisy environments
    /// Medium: Balanced for most environments (default)
    /// High: Catches quiet speech, may trigger on background noise
    pub sensitivity: VadSensitivity,
    /// Number of frames before confirming speech
    pub hangbefore_frames: usize,
    /// Number of frames after speech before ending segment
    pub hangover_frames: usize,
    /// Number of non-speech frames to tolerate in PossibleSpeech before giving up
    pub silence_tolerance_frames: usize,
    /// Exponential moving average smoothing factor (0.0-1.0)
    pub speech_prob_smoothing: f32,
}

impl Default for VadConfigSerde {
    fn default() -> Self {
        Self {
            sensitivity: VadSensitivity::default(), // Medium sensitivity (threshold: 0.4, speech_end: 0.25)
            hangbefore_frames: 5,                   // 50ms - capture more lead-in audio
            hangover_frames: 30,                    // 300ms - keep more trailing audio
            silence_tolerance_frames: 8,            // 80ms - tolerate more pauses
            speech_prob_smoothing: 0.3,             // EMA smoothing factor (production standard)
        }
    }
}

/// Silero v5 is a stateful recurrent model and MUST be fed contiguous,
/// non-overlapping 512-sample frames; the legacy 10ms (160-sample) hop re-fed
/// overlapping audio and corrupted its recurrent state. So each VAD frame is now
/// 32ms. The configured hang/tolerance frame-counts are expressed in legacy 10ms
/// units, so rescale them to 32ms frames to preserve their intended durations.
#[cfg(feature = "vad-silero")]
fn rescale_vad_frames(frames: usize, frame_size: usize) -> usize {
    const LEGACY_HOP: usize = 160;
    if frames == 0 {
        0
    } else {
        ((frames * LEGACY_HOP + frame_size / 2) / frame_size).max(1)
    }
}

#[cfg(feature = "vad-silero")]
impl SileroVadConfig {
    pub fn from_config(
        vad_config: &VadConfigSerde,
        realtime_config: &RealtimeModeConfig,
        _buffer_size: usize,
        sample_rate: usize,
    ) -> Self {
        let frame_size = 512;
        Self {
            threshold: vad_config.sensitivity.threshold(),
            frame_size,
            sample_rate,
            hangbefore_frames: rescale_vad_frames(vad_config.hangbefore_frames, frame_size),
            hangover_frames: rescale_vad_frames(vad_config.hangover_frames, frame_size),
            hop_samples: frame_size, // non-overlapping: feed Silero contiguous 512-sample frames
            max_buffer_duration: (realtime_config.max_buffer_duration_sec * sample_rate as f32)
                as usize,
            max_segment_count: realtime_config.max_segment_count,
            silence_tolerance_frames: rescale_vad_frames(
                vad_config.silence_tolerance_frames,
                frame_size,
            ),
            speech_end_threshold: vad_config.sensitivity.speech_end_threshold(),
            speech_prob_smoothing: vad_config.speech_prob_smoothing,
        }
    }
}

#[cfg(feature = "vad-silero")]
impl From<(VadConfigSerde, RealtimeModeConfig, usize, usize)> for SileroVadConfig {
    fn from(
        (config, realtime_config, _buffer_size, sample_rate): (
            VadConfigSerde,
            RealtimeModeConfig,
            usize,
            usize,
        ),
    ) -> Self {
        let frame_size = 512;
        Self {
            threshold: config.sensitivity.threshold(),
            frame_size,
            sample_rate,
            hangbefore_frames: rescale_vad_frames(config.hangbefore_frames, frame_size),
            hangover_frames: rescale_vad_frames(config.hangover_frames, frame_size),
            hop_samples: frame_size, // non-overlapping: feed Silero contiguous 512-sample frames
            max_buffer_duration: (realtime_config.max_buffer_duration_sec * sample_rate as f32)
                as usize,
            max_segment_count: realtime_config.max_segment_count,
            silence_tolerance_frames: rescale_vad_frames(
                config.silence_tolerance_frames,
                frame_size,
            ),
            speech_end_threshold: config.sensitivity.speech_end_threshold(),
            speech_prob_smoothing: config.speech_prob_smoothing,
        }
    }
}

impl SpeechConfig {
    /// Migrate legacy compute_type/device fields to new backend_config
    pub fn migrate_legacy_config(&mut self) {
        if let (Some(compute_type), Some(device)) = (&self.compute_type, &self.device) {
            let is_default_config = self.backend_config.threads == num_cpus::get().min(4)
                && !self.backend_config.gpu_enabled;

            if is_default_config {
                tracing::info!(
                    "Migrating legacy config fields (compute_type={}, device={}) to backend_config",
                    compute_type,
                    device
                );

                #[cfg(feature = "backend-ctranslate2")]
                {
                    self.backend_config = crate::backend::ctranslate2::migrate_legacy_config(
                        compute_type,
                        device,
                        None,
                    );
                }
                #[cfg(not(feature = "backend-ctranslate2"))]
                {
                    tracing::warn!(
                        "Legacy CTranslate2 config fields are present, but `backend-ctranslate2` is disabled"
                    );
                }
                self.compute_type = None;
                self.device = None;
            }
        }

        // Ensure whisper.cpp does not reuse context across sessions (prevents duplicate transcriptions)
        if !self.whisper_cpp_options.no_context {
            tracing::info!(
                "Enabling whisper_cpp_options.no_context to prevent cross-session duplication"
            );
            self.whisper_cpp_options.no_context = true;
        }

        // Bring legacy configs up to current default temperature if they were using the old default
        if (self.whisper_cpp_options.temperature - 0.0).abs() < f32::EPSILON {
            self.whisper_cpp_options.temperature = 0.2;
        }
    }
}

#[cfg(feature = "backend-ctranslate2")]
impl CT2Options {
    /// Convert to ct2rs::WhisperOptions, combining with common options
    pub fn to_whisper_options(
        &self,
        common_options: &CommonTranscriptionOptions,
    ) -> WhisperOptions {
        WhisperOptions {
            beam_size: common_options.beam_size,
            patience: common_options.patience,
            repetition_penalty: self.repetition_penalty,
            ..Default::default()
        }
    }
}

#[cfg(feature = "backend-ctranslate2")]
pub fn migrate_legacy_ctranslate2_config(
    compute_type: &str,
    device: &str,
    threads: Option<usize>,
) -> crate::backend::BackendConfig {
    crate::backend::ctranslate2::migrate_legacy_config(compute_type, device, threads)
}
