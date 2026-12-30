//! Multi-backend transcription abstraction
//!
//! This module provides a unified interface for different transcription backends,
//! allowing runtime selection between CTranslate2, whisper.cpp, and future backends.
//!
//! # Architecture
//! - Enum-based dispatch for zero-cost abstraction
//! - Backend-agnostic configuration with capability negotiation
//! - Single backend loaded at runtime
//! - Maintains all current features (stats, options, error handling)

#[cfg(feature = "backend-ctranslate2")]
pub mod ctranslate2;
pub mod factory;
#[cfg(feature = "backend-granite")]
pub mod granite;
#[cfg(feature = "backend-moonshine")]
pub mod moonshine;
#[cfg(feature = "backend-nemotron")]
pub mod nemotron;
#[cfg(any(
    feature = "backend-moonshine",
    feature = "backend-parakeet",
    feature = "backend-nemotron",
    feature = "backend-granite",
    feature = "vad-silero"
))]
pub mod onnx_utils;
#[cfg(feature = "backend-parakeet")]
pub mod parakeet;
#[cfg(feature = "backend-tinyasr")]
pub mod tinyasr;
pub mod traits;
#[cfg(feature = "backend-whisper-cpp")]
pub mod whisper_cpp;

use serde::{Deserialize, Serialize};
use std::fmt;

/// Identifies which backend implementation to use
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendType {
    /// CTranslate2 backend (current default)
    #[serde(alias = "ct2", alias = "ctranslate2")]
    CTranslate2,

    /// whisper.cpp backend via whisper-rs bindings
    #[serde(alias = "whisper-cpp", alias = "whispercpp")]
    WhisperCpp,

    /// Moonshine ONNX backend
    #[serde(alias = "moonshine")]
    Moonshine,

    /// NVIDIA Parakeet backend (future)
    Parakeet,

    /// NVIDIA Nemotron 3.5 ASR streaming backend
    #[serde(alias = "nemotron")]
    Nemotron,

    /// IBM Granite Speech 5.0 TurboCTC ONNX backend
    #[serde(alias = "granite")]
    Granite,

    /// Telegram TinyASR INT4 Zipformer/Zapformer backend
    #[serde(alias = "tinyasr", alias = "tiny-asr")]
    TinyAsr,
}

#[allow(clippy::derivable_impls)]
impl Default for BackendType {
    fn default() -> Self {
        #[cfg(feature = "backend-ctranslate2")]
        {
            Self::CTranslate2
        }
        #[cfg(all(not(feature = "backend-ctranslate2"), feature = "backend-moonshine"))]
        {
            Self::Moonshine
        }
        #[cfg(all(
            not(feature = "backend-ctranslate2"),
            not(feature = "backend-moonshine"),
            feature = "backend-parakeet"
        ))]
        {
            Self::Parakeet
        }
        #[cfg(all(
            not(feature = "backend-ctranslate2"),
            not(feature = "backend-moonshine"),
            not(feature = "backend-parakeet"),
            feature = "backend-whisper-cpp"
        ))]
        {
            Self::WhisperCpp
        }
        #[cfg(all(
            not(feature = "backend-ctranslate2"),
            not(feature = "backend-moonshine"),
            not(feature = "backend-parakeet"),
            not(feature = "backend-whisper-cpp")
        ))]
        {
            Self::CTranslate2
        }
    }
}

impl fmt::Display for BackendType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendType::CTranslate2 => write!(f, "ctranslate2"),
            BackendType::WhisperCpp => write!(f, "whisper_cpp"),
            BackendType::Moonshine => write!(f, "moonshine"),
            BackendType::Parakeet => write!(f, "parakeet"),
            BackendType::Nemotron => write!(f, "nemotron"),
            BackendType::Granite => write!(f, "granite"),
            BackendType::TinyAsr => write!(f, "tiny_asr"),
        }
    }
}

/// Quantization level for model inference
/// Backends interpret this based on their capabilities
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum QuantizationLevel {
    /// Highest precision, slower inference
    /// - CTranslate2: FLOAT32 or FLOAT16
    /// - whisper.cpp: f32 or f16
    High,

    /// Balanced precision and speed (default)
    /// - CTranslate2: FLOAT16 or INT8
    /// - whisper.cpp: q5_1 or q8_0
    #[default]
    Medium,

    /// Lowest precision, fastest inference
    /// - CTranslate2: INT8
    /// - whisper.cpp: q4_0 or q5_0
    Low,
}

/// A concrete quantization supported by a backend/model pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantOption {
    pub level: QuantizationLevel,
    /// Human-readable format name shown in the UI (e.g. "F16", "Q8_0", "INT8").
    pub label: &'static str,
    /// Requires an active GPU execution provider; blocked on CPU-only setups.
    pub gpu_only: bool,
}

/// Whether this build has a compiled GPU execution provider for `backend`.
pub fn backend_has_gpu_support(backend: BackendType) -> bool {
    match backend {
        BackendType::WhisperCpp => cfg!(any(feature = "whisper-cpp-vulkan", target_os = "macos")),
        BackendType::CTranslate2 | BackendType::TinyAsr => false,
        BackendType::Moonshine
        | BackendType::Parakeet
        | BackendType::Nemotron
        | BackendType::Granite => cfg!(any(
            feature = "ort-cuda",
            feature = "ort-tensorrt",
            feature = "ort-coreml",
            feature = "ort-directml",
            feature = "ort-rocm"
        )),
    }
}

/// All quantization variants that `backend` + `model` can load.
pub fn supported_quantizations(backend: BackendType, model: &str) -> &'static [QuantOption] {
    match backend {
        BackendType::WhisperCpp => {
            if model.starts_with("medium") || model.starts_with("large") {
                &[
                    QuantOption {
                        level: QuantizationLevel::High,
                        label: "F16",
                        gpu_only: true,
                    },
                    QuantOption {
                        level: QuantizationLevel::Medium,
                        label: "Q8_0",
                        gpu_only: false,
                    },
                    QuantOption {
                        level: QuantizationLevel::Low,
                        label: "Q5_0",
                        gpu_only: false,
                    },
                ]
            } else {
                &[
                    QuantOption {
                        level: QuantizationLevel::High,
                        label: "F16",
                        gpu_only: false,
                    },
                    QuantOption {
                        level: QuantizationLevel::Medium,
                        label: "Q8_0",
                        gpu_only: false,
                    },
                    QuantOption {
                        level: QuantizationLevel::Low,
                        label: "Q5_1",
                        gpu_only: false,
                    },
                ]
            }
        }
        BackendType::CTranslate2 => &[
            QuantOption {
                level: QuantizationLevel::High,
                label: "FP16",
                gpu_only: true,
            },
            QuantOption {
                level: QuantizationLevel::Medium,
                label: "INT8_FP16",
                gpu_only: true,
            },
            QuantOption {
                level: QuantizationLevel::Low,
                label: "INT8",
                gpu_only: false,
            },
        ],
        BackendType::Moonshine => {
            let id = model.strip_prefix("moonshine-").unwrap_or(model);
            if id.starts_with("streaming-") {
                &[
                    QuantOption {
                        level: QuantizationLevel::High,
                        label: "FP32",
                        gpu_only: true,
                    },
                    QuantOption {
                        level: QuantizationLevel::Medium,
                        label: "INT8",
                        gpu_only: false,
                    },
                ]
            } else {
                &[QuantOption {
                    level: QuantizationLevel::High,
                    label: "FP32",
                    gpu_only: false,
                }]
            }
        }
        BackendType::Parakeet => &[QuantOption {
            level: QuantizationLevel::Medium,
            label: "INT8",
            gpu_only: false,
        }],
        BackendType::Nemotron => &[QuantOption {
            level: QuantizationLevel::Low,
            label: "INT4",
            gpu_only: false,
        }],
        BackendType::Granite => &[QuantOption {
            level: QuantizationLevel::Medium,
            label: "INT8",
            gpu_only: false,
        }],
        BackendType::TinyAsr => &[QuantOption {
            level: QuantizationLevel::Low,
            label: "INT4",
            gpu_only: false,
        }],
    }
}

/// Quantizations allowed for `backend` + `model` given the current GPU state.
pub fn available_quantizations(
    backend: BackendType,
    model: &str,
    gpu_enabled: bool,
) -> Vec<QuantOption> {
    let gpu_ok = gpu_enabled && backend_has_gpu_support(backend);
    let all = supported_quantizations(backend, model);
    let allowed: Vec<QuantOption> = all
        .iter()
        .copied()
        .filter(|q| !q.gpu_only || gpu_ok)
        .collect();
    if allowed.is_empty() {
        all.to_vec()
    } else {
        allowed
    }
}

/// Clamp `requested` to a quantization allowed on the current hardware.
pub fn effective_quantization(
    backend: BackendType,
    model: &str,
    requested: QuantizationLevel,
    gpu_enabled: bool,
) -> QuantizationLevel {
    let allowed = available_quantizations(backend, model, gpu_enabled);
    if allowed.iter().any(|q| q.level == requested) {
        requested
    } else {
        allowed.first().map(|q| q.level).unwrap_or(requested)
    }
}

/// Backend-agnostic configuration for transcription
/// Each backend interprets these generic options based on its capabilities
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BackendConfig {
    /// Backend type to use (ctranslate2, whisper_cpp, moonshine, parakeet)
    pub backend: BackendType,

    /// Number of CPU threads to use for inference
    /// Backends may adjust based on their threading model
    pub threads: usize,

    /// Whether to enable GPU acceleration if available
    /// - CTranslate2: CUDA support
    /// - whisper.cpp: CUDA/Metal/Vulkan support
    pub gpu_enabled: bool,

    /// Quantization level for model weights
    /// Backends translate this to their specific quantization formats
    pub quantization_level: QuantizationLevel,
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            backend: BackendType::default(),
            threads: num_cpus::get().min(4), // Cap at 4 threads for efficiency
            gpu_enabled: true,               // Default to GPU for better performance
            quantization_level: QuantizationLevel::Medium,
        }
    }
}

/// Tail padding appended to a manual-mode chunk before inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TailPadMode {
    /// Do not append synthetic tail audio (models that pad internally or do not need it).
    None,
    /// Append quiet noise matching the chunk's ambient RMS floor (prevents log-mel CMVN cliffs).
    AmbientFloor { seconds: f32 },
    /// Append exact zero silence to flush streaming/transducer trailing context.
    Zeros { seconds: f32 },
}

/// Per-backend audio slicing and padding policy for manual-mode sessions.
///
/// Different model families respond very differently to silence and VAD cropping:
/// Whisper hallucinates on long dead air, Parakeet needs an ambient-floor tail pad
/// for per-utterance CMVN, and TinyASR runs its own internal Silero VAD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManualAudioPolicy {
    /// Crop leading and trailing non-speech audio using live VAD ranges before inference.
    pub trim_silence: bool,
    /// Seconds of audio kept before the first VAD hit when `trim_silence` is enabled.
    pub lead_keep_secs: f32,
    /// Seconds of audio kept after the last VAD hit when `trim_silence` is enabled.
    pub tail_keep_secs: f32,
    /// Skip chunks where live VAD detected zero speech.
    pub skip_silent_chunks: bool,
    /// Tail padding appended to each chunk before inference.
    pub tail_pad: TailPadMode,
    /// Only reuse a live preview pass on Stop when zero new audio arrived after it.
    pub strict_preview_reuse: bool,
}

impl ManualAudioPolicy {
    /// Previous global pipeline behavior (kept for A/B regression testing).
    pub const fn legacy_global() -> Self {
        Self {
            trim_silence: true,
            lead_keep_secs: 0.5,
            tail_keep_secs: 1.0,
            skip_silent_chunks: true,
            tail_pad: TailPadMode::AmbientFloor { seconds: 0.5 },
            strict_preview_reuse: false,
        }
    }

    /// Whisper-family policy: generously trim long dead air that causes hallucinations,
    /// but keep wide lead/tail margins so soft opening and closing words survive.
    pub const fn whisper() -> Self {
        Self {
            trim_silence: true,
            lead_keep_secs: 1.0,
            tail_keep_secs: 1.5,
            skip_silent_chunks: true,
            tail_pad: TailPadMode::None,
            strict_preview_reuse: true,
        }
    }

    /// Parakeet / Granite policy: never VAD-crop user audio; append ambient-floor tail
    /// padding so per-utterance CMVN does not hit a zero-silence log-mel cliff.
    pub const fn cmvn_ctc() -> Self {
        Self {
            trim_silence: false,
            lead_keep_secs: 0.0,
            tail_keep_secs: 0.0,
            skip_silent_chunks: false,
            tail_pad: TailPadMode::AmbientFloor { seconds: 0.5 },
            strict_preview_reuse: true,
        }
    }

    /// Moonshine / Nemotron policy: never VAD-crop user audio; flush trailing frames
    /// with brief silence.
    pub const fn streaming_rnnt() -> Self {
        Self {
            trim_silence: false,
            lead_keep_secs: 0.0,
            tail_keep_secs: 0.0,
            skip_silent_chunks: false,
            tail_pad: TailPadMode::Zeros { seconds: 0.3 },
            strict_preview_reuse: true,
        }
    }

    /// Self-VAD backend policy (TinyASR): pass full user audio untouched so the model's
    /// internal Silero VAD is not double-gated, and append clean zero silence so its
    /// end-of-turn head sees a proper pause instead of cutting off mid-sentence with "...".
    pub const fn self_vad() -> Self {
        Self {
            trim_silence: false,
            lead_keep_secs: 0.0,
            tail_keep_secs: 0.0,
            skip_silent_chunks: false,
            tail_pad: TailPadMode::Zeros { seconds: 0.6 },
            strict_preview_reuse: true,
        }
    }
}

/// Backend capabilities reported by each implementation
/// Allows UI and config validation to adapt to backend features
#[derive(Debug, Clone)]
pub struct BackendCapabilities {
    /// Backend name for display
    pub name: &'static str,

    /// Maximum audio duration this backend can handle in seconds
    pub max_audio_duration: Option<f32>,

    /// Seconds of audio that a manual-mode chunk aims for with this model
    pub chunk_duration: f32,

    /// Supported languages (None = all languages)
    pub supported_languages: Option<Vec<String>>,

    /// Whether this backend supports streaming transcription
    pub supports_streaming: bool,

    /// Whether GPU acceleration is available on this system
    pub gpu_available: bool,

    /// How manual-mode audio should be trimmed, skipped, and padded for this backend
    pub manual_audio_policy: ManualAudioPolicy,
}

/// The unified transcription backend enum
/// Uses enum dispatch for zero-cost abstraction
pub enum TranscriptionBackend {
    /// CTranslate2 backend
    #[cfg(feature = "backend-ctranslate2")]
    CTranslate2(Box<ctranslate2::CT2Backend>),

    /// whisper.cpp backend
    #[cfg(feature = "backend-whisper-cpp")]
    WhisperCpp(Box<whisper_cpp::WhisperCppBackend>),

    /// Moonshine backend
    #[cfg(feature = "backend-moonshine")]
    Moonshine(Box<moonshine::MoonshineBackend>),

    /// Parakeet TDT backend
    #[cfg(feature = "backend-parakeet")]
    Parakeet(Box<parakeet::ParakeetBackend>),

    /// Nemotron 3.5 ASR streaming backend
    #[cfg(feature = "backend-nemotron")]
    Nemotron(Box<nemotron::NemotronBackend>),

    /// IBM Granite Speech 5.0 TurboCTC backend
    #[cfg(feature = "backend-granite")]
    Granite(Box<granite::GraniteBackend>),

    /// Telegram TinyASR INT4 Zipformer/Zapformer backend
    #[cfg(feature = "backend-tinyasr")]
    TinyAsr(Box<tinyasr::TinyAsrBackend>),
}

impl TranscriptionBackend {
    /// Get the backend type
    pub fn backend_type(&self) -> BackendType {
        match self {
            #[cfg(feature = "backend-ctranslate2")]
            TranscriptionBackend::CTranslate2(_) => BackendType::CTranslate2,
            #[cfg(feature = "backend-whisper-cpp")]
            TranscriptionBackend::WhisperCpp(_) => BackendType::WhisperCpp,
            #[cfg(feature = "backend-moonshine")]
            TranscriptionBackend::Moonshine(_) => BackendType::Moonshine,
            #[cfg(feature = "backend-parakeet")]
            TranscriptionBackend::Parakeet(_) => BackendType::Parakeet,
            #[cfg(feature = "backend-nemotron")]
            TranscriptionBackend::Nemotron(_) => BackendType::Nemotron,
            #[cfg(feature = "backend-granite")]
            TranscriptionBackend::Granite(_) => BackendType::Granite,
            #[cfg(feature = "backend-tinyasr")]
            TranscriptionBackend::TinyAsr(_) => BackendType::TinyAsr,
            #[cfg(all(
                not(feature = "backend-ctranslate2"),
                not(feature = "backend-whisper-cpp"),
                not(feature = "backend-moonshine"),
                not(feature = "backend-parakeet"),
                not(feature = "backend-nemotron"),
                not(feature = "backend-granite"),
                not(feature = "backend-tinyasr")
            ))]
            _ => unreachable!("no transcription backend variants are enabled"),
        }
    }

    /// Get backend capabilities
    pub fn capabilities(&self) -> BackendCapabilities {
        match self {
            #[cfg(feature = "backend-ctranslate2")]
            TranscriptionBackend::CTranslate2(backend) => backend.capabilities(),
            #[cfg(feature = "backend-whisper-cpp")]
            TranscriptionBackend::WhisperCpp(backend) => backend.capabilities(),
            #[cfg(feature = "backend-moonshine")]
            TranscriptionBackend::Moonshine(backend) => backend.capabilities(),
            #[cfg(feature = "backend-parakeet")]
            TranscriptionBackend::Parakeet(backend) => backend.capabilities(),
            #[cfg(feature = "backend-nemotron")]
            TranscriptionBackend::Nemotron(backend) => backend.capabilities(),
            #[cfg(feature = "backend-granite")]
            TranscriptionBackend::Granite(backend) => backend.capabilities(),
            #[cfg(feature = "backend-tinyasr")]
            TranscriptionBackend::TinyAsr(backend) => backend.capabilities(),
            #[cfg(all(
                not(feature = "backend-ctranslate2"),
                not(feature = "backend-whisper-cpp"),
                not(feature = "backend-moonshine"),
                not(feature = "backend-parakeet"),
                not(feature = "backend-nemotron"),
                not(feature = "backend-granite"),
                not(feature = "backend-tinyasr")
            ))]
            _ => unreachable!("no transcription backend variants are enabled"),
        }
    }

    /// Whether this backend supports incremental streaming transcription.
    pub fn supports_streaming(&self) -> bool {
        self.capabilities().supports_streaming
    }

    /// Begin a streaming utterance (no-op for non-streaming backends).
    #[allow(irrefutable_let_patterns)]
    pub fn stream_reset(
        &self,
        language: &str,
        config: &crate::config::SpeechConfig,
    ) -> Result<(), TranscriptionError> {
        #[cfg(feature = "backend-nemotron")]
        if let TranscriptionBackend::Nemotron(b) = self {
            return b.stream_reset(language, &config.nemotron_options);
        }
        #[cfg(feature = "backend-moonshine")]
        if let TranscriptionBackend::Moonshine(b) = self {
            return b.stream_reset_with_options(
                config.moonshine_options.decode_interval_ms,
                &config.common_transcription_options.vocabulary,
            );
        }
        let _ = (language, config);
        Ok(())
    }

    /// Feed a streaming audio chunk; returns the cumulative partial transcript.
    #[allow(irrefutable_let_patterns)]
    pub fn stream_push(&self, samples: &[f32]) -> Result<String, TranscriptionError> {
        #[cfg(feature = "backend-nemotron")]
        if let TranscriptionBackend::Nemotron(b) = self {
            return b.stream_push(samples);
        }
        #[cfg(feature = "backend-moonshine")]
        if let TranscriptionBackend::Moonshine(b) = self {
            return b.stream_push(samples);
        }
        let _ = samples;
        Ok(String::new())
    }

    /// Finish the streaming utterance, flushing the trailing partial.
    #[allow(irrefutable_let_patterns)]
    pub fn stream_finish(&self) -> Result<String, TranscriptionError> {
        #[cfg(feature = "backend-nemotron")]
        if let TranscriptionBackend::Nemotron(b) = self {
            return b.stream_finish();
        }
        #[cfg(feature = "backend-moonshine")]
        if let TranscriptionBackend::Moonshine(b) = self {
            return b.stream_finish();
        }
        Ok(String::new())
    }
}

// Re-export commonly used types
pub use factory::create_backend;
pub use traits::TranscriptionError;

#[cfg(test)]
mod tests {
    #[cfg(feature = "backend-ctranslate2")]
    use super::{BackendConfig, BackendType};

    #[test]
    #[cfg(feature = "backend-ctranslate2")]
    fn default_backend_prefers_ctranslate2_when_available() {
        assert_eq!(BackendType::default(), BackendType::CTranslate2);
        assert_eq!(BackendConfig::default().backend, BackendType::CTranslate2);
    }
}
