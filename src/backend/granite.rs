//! IBM Granite Speech 5.0 470M TurboCTC ONNX backend.
//!
//! Uses a single end-to-end ONNX graph (`model.int8.onnx`) that takes raw 16 kHz
//! mono PCM waveforms and outputs greedy CTC token IDs per 80 ms frame.

use crate::backend::onnx_utils::{load_session, ExecutionProviderPreference, OnnxSessionOptions};
use crate::backend::traits::TranscriptionError;
use crate::backend::{
    backend_has_gpu_support, BackendCapabilities, BackendConfig, BackendType, ManualAudioPolicy,
};
use crate::config::CommonTranscriptionOptions;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::TensorRef;
use parking_lot::Mutex;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

const MODEL_INT8_ONNX: &str = "model.int8.onnx";
const MODEL_FP32_ONNX: &str = "model.onnx";
const TOKENIZER_FILENAME: &str = "tokenizer.json";
const CTC_BLANK_ID: i64 = 0;

const SUPPORTED_LANGUAGES: [&str; 7] = ["en", "fr", "de", "es", "pt", "it", "ja"];

pub struct GraniteBackend {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    config: BackendConfig,
}

fn resolve_model_file(model_dir: &Path) -> Result<PathBuf> {
    let int8 = model_dir.join(MODEL_INT8_ONNX);
    if int8.exists() {
        return Ok(int8);
    }
    let fp32 = model_dir.join(MODEL_FP32_ONNX);
    if fp32.exists() {
        return Ok(fp32);
    }
    Err(anyhow::anyhow!(
        "Missing Granite model file: {} or {}",
        int8.display(),
        fp32.display()
    ))
}

impl GraniteBackend {
    pub fn validate_model_dir(model_dir: impl AsRef<Path>) -> Result<()> {
        let dir = model_dir.as_ref();
        resolve_model_file(dir)?;
        let tokenizer_path = dir.join(TOKENIZER_FILENAME);
        if !tokenizer_path.exists() {
            return Err(anyhow::anyhow!(
                "Missing Granite tokenizer: {}",
                tokenizer_path.display()
            ));
        }
        Ok(())
    }

    pub fn new(
        model_path: impl AsRef<Path>,
        backend_config: &BackendConfig,
    ) -> Result<Self, TranscriptionError> {
        let dir = model_path.as_ref();
        Self::validate_model_dir(dir)
            .map_err(|e| TranscriptionError::ModelNotAvailable(e.to_string()))?;

        let model_file = resolve_model_file(dir)
            .map_err(|e| TranscriptionError::ModelNotAvailable(e.to_string()))?;
        let options = OnnxSessionOptions {
            intra_threads: backend_config.threads.max(1),
            inter_threads: 1,
            execution_provider: if backend_config.gpu_enabled {
                ExecutionProviderPreference::PreferGpu
            } else {
                ExecutionProviderPreference::CpuOnly
            },
        };

        let session = load_session(&model_file, &options)
            .with_context(|| format!("Failed to load Granite model: {}", model_file.display()))
            .map_err(|e| TranscriptionError::ModelNotAvailable(e.to_string()))?;

        let tokenizer_path = dir.join(TOKENIZER_FILENAME);
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            TranscriptionError::ModelNotAvailable(format!(
                "Failed to load Granite tokenizer {}: {}",
                tokenizer_path.display(),
                e
            ))
        })?;

        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
            config: backend_config.clone(),
        })
    }

    pub fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "granite-speech-5.0-470m-turboctc",
            max_audio_duration: None,
            chunk_duration: 60.0,
            supported_languages: Some(SUPPORTED_LANGUAGES.iter().map(|s| s.to_string()).collect()),
            supports_streaming: false,
            gpu_available: backend_has_gpu_support(BackendType::Granite) && self.config.gpu_enabled,
            manual_audio_policy: ManualAudioPolicy::cmvn_ctc(),
        }
    }

    pub fn transcribe(
        &self,
        samples: &[f32],
        _language: &str,
        _common_options: &CommonTranscriptionOptions,
        sample_rate: usize,
    ) -> Result<String, TranscriptionError> {
        if sample_rate != 16_000 {
            return Err(TranscriptionError::InvalidAudio(format!(
                "Granite Speech expects 16000Hz audio, got {}Hz",
                sample_rate
            )));
        }
        if samples.is_empty() {
            return Ok(String::new());
        }

        // The upstream feature extractor pads when the sample count is an odd multiple
        // of 160 so the last pair of 2x-stacked mel frames is complete.
        let audio: Cow<'_, [f32]> =
            if samples.len().is_multiple_of(160) && (samples.len() / 160) % 2 == 1 {
                let mut padded = Vec::with_capacity(samples.len() + 1);
                padded.extend_from_slice(samples);
                padded.push(0.0);
                Cow::Owned(padded)
            } else {
                Cow::Borrowed(samples)
            };

        let input_tensor = TensorRef::from_array_view(([1usize, audio.len()], audio.as_ref()))
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

        let mut session = self.session.lock();
        let outputs = session
            .run(ort::inputs! { "waveforms" => input_tensor })
            .map_err(|e| {
                TranscriptionError::InferenceError(format!("Granite inference failed: {e}"))
            })?;

        let token_ids = outputs
            .get("token_ids")
            .ok_or_else(|| {
                TranscriptionError::InferenceError("Missing Granite token_ids output".into())
            })?
            .try_extract_array::<i64>()
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

        let mut kept: Vec<u32> = Vec::new();
        let mut prev: Option<i64> = None;
        for &id in token_ids.iter() {
            if Some(id) != prev {
                if id != CTC_BLANK_ID && id >= 0 {
                    kept.push(id as u32);
                }
                prev = Some(id);
            }
        }

        let text = self
            .tokenizer
            .decode(&kept, true)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        Ok(text.trim().to_string())
    }
}
