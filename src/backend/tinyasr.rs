//! Telegram TinyASR backend (quantized INT4 Zipformer / Zapformer).
//!
//! Runs pure-Rust SIMD CPU inference via the `tinyasr` crate, using built-in
//! Silero VAD for pause-aware segmentation, optional `tinylid` for spoken
//! language identification (`language = "auto"`), and context biasing for
//! custom vocabulary phrases.

use crate::backend::traits::TranscriptionError;
use crate::backend::{BackendCapabilities, BackendConfig, ManualAudioPolicy};
use crate::config::CommonTranscriptionOptions;
use std::path::{Path, PathBuf};

const SILERO_VAD_FILENAME: &str = "silero_vad.onnx";
const TINYLID_FILENAME: &str = "tinylid.bin";

pub struct TinyAsrBackend {
    models: tinyasr::Models,
    lid: Option<tinyasr::lid::Model>,
    model_name: String,
    langs: Vec<String>,
}

fn resolve_tzf_file(model_path: &Path) -> Result<PathBuf, TranscriptionError> {
    if model_path.is_file() {
        if model_path.extension().and_then(|e| e.to_str()) == Some("tzf") {
            return Ok(model_path.to_path_buf());
        }
        return Err(TranscriptionError::ConfigurationError(format!(
            "TinyASR model must be a .tzf file, got: {}",
            model_path.display()
        )));
    }
    if model_path.is_dir() {
        let mut tzf_files: Vec<PathBuf> = std::fs::read_dir(model_path)
            .map_err(|e| TranscriptionError::IoError(e.to_string()))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("tzf"))
            .collect();
        tzf_files.sort();
        if tzf_files.len() == 1 {
            return Ok(tzf_files.remove(0));
        }
        return Err(TranscriptionError::ConfigurationError(format!(
            "TinyASR directory {} must contain exactly one .tzf file (found {})",
            model_path.display(),
            tzf_files.len()
        )));
    }
    Err(TranscriptionError::ModelNotAvailable(format!(
        "TinyASR model path does not exist: {}",
        model_path.display()
    )))
}

fn resolve_vad_file(tzf_path: &Path) -> Result<PathBuf, TranscriptionError> {
    if let Some(dir) = tzf_path.parent() {
        let beside = dir.join(SILERO_VAD_FILENAME);
        if beside.is_file() {
            return Ok(beside);
        }
        if let Some(parent) = dir.parent() {
            let shared = parent.join(SILERO_VAD_FILENAME);
            if shared.is_file() {
                return Ok(shared);
            }
        }
    }
    Err(TranscriptionError::ModelNotAvailable(format!(
        "Missing {SILERO_VAD_FILENAME} next to TinyASR model {}",
        tzf_path.display()
    )))
}

fn resolve_lid_file(tzf_path: &Path) -> Option<PathBuf> {
    let dir = tzf_path.parent()?;
    let beside = dir.join(TINYLID_FILENAME);
    if beside.is_file() {
        return Some(beside);
    }
    let shared = dir.parent()?.join(TINYLID_FILENAME);
    shared.is_file().then_some(shared)
}

fn same_lang_code(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes().zip(b.bytes()).all(|(x, y)| {
            x.eq_ignore_ascii_case(&y) || (matches!(x, b'-' | b'_') && matches!(y, b'-' | b'_'))
        })
}

fn base_lang(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

/// Joins `tinyasr::Word` items respecting each word's `join` flag (e.g. CJK
/// characters and Khmer syllables are emitted with `join = true`).
fn join_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for word in words {
        if word.text.is_empty() {
            continue;
        }
        if !out.is_empty()
            && !word.join
            && !out.ends_with(char::is_whitespace)
            && !word.text.starts_with(char::is_whitespace)
        {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out.trim().to_string()
}

impl TinyAsrBackend {
    pub fn validate_model_path(model_path: impl AsRef<Path>) -> Result<(), TranscriptionError> {
        let tzf = resolve_tzf_file(model_path.as_ref())?;
        resolve_vad_file(&tzf)?;
        Ok(())
    }

    pub fn new(
        model_path: impl AsRef<Path>,
        backend_config: &BackendConfig,
    ) -> Result<Self, TranscriptionError> {
        let tzf_path = resolve_tzf_file(model_path.as_ref())?;
        let vad_path = resolve_vad_file(&tzf_path)?;
        let threads = backend_config.threads.max(1);

        let mut models = tinyasr::Models::load_file(&tzf_path, &vad_path).map_err(|e| {
            TranscriptionError::ModelNotAvailable(format!(
                "Failed to load TinyASR model {}: {e}",
                tzf_path.display()
            ))
        })?;
        models.set_threads(threads);

        let lid = match resolve_lid_file(&tzf_path) {
            Some(lid_path) => match tinyasr::lid::Model::from_file(&lid_path) {
                Ok(mut lid_model) => {
                    if let Ok(vad_bytes) = std::fs::read(&vad_path) {
                        if let Err(e) = lid_model.set_vad(&vad_bytes) {
                            tracing::warn!("TinyASR tinylid VAD setup failed: {e}");
                        }
                    }
                    lid_model.set_threads(threads);
                    Some(lid_model)
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to load TinyASR tinylid from {}: {e}",
                        lid_path.display()
                    );
                    None
                }
            },
            None => None,
        };

        let model_name = tzf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tinyasr")
            .to_string();
        let langs: Vec<String> = models.langs().into_iter().map(str::to_string).collect();
        if langs.is_empty() {
            return Err(TranscriptionError::ModelNotAvailable(format!(
                "TinyASR model {} declares no languages",
                tzf_path.display()
            )));
        }

        Ok(Self {
            models,
            lid,
            model_name,
            langs,
        })
    }

    pub fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "tinyasr",
            max_audio_duration: None,
            chunk_duration: 60.0,
            supported_languages: Some(self.langs.clone()),
            supports_streaming: false,
            gpu_available: false,
            manual_audio_policy: ManualAudioPolicy::self_vad(),
        }
    }

    fn resolve_language(
        &self,
        requested: &str,
        samples: &[f32],
    ) -> Result<String, TranscriptionError> {
        let req = requested.trim();
        let candidates: Vec<&str> = self.langs.iter().map(String::as_str).collect();

        if req.is_empty() || req.eq_ignore_ascii_case("auto") {
            if candidates.len() == 1 {
                return Ok(candidates[0].to_string());
            }
            // If all codes share one base language (e.g. zh-Hans / zh-Hant,
            // ja / ja-Hira / ja-Kana, ar / ar-EG), pick the primary entry.
            let first_base = base_lang(candidates[0]);
            if candidates
                .iter()
                .all(|c| base_lang(c).eq_ignore_ascii_case(first_base))
            {
                return Ok(candidates[0].to_string());
            }
            if let Some(lid) = &self.lid {
                if let Some((detected, _prob)) = lid.detect(samples, &candidates) {
                    if let Some(matched) = self.match_model_lang(&detected) {
                        return Ok(matched);
                    }
                }
            }
            return Ok(candidates[0].to_string());
        }

        if let Some(matched) = self.match_model_lang(req) {
            return Ok(matched);
        }

        Err(TranscriptionError::UnsupportedLanguage(format!(
            "TinyASR pack '{}' supports [{}], not '{}'",
            self.model_name,
            candidates.join(", "),
            req
        )))
    }

    fn match_model_lang(&self, code: &str) -> Option<String> {
        // Exact match (case-insensitive, '-' and '_' equivalent).
        if let Some(exact) = self.langs.iter().find(|c| same_lang_code(c, code)) {
            return Some(exact.clone());
        }
        // Match requested base (e.g. "en-US" -> "en") or model base ("uz" -> "uz-Latn").
        let req_base = base_lang(code);
        self.langs
            .iter()
            .find(|c| same_lang_code(c, req_base) || same_lang_code(base_lang(c), req_base))
            .cloned()
    }

    pub fn transcribe(
        &self,
        samples: &[f32],
        language: &str,
        common_options: &CommonTranscriptionOptions,
        sample_rate: usize,
    ) -> Result<String, TranscriptionError> {
        if sample_rate != tinyasr::SAMPLE_RATE as usize {
            return Err(TranscriptionError::InvalidAudio(format!(
                "TinyASR expects {}Hz audio, got {}Hz",
                tinyasr::SAMPLE_RATE,
                sample_rate
            )));
        }
        if samples.is_empty() {
            return Ok(String::new());
        }

        let lang = self.resolve_language(language, samples)?;
        let beam = common_options.beam_size.clamp(1, 8);

        let mut tx = tinyasr::Transcription::new(&self.models, &lang, beam)
            .map_err(|e| TranscriptionError::InferenceError(format!("TinyASR init failed: {e}")))?;

        if !common_options.vocabulary.is_empty() {
            let phrases: Vec<&str> = common_options
                .vocabulary
                .iter()
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !phrases.is_empty() {
                tx.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
            }
        }

        tx.push(samples);
        tx.finish();

        let mut words = Vec::new();
        for piece in tx {
            words.extend(piece);
        }
        Ok(join_words(&words))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_words_respects_join_flag() {
        let words = vec![
            tinyasr::Word {
                text: "Hello".into(),
                start: 0.0,
                end: 0.2,
                join: false,
            },
            tinyasr::Word {
                text: "world.".into(),
                start: 0.2,
                end: 0.5,
                join: false,
            },
        ];
        assert_eq!(join_words(&words), "Hello world.");

        let cjk = vec![
            tinyasr::Word {
                text: "你".into(),
                start: 0.0,
                end: 0.1,
                join: false,
            },
            tinyasr::Word {
                text: "好".into(),
                start: 0.1,
                end: 0.2,
                join: true,
            },
        ];
        assert_eq!(join_words(&cjk), "你好");
    }
}
