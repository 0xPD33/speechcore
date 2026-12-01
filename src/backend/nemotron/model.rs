//! Session loading + the cache-aware streaming encoder for Nemotron 3.5 ASR.
//!
//! The encoder is strictly chunked: each call consumes 9 carried + 56 new mel
//! frames (`audio_signal[1,65,128]`) and emits 7 output frames, threading five
//! cache tensors forward. `EncoderCache` holds that thread so the same routine
//! serves both the offline whole-segment path and incremental streaming.

use crate::backend::onnx_utils::{load_session, OnnxSessionOptions};
use crate::backend::traits::TranscriptionError;
use anyhow::Result;
use ndarray::{s, Array2};
use ort::session::Session;
use ort::value::{DynValue, Tensor, TensorRef};
use parking_lot::Mutex;
use std::path::Path;

use super::mel::{MelSpectrogram, MEL_BINS};

use super::PRE_ENCODE_CACHE;
const CHUNK_NEW: usize = 56;
const CHUNK_IN: usize = PRE_ENCODE_CACHE + CHUNK_NEW; // 65
const ENC_LAYERS: usize = 24;
const D_MODEL: usize = 1024;
const LAST_CHANNEL_CACHE: usize = 56;
const LAST_TIME_CACHE: usize = 8;

pub struct NemotronModel {
    pub encoder: Mutex<Session>,
    pub decoder: Mutex<Session>,
    pub joiner: Mutex<Session>,
    pub mel: MelSpectrogram,
    pub vocab: Vec<String>,
}

impl NemotronModel {
    pub fn load(model_dir: impl AsRef<Path>, options: &OnnxSessionOptions) -> Result<Self> {
        let dir = model_dir.as_ref();
        tracing::info!("Loading Nemotron sessions from: {}", dir.display());
        let step_options = OnnxSessionOptions {
            intra_threads: 1,
            ..options.clone()
        };
        let encoder = load_session(dir.join("encoder.onnx"), options)?;
        let decoder = load_session(dir.join("decoder.onnx"), &step_options)?;
        let joiner = load_session(dir.join("joint.onnx"), &step_options)?;
        let vocab = load_vocab(&dir.join("vocab.txt"))?;
        Ok(Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            joiner: Mutex::new(joiner),
            mel: MelSpectrogram::new(),
            vocab,
        })
    }

    pub fn validate_model_dir(model_dir: impl AsRef<Path>) -> Result<()> {
        let dir = model_dir.as_ref();
        for f in ["encoder.onnx", "decoder.onnx", "joint.onnx", "vocab.txt"] {
            if !dir.join(f).exists() {
                return Err(anyhow::anyhow!("Missing Nemotron model file: {f}"));
            }
        }
        Ok(())
    }

    /// Run the encoder over a full mel segment with a fresh cache (offline path).
    /// `mel` is `[time, 128]`; returns encoder frames as row-major `[T_enc][1024]`.
    pub fn encode_full(
        &self,
        mel: &Array2<f32>,
        lang_id: i64,
    ) -> Result<Vec<Vec<f32>>, TranscriptionError> {
        let mut cache = EncoderCache::new();
        // extended = [9 zero frames] ++ mel, so chunk c = extended[c*56 .. c*56+65]
        let total = mel.shape()[0];
        let mut ext = Array2::<f32>::zeros((PRE_ENCODE_CACHE + total, MEL_BINS));
        ext.slice_mut(s![PRE_ENCODE_CACHE.., ..]).assign(mel);

        let num_chunks = total.div_ceil(CHUNK_NEW);
        let mut frames = Vec::new();
        for c in 0..num_chunks {
            let start = c * CHUNK_NEW;
            let new_here = CHUNK_NEW.min(total - start);
            self.encode_chunk(&ext, start, new_here, lang_id, &mut cache, &mut frames)?;
        }
        Ok(frames)
    }

    /// Run a single encoder chunk. `ext` holds `[9 left-context + new]` mel rows;
    /// the chunk reads `ext[start .. start+65]`, with `new_here` valid new frames.
    pub fn encode_chunk(
        &self,
        ext: &Array2<f32>,
        start: usize,
        new_here: usize,
        lang_id: i64,
        cache: &mut EncoderCache,
        out_frames: &mut Vec<Vec<f32>>,
    ) -> Result<(), TranscriptionError> {
        let valid_in = PRE_ENCODE_CACHE + new_here;
        let mut chunk = vec![0.0f32; CHUNK_IN * MEL_BINS];
        let rows = valid_in.min(ext.shape()[0].saturating_sub(start));
        if let Some(ext_slice) = ext.as_slice() {
            let src_start = start * MEL_BINS;
            let count = rows * MEL_BINS;
            chunk[..count].copy_from_slice(&ext_slice[src_start..src_start + count]);
        } else {
            for r in 0..rows {
                let row_off = r * MEL_BINS;
                for (dst, &src) in chunk[row_off..row_off + MEL_BINS]
                    .iter_mut()
                    .zip(ext.slice(s![start + r, ..]).iter())
                {
                    *dst = src;
                }
            }
        }

        let tensors = cache.ensure_tensors()?;
        let length_val = [valid_in as i64];
        let lang_val = [lang_id];

        let mut session = self.encoder.lock();
        let mut outputs = session
            .run(ort::inputs! {
                "audio_signal" => TensorRef::from_array_view(([1usize, CHUNK_IN, MEL_BINS], chunk.as_slice()))
                    .map_err(|e| TranscriptionError::InferenceError(format!("tensor: {e}")))?,
                "length" => TensorRef::from_array_view(([1usize], length_val.as_slice()))
                    .map_err(|e| TranscriptionError::InferenceError(format!("tensor: {e}")))?,
                "cache_last_channel" => &tensors.last_channel,
                "cache_last_time" => &tensors.last_time,
                "cache_last_channel_len" => &tensors.last_channel_len,
                "lang_id" => TensorRef::from_array_view(([1usize], lang_val.as_slice()))
                    .map_err(|e| TranscriptionError::InferenceError(format!("tensor: {e}")))?,
            })
            .map_err(|e| TranscriptionError::InferenceError(format!("encoder run: {e}")))?;

        let valid_out = {
            let (_, enc_len) = outputs
                .get("encoded_lengths")
                .ok_or_else(|| {
                    TranscriptionError::InferenceError("missing encoded_lengths".into())
                })?
                .try_extract_tensor::<i64>()
                .map_err(|e| TranscriptionError::InferenceError(format!("enc_len: {e}")))?;
            enc_len.first().copied().unwrap_or(0) as usize
        };

        {
            let (shape, data) = outputs
                .get("outputs")
                .ok_or_else(|| TranscriptionError::InferenceError("missing outputs".into()))?
                .try_extract_tensor::<f32>()
                .map_err(|e| TranscriptionError::InferenceError(format!("outputs extract: {e}")))?;
            let out_t = shape.get(1).copied().unwrap_or(0).max(0) as usize;
            let out_d = shape.get(2).copied().unwrap_or(0).max(0) as usize;
            for t in 0..valid_out.min(out_t) {
                let base = t * out_d;
                out_frames.push(data[base..base + out_d].to_vec());
            }
        }

        tensors.last_channel = outputs.remove("cache_last_channel_next").ok_or_else(|| {
            TranscriptionError::InferenceError("missing cache_last_channel_next".into())
        })?;
        tensors.last_time = outputs.remove("cache_last_time_next").ok_or_else(|| {
            TranscriptionError::InferenceError("missing cache_last_time_next".into())
        })?;
        tensors.last_channel_len =
            outputs
                .remove("cache_last_channel_len_next")
                .ok_or_else(|| {
                    TranscriptionError::InferenceError("missing cache_last_channel_len_next".into())
                })?;
        Ok(())
    }
}

struct CacheTensors {
    last_channel: DynValue,
    last_time: DynValue,
    last_channel_len: DynValue,
}

/// The encoder cache threaded across chunks as ONNX values without host copies.
pub struct EncoderCache {
    tensors: Option<CacheTensors>,
}

impl EncoderCache {
    pub fn new() -> Self {
        Self { tensors: None }
    }

    fn ensure_tensors(&mut self) -> Result<&mut CacheTensors, TranscriptionError> {
        if self.tensors.is_none() {
            let last_channel = Tensor::from_array((
                [1usize, ENC_LAYERS, LAST_CHANNEL_CACHE, D_MODEL],
                vec![0.0f32; ENC_LAYERS * LAST_CHANNEL_CACHE * D_MODEL],
            ))
            .map_err(|e| {
                TranscriptionError::InferenceError(format!("init cache_last_channel: {e}"))
            })?
            .into_dyn();
            let last_time = Tensor::from_array((
                [1usize, ENC_LAYERS, D_MODEL, LAST_TIME_CACHE],
                vec![0.0f32; ENC_LAYERS * D_MODEL * LAST_TIME_CACHE],
            ))
            .map_err(|e| TranscriptionError::InferenceError(format!("init cache_last_time: {e}")))?
            .into_dyn();
            let last_channel_len = Tensor::from_array(([1usize], vec![0i64]))
                .map_err(|e| {
                    TranscriptionError::InferenceError(format!("init cache_last_channel_len: {e}"))
                })?
                .into_dyn();
            self.tensors = Some(CacheTensors {
                last_channel,
                last_time,
                last_channel_len,
            });
        }
        Ok(self.tensors.as_mut().expect("cache tensors initialized"))
    }
}

impl Default for EncoderCache {
    fn default() -> Self {
        Self::new()
    }
}

fn load_vocab(path: &Path) -> Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?
        .lines()
        .map(|l| l.to_string())
        .collect())
}
