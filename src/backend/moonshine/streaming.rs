//! Moonshine v2 ("Ergodic Streaming Encoder") five-graph ONNX runtime.
//!
//! Drives `frontend.onnx`, `encoder[_int8].onnx`, `adapter[_int8].onnx`,
//! `cross_kv[_int8].onnx`, and `decoder_kv[_int8].onnx` incrementally.

use crate::backend::onnx_utils::{load_session, OnnxSessionOptions};
use crate::backend::traits::TranscriptionError;
use anyhow::{Context, Result};
use ndarray::{Array1, Array2, Array3, ArrayView2, ArrayView3};
use ort::session::Session;
use ort::value::{DynValue, Tensor, TensorRef};
use parking_lot::Mutex;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

pub const STREAMING_CONFIG_FILENAME: &str = "streaming_config.json";
const FRONTEND_ONNX: &str = "frontend.onnx";
const TOKENIZER_FILENAME: &str = "tokenizer.json";
const SAMPLE_BUFFER_LEN: usize = 79;
/// `frontend.onnx` requires chunk lengths that are multiples of 640 samples (40 ms at 16 kHz).
pub const FRONTEND_CHUNK_MULTIPLE: usize = 640;

#[derive(Debug, Clone, Deserialize)]
pub struct MoonshineStreamingConfig {
    pub encoder_dim: usize,
    pub decoder_dim: usize,
    pub depth: usize,
    pub nheads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub bos_id: i64,
    pub eos_id: i64,
    pub frame_len: usize,
    pub total_lookahead: usize,
    pub d_model_frontend: usize,
    pub c1: usize,
    #[serde(default = "default_total_left_context")]
    pub total_left_context: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
}

fn default_total_left_context() -> usize {
    0
}

fn default_max_seq_len() -> usize {
    448
}

impl MoonshineStreamingConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let contents = std::fs::read_to_string(path).with_context(|| {
            format!(
                "Failed to read Moonshine streaming config: {}",
                path.display()
            )
        })?;
        let mut cfg: Self = serde_json::from_str(&contents).with_context(|| {
            format!(
                "Failed to parse Moonshine streaming config: {}",
                path.display()
            )
        })?;
        if cfg.total_left_context == 0 {
            cfg.total_left_context = 16 * cfg.depth;
        }
        Ok(cfg)
    }
}

pub struct MoonshineStreamingModel {
    pub config: MoonshineStreamingConfig,
    frontend: Mutex<Session>,
    encoder: Mutex<Session>,
    adapter: Mutex<Session>,
    cross_kv: Mutex<Session>,
    decoder_kv: Mutex<Session>,
}

pub struct MoonshineStreamingState {
    // Frontend carried state
    sample_buffer: Vec<f32>,
    sample_len: i64,
    conv1_buffer: Vec<f32>,
    conv2_buffer: Vec<f32>,
    frame_count: i64,
    pending_samples: Vec<f32>,

    // Accumulated frontend features: [accumulated_feature_count, encoder_dim]
    accumulated_features: Vec<f32>,
    accumulated_feature_count: usize,
    encoder_frames_emitted: usize,
    adapter_pos_offset: i64,

    // Adapter memory: [memory_len, decoder_dim]
    memory: Vec<f32>,
    memory_len: usize,

    // Precomputed cross-attention KV cache: [depth, 1, nheads, cross_len, head_dim]
    // Held directly as ORT DynValues so KV tensors stay zero-copy across decode steps.
    k_cross: Option<DynValue>,
    v_cross: Option<DynValue>,
    cross_kv_valid: bool,

    // Decoder self-attention KV cache: [depth, 1, nheads, cache_seq_len, head_dim]
    k_self: Option<DynValue>,
    v_self: Option<DynValue>,

    // Last decoded token sequence (excluding BOS/EOS) for speculative verification
    pub last_tokens: Vec<u32>,
}

impl MoonshineStreamingState {
    pub fn new(cfg: &MoonshineStreamingConfig) -> Self {
        Self {
            sample_buffer: vec![0.0; SAMPLE_BUFFER_LEN],
            sample_len: 0,
            conv1_buffer: vec![0.0; cfg.d_model_frontend * 4],
            conv2_buffer: vec![0.0; cfg.c1 * 4],
            frame_count: 0,
            pending_samples: Vec::new(),
            accumulated_features: Vec::new(),
            accumulated_feature_count: 0,
            encoder_frames_emitted: 0,
            adapter_pos_offset: 0,
            memory: Vec::new(),
            memory_len: 0,
            k_cross: None,
            v_cross: None,
            cross_kv_valid: false,
            k_self: None,
            v_self: None,
            last_tokens: Vec::new(),
        }
    }

    fn reset_self_kv(&mut self) {
        self.k_self = None;
        self.v_self = None;
    }
}

fn resolve_graph_path(model_dir: &Path, stem: &str) -> Result<std::path::PathBuf> {
    let int8 = model_dir.join(format!("{stem}_int8.onnx"));
    if int8.exists() {
        return Ok(int8);
    }
    let fp32 = model_dir.join(format!("{stem}.onnx"));
    if fp32.exists() {
        return Ok(fp32);
    }
    Err(anyhow::anyhow!(
        "Missing Moonshine streaming graph: {} or {}",
        int8.display(),
        fp32.display()
    ))
}

impl MoonshineStreamingModel {
    pub fn is_streaming_dir(model_dir: &Path) -> bool {
        model_dir.join(STREAMING_CONFIG_FILENAME).exists() && model_dir.join(FRONTEND_ONNX).exists()
    }

    pub fn validate_model_dir(model_dir: &Path) -> Result<()> {
        let config_path = model_dir.join(STREAMING_CONFIG_FILENAME);
        if !config_path.exists() {
            return Err(anyhow::anyhow!(
                "Missing Moonshine streaming config: {}",
                config_path.display()
            ));
        }
        let frontend_path = model_dir.join(FRONTEND_ONNX);
        if !frontend_path.exists() {
            return Err(anyhow::anyhow!(
                "Missing Moonshine frontend model: {}",
                frontend_path.display()
            ));
        }
        resolve_graph_path(model_dir, "encoder")?;
        resolve_graph_path(model_dir, "adapter")?;
        resolve_graph_path(model_dir, "cross_kv")?;
        resolve_graph_path(model_dir, "decoder_kv")?;
        let tokenizer_path = model_dir.join(TOKENIZER_FILENAME);
        if !tokenizer_path.exists() {
            return Err(anyhow::anyhow!(
                "Missing Moonshine tokenizer: {}",
                tokenizer_path.display()
            ));
        }
        Ok(())
    }

    pub fn load(model_dir: impl AsRef<Path>, options: &OnnxSessionOptions) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        Self::validate_model_dir(model_dir)?;

        let config = MoonshineStreamingConfig::load(&model_dir.join(STREAMING_CONFIG_FILENAME))?;
        let frontend = load_session(model_dir.join(FRONTEND_ONNX), options)
            .with_context(|| "Failed to load Moonshine frontend.onnx")?;
        let encoder = load_session(resolve_graph_path(model_dir, "encoder")?, options)
            .with_context(|| "Failed to load Moonshine streaming encoder")?;
        let adapter = load_session(resolve_graph_path(model_dir, "adapter")?, options)
            .with_context(|| "Failed to load Moonshine streaming adapter")?;
        let cross_kv = load_session(resolve_graph_path(model_dir, "cross_kv")?, options)
            .with_context(|| "Failed to load Moonshine streaming cross_kv")?;
        let decoder_kv = load_session(resolve_graph_path(model_dir, "decoder_kv")?, options)
            .with_context(|| "Failed to load Moonshine streaming decoder_kv")?;

        Ok(Self {
            config,
            frontend: Mutex::new(frontend),
            encoder: Mutex::new(encoder),
            adapter: Mutex::new(adapter),
            cross_kv: Mutex::new(cross_kv),
            decoder_kv: Mutex::new(decoder_kv),
        })
    }

    pub fn new_state(&self) -> MoonshineStreamingState {
        MoonshineStreamingState::new(&self.config)
    }

    /// Feed raw 16 kHz PCM samples. Processes complete 640-sample multiples now;
    /// when `flush` is true, zero-pads any remaining samples up to 640.
    pub fn push_audio(
        &self,
        state: &mut MoonshineStreamingState,
        samples: &[f32],
        flush: bool,
    ) -> Result<usize, TranscriptionError> {
        state.pending_samples.extend_from_slice(samples);
        let available = state.pending_samples.len();
        let consume = if flush {
            if available == 0 {
                return Ok(0);
            }
            let rem = available % FRONTEND_CHUNK_MULTIPLE;
            if rem != 0 {
                state
                    .pending_samples
                    .resize(available + (FRONTEND_CHUNK_MULTIPLE - rem), 0.0);
            }
            state.pending_samples.len()
        } else {
            (available / FRONTEND_CHUNK_MULTIPLE) * FRONTEND_CHUNK_MULTIPLE
        };

        if consume == 0 {
            return Ok(0);
        }

        let chunk: Vec<f32> = state.pending_samples.drain(..consume).collect();
        self.run_frontend(state, &chunk)
    }

    fn run_frontend(
        &self,
        state: &mut MoonshineStreamingState,
        chunk: &[f32],
    ) -> Result<usize, TranscriptionError> {
        let audio = Array2::from_shape_vec((1, chunk.len()), chunk.to_vec())
            .map_err(|e| TranscriptionError::InvalidAudio(e.to_string()))?;
        let sample_buf =
            Array2::from_shape_vec((1, SAMPLE_BUFFER_LEN), state.sample_buffer.clone())
                .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let sample_len = Array1::from_vec(vec![state.sample_len]);
        let conv1 = Array3::from_shape_vec(
            (1, self.config.d_model_frontend, 4),
            state.conv1_buffer.clone(),
        )
        .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let conv2 = Array3::from_shape_vec((1, self.config.c1, 4), state.conv2_buffer.clone())
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let frame_count = Array1::from_vec(vec![state.frame_count]);

        let audio_t = Tensor::from_array(audio)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let sample_buf_t = Tensor::from_array(sample_buf)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let sample_len_t = Tensor::from_array(sample_len)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let conv1_t = Tensor::from_array(conv1)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let conv2_t = Tensor::from_array(conv2)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let frame_count_t = Tensor::from_array(frame_count)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

        let mut session = self.frontend.lock();
        let outputs = session
            .run(ort::inputs! {
                "audio_chunk" => audio_t,
                "sample_buffer" => sample_buf_t,
                "sample_len" => sample_len_t,
                "conv1_buffer" => conv1_t,
                "conv2_buffer" => conv2_t,
                "frame_count" => frame_count_t,
            })
            .map_err(|e| {
                TranscriptionError::InferenceError(format!("Moonshine frontend failed: {e}"))
            })?;

        let features = outputs
            .get("features")
            .ok_or_else(|| {
                TranscriptionError::InferenceError("Missing frontend features output".into())
            })?
            .try_extract_array::<f32>()
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let num_features = features.shape().get(1).copied().unwrap_or(0);
        if num_features > 0 {
            if let Some(slice) = features.as_slice() {
                state.accumulated_features.extend_from_slice(slice);
            } else {
                state.accumulated_features.extend(features.iter().copied());
            }
            state.accumulated_feature_count += num_features;
        }

        let sb_out = outputs
            .get("sample_buffer_out")
            .ok_or_else(|| TranscriptionError::InferenceError("Missing sample_buffer_out".into()))?
            .try_extract_array::<f32>()
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        state.sample_buffer.clear();
        state.sample_buffer.extend(sb_out.iter().copied());

        let sl_out = outputs
            .get("sample_len_out")
            .ok_or_else(|| TranscriptionError::InferenceError("Missing sample_len_out".into()))?
            .try_extract_array::<i64>()
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        state.sample_len = sl_out.iter().next().copied().unwrap_or(0);

        let c1_out = outputs
            .get("conv1_buffer_out")
            .ok_or_else(|| TranscriptionError::InferenceError("Missing conv1_buffer_out".into()))?
            .try_extract_array::<f32>()
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        state.conv1_buffer.clear();
        state.conv1_buffer.extend(c1_out.iter().copied());

        let c2_out = outputs
            .get("conv2_buffer_out")
            .ok_or_else(|| TranscriptionError::InferenceError("Missing conv2_buffer_out".into()))?
            .try_extract_array::<f32>()
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        state.conv2_buffer.clear();
        state.conv2_buffer.extend(c2_out.iter().copied());

        let fc_out = outputs
            .get("frame_count_out")
            .ok_or_else(|| TranscriptionError::InferenceError("Missing frame_count_out".into()))?
            .try_extract_array::<i64>()
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        state.frame_count = fc_out.iter().next().copied().unwrap_or(0);

        Ok(num_features)
    }

    /// Run sliding-window encoder and adapter on newly stable frames.
    /// Returns the number of new memory frames appended.
    pub fn encode(
        &self,
        state: &mut MoonshineStreamingState,
        is_final: bool,
    ) -> Result<usize, TranscriptionError> {
        let total_features = state.accumulated_feature_count;
        if total_features == 0 {
            return Ok(0);
        }

        let stable_count = if is_final {
            total_features
        } else {
            total_features.saturating_sub(self.config.total_lookahead)
        };
        if stable_count <= state.encoder_frames_emitted {
            return Ok(0);
        }
        let new_frames = stable_count - state.encoder_frames_emitted;

        let window_start = state
            .encoder_frames_emitted
            .saturating_sub(self.config.total_left_context);
        let window_size = total_features - window_start;
        let enc_dim = self.config.encoder_dim;

        let feat_slice = &state.accumulated_features[window_start * enc_dim..];
        let feat_view = ArrayView3::from_shape((1, window_size, enc_dim), feat_slice)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let feat_t = TensorRef::from_array_view(feat_view)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

        let new_encoded = {
            let mut enc_session = self.encoder.lock();
            let outputs = enc_session
                .run(ort::inputs! { "features" => feat_t })
                .map_err(|e| {
                    TranscriptionError::InferenceError(format!("Moonshine encoder failed: {e}"))
                })?;

            let encoded = outputs
                .get("encoded")
                .ok_or_else(|| TranscriptionError::InferenceError("Missing encoder output".into()))?
                .try_extract_array::<f32>()
                .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

            let start_idx = state.encoder_frames_emitted - window_start;
            let total_encoded = encoded.shape().get(1).copied().unwrap_or(0);
            if start_idx + new_frames > total_encoded {
                return Err(TranscriptionError::InferenceError(format!(
                    "Encoder window misaligned: start={start_idx}, new={new_frames}, total={total_encoded}"
                )));
            }

            let flat = encoded.as_standard_layout();
            let slice = flat.as_slice().ok_or_else(|| {
                TranscriptionError::InferenceError("Non-contiguous encoded".into())
            })?;
            slice[start_idx * enc_dim..(start_idx + new_frames) * enc_dim].to_vec()
        };

        let enc_slice_arr = Array3::from_shape_vec((1, new_frames, enc_dim), new_encoded)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let pos_arr = Array1::from_vec(vec![state.adapter_pos_offset]);

        let enc_slice_t = Tensor::from_array(enc_slice_arr)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let pos_t = Tensor::from_array(pos_arr)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

        {
            let mut adapter_session = self.adapter.lock();
            let outputs = adapter_session
                .run(ort::inputs! {
                    "encoded" => enc_slice_t,
                    "pos_offset" => pos_t,
                })
                .map_err(|e| {
                    TranscriptionError::InferenceError(format!("Moonshine adapter failed: {e}"))
                })?;

            let mem = outputs
                .get("memory")
                .ok_or_else(|| {
                    TranscriptionError::InferenceError("Missing adapter memory output".into())
                })?
                .try_extract_array::<f32>()
                .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

            if let Some(slice) = mem.as_slice() {
                state.memory.extend_from_slice(slice);
            } else {
                state.memory.extend(mem.iter().copied());
            }
        }

        state.memory_len += new_frames;
        state.encoder_frames_emitted = stable_count;
        state.adapter_pos_offset += new_frames as i64;
        state.cross_kv_valid = false;

        Ok(new_frames)
    }

    fn compute_cross_kv(
        &self,
        state: &mut MoonshineStreamingState,
    ) -> Result<(), TranscriptionError> {
        let mem_view = ArrayView3::from_shape(
            (1, state.memory_len, self.config.decoder_dim),
            &state.memory,
        )
        .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let mem_t = TensorRef::from_array_view(mem_view)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

        let mut session = self.cross_kv.lock();
        let mut outputs = session
            .run(ort::inputs! { "memory" => mem_t })
            .map_err(|e| {
                TranscriptionError::InferenceError(format!("Moonshine cross_kv failed: {e}"))
            })?;

        let k = outputs
            .remove("k_cross")
            .ok_or_else(|| TranscriptionError::InferenceError("Missing k_cross output".into()))?;
        let v = outputs
            .remove("v_cross")
            .ok_or_else(|| TranscriptionError::InferenceError("Missing v_cross output".into()))?;

        state.k_cross = Some(k);
        state.v_cross = Some(v);
        state.cross_kv_valid = true;
        Ok(())
    }

    fn empty_self_kv(&self) -> Result<DynValue, TranscriptionError> {
        let shape = [
            self.config.depth,
            1,
            self.config.nheads,
            0,
            self.config.head_dim,
        ];
        Ok(Tensor::from_array((shape, Vec::<f32>::new()))
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?
            .into_dyn())
    }

    fn run_decoder(
        &self,
        state: &mut MoonshineStreamingState,
        tokens: &[i64],
    ) -> Result<Vec<f32>, TranscriptionError> {
        if !state.cross_kv_valid || state.k_cross.is_none() || state.v_cross.is_none() {
            self.compute_cross_kv(state)?;
        }
        if state.k_self.is_none() || state.v_self.is_none() {
            state.k_self = Some(self.empty_self_kv()?);
            state.v_self = Some(self.empty_self_kv()?);
        }

        let token_view = ArrayView2::from_shape((1, tokens.len()), tokens)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
        let token_t = TensorRef::from_array_view(token_view)
            .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;

        let k_self = state.k_self.as_ref().unwrap();
        let v_self = state.v_self.as_ref().unwrap();
        let k_cross = state.k_cross.as_ref().unwrap();
        let v_cross = state.v_cross.as_ref().unwrap();

        let mut session = self.decoder_kv.lock();
        let mut outputs = session
            .run(ort::inputs! {
                "token" => token_t,
                "k_self" => k_self,
                "v_self" => v_self,
                "out_k_cross" => k_cross,
                "out_v_cross" => v_cross,
            })
            .map_err(|e| {
                TranscriptionError::InferenceError(format!("Moonshine decoder_kv failed: {e}"))
            })?;

        let logits_vec = {
            let logits = outputs
                .get("logits")
                .ok_or_else(|| TranscriptionError::InferenceError("Missing decoder logits".into()))?
                .try_extract_array::<f32>()
                .map_err(|e| TranscriptionError::InferenceError(e.to_string()))?;
            logits.iter().copied().collect()
        };

        state.k_self = Some(
            outputs
                .remove("out_k_self")
                .ok_or_else(|| TranscriptionError::InferenceError("Missing out_k_self".into()))?,
        );
        state.v_self = Some(
            outputs
                .remove("out_v_self")
                .ok_or_else(|| TranscriptionError::InferenceError("Missing out_v_self".into()))?,
        );

        Ok(logits_vec)
    }

    /// Greedy decode from BOS with optional speculative verification of a prior draft
    /// and optional trie-based vocabulary logit biasing.
    pub fn decode_full(
        &self,
        state: &mut MoonshineStreamingState,
        speculative: &[u32],
        mut biaser: Option<&mut VocabBiaser>,
    ) -> Result<Vec<u32>, TranscriptionError> {
        if state.memory_len == 0 {
            return Ok(Vec::new());
        }

        state.reset_self_kv();
        if let Some(b) = biaser.as_deref_mut() {
            b.reset();
        }
        let duration_sec = state.memory_len as f32 * 0.020;
        let max_tokens = ((duration_sec * 6.5).ceil() as usize)
            .max(1)
            .min(self.config.max_seq_len);
        let vocab = self.config.vocab_size;
        let eos = self.config.eos_id as u32;

        let pick = |row: &mut [f32], b: &Option<&mut VocabBiaser>| -> u32 {
            if let Some(biaser) = b.as_deref() {
                biaser.apply(row);
            }
            argmax_slice(row)
        };

        let mut result = Vec::new();
        let mut next_token: u32;

        if !speculative.is_empty() {
            let mut prompt = Vec::with_capacity(speculative.len() + 1);
            prompt.push(self.config.bos_id);
            prompt.extend(speculative.iter().map(|&t| i64::from(t)));

            let mut logits = self.run_decoder(state, &prompt)?;
            let mut diverge = 0usize;
            for (i, &draft) in speculative.iter().enumerate() {
                let pred = pick(&mut logits[i * vocab..(i + 1) * vocab], &biaser);
                if pred == draft {
                    diverge = i + 1;
                    if let Some(b) = biaser.as_deref_mut() {
                        b.advance(draft);
                    }
                } else {
                    break;
                }
            }

            result.extend_from_slice(&speculative[..diverge]);
            if diverge == speculative.len() {
                next_token = pick(
                    &mut logits[speculative.len() * vocab..(speculative.len() + 1) * vocab],
                    &biaser,
                );
            } else {
                state.reset_self_kv();
                let mut accepted = Vec::with_capacity(diverge + 1);
                accepted.push(self.config.bos_id);
                accepted.extend(speculative[..diverge].iter().map(|&t| i64::from(t)));
                let mut logits2 = self.run_decoder(state, &accepted)?;
                next_token = pick(
                    &mut logits2[diverge * vocab..(diverge + 1) * vocab],
                    &biaser,
                );
            }
        } else {
            let mut logits = self.run_decoder(state, &[self.config.bos_id])?;
            next_token = pick(&mut logits[..vocab], &biaser);
        }

        while next_token != eos && result.len() < max_tokens {
            result.push(next_token);
            if let Some(b) = biaser.as_deref_mut() {
                b.advance(next_token);
            }
            let mut logits = self.run_decoder(state, &[i64::from(next_token)])?;
            next_token = pick(&mut logits[..vocab], &biaser);
        }

        state.last_tokens = result.clone();
        Ok(result)
    }
}

/// Trie-based logit biaser that boosts continuation tokens matching custom vocabulary phrases.
pub struct VocabBiaser {
    nodes: Vec<HashMap<u32, usize>>,
    active: Vec<usize>,
    bonus: f32,
}

impl VocabBiaser {
    const DEFAULT_BONUS: f32 = 2.5;

    pub fn build<F>(phrases: &[String], mut encode: F) -> Option<Self>
    where
        F: FnMut(&str) -> Vec<u32>,
    {
        let mut nodes: Vec<HashMap<u32, usize>> = vec![HashMap::new()];
        let mut inserted = false;

        for raw in phrases {
            let phrase = raw.trim();
            if phrase.is_empty() {
                continue;
            }
            for variant in [phrase.to_string(), format!(" {phrase}")] {
                let tokens = encode(&variant);
                if tokens.is_empty() {
                    continue;
                }
                let mut cur = 0usize;
                for tok in tokens {
                    let next = if let Some(&id) = nodes[cur].get(&tok) {
                        id
                    } else {
                        let id = nodes.len();
                        nodes.push(HashMap::new());
                        nodes[cur].insert(tok, id);
                        id
                    };
                    cur = next;
                }
                inserted = true;
            }
        }

        if !inserted {
            return None;
        }
        Some(Self {
            nodes,
            active: vec![0],
            bonus: Self::DEFAULT_BONUS,
        })
    }

    pub fn reset(&mut self) {
        self.active.clear();
        self.active.push(0);
    }

    pub fn apply(&self, logits: &mut [f32]) {
        for &node in &self.active {
            for &tok in self.nodes[node].keys() {
                if let Some(slot) = logits.get_mut(tok as usize) {
                    *slot += self.bonus;
                }
            }
        }
    }

    pub fn advance(&mut self, token: u32) {
        let mut next_active = vec![0usize];
        for &node in &self.active {
            if let Some(&child) = self.nodes[node].get(&token) {
                if !self.nodes[child].is_empty() && !next_active.contains(&child) {
                    next_active.push(child);
                }
            }
        }
        self.active = next_active;
    }
}

fn argmax_slice(row: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in row.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}
