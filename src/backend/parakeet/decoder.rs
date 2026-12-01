use crate::backend::traits::TranscriptionError;
use ndarray::{s, ArrayD};
use ort::session::Session;
use ort::value::{DynValue, Tensor, TensorRef};
use parking_lot::Mutex;

/// Decoder state held as ONNX values so RNN states pass across steps without copies.
struct DecoderState {
    /// Decoder hidden output [B, 640, 1] (float)
    output: DynValue,
    /// RNN state: states [2, B, 640] (float)
    states: DynValue,
    /// RNN state: the concat buffer [2, 1, 640] (float)
    concat_state: DynValue,
}

/// Run the prediction network (decoder) with a single token.
///
/// Decoder inputs:
///   targets: [B, 1] (int32)
///   target_length: [B] (int32)
///   states.1: [2, B, 640] (float) — RNN hidden state
///   onnx::Slice_3: [2, 1, 640] (float) — concat buffer
///
/// Decoder outputs:
///   outputs: [B, 640, 1] (float) — prediction network output
///   prednet_lengths: [B] (int32)
///   states: [2, B, 640] (float) — updated RNN state
///   162: [2, concat_dim, 640] (float) — updated concat buffer
fn run_decoder(
    session: &mut Session,
    token_id: u32,
    target_length: &Tensor<i32>,
    prev_state: &DecoderState,
) -> Result<DecoderState, TranscriptionError> {
    let target_val = [token_id as i32];
    let targets_tensor = TensorRef::from_array_view(([1usize, 1], target_val.as_slice()))
        .map_err(|e| TranscriptionError::InferenceError(format!("Tensor error: {}", e)))?;

    let mut outputs = session
        .run(ort::inputs! {
            "targets" => targets_tensor,
            "target_length" => target_length,
            "states.1" => &prev_state.states,
            "onnx::Slice_3" => &prev_state.concat_state,
        })
        .map_err(|e| TranscriptionError::InferenceError(format!("Decoder failed: {}", e)))?;

    let dec_output = outputs
        .remove("outputs")
        .ok_or_else(|| TranscriptionError::InferenceError("Missing decoder 'outputs'".into()))?;
    let new_states = outputs
        .remove("states")
        .ok_or_else(|| TranscriptionError::InferenceError("Missing decoder 'states'".into()))?;
    let new_concat = outputs
        .remove("162")
        .ok_or_else(|| TranscriptionError::InferenceError("Missing decoder '162'".into()))?;

    Ok(DecoderState {
        output: dec_output,
        states: new_states,
        concat_state: new_concat,
    })
}

/// Run joiner: combines encoder frame + decoder output and returns `(token_id, duration)`.
///
/// Joiner inputs:
///   encoder_outputs: [B, 1024, 1] (float)
///   decoder_outputs: [B, 640, 1] (float)
///
/// Joiner outputs:
///   outputs: [B, 1, 1, 8198] (float) — vocab_size + num_durations
fn run_joiner_step(
    session: &mut Session,
    enc_frame: &[f32],
    decoder_out: &DynValue,
    vocab_size: usize,
) -> Result<(u32, usize), TranscriptionError> {
    let enc_tensor = TensorRef::from_array_view(([1usize, enc_frame.len(), 1], enc_frame))
        .map_err(|e| {
            TranscriptionError::InferenceError(format!("Encoder frame tensor error: {}", e))
        })?;

    let outputs = session
        .run(ort::inputs! {
            "encoder_outputs" => enc_tensor,
            "decoder_outputs" => decoder_out,
        })
        .map_err(|e| TranscriptionError::InferenceError(format!("Joiner failed: {}", e)))?;

    let (_, logits_flat) = outputs
        .get("outputs")
        .ok_or_else(|| TranscriptionError::InferenceError("Missing joiner 'outputs'".into()))?
        .try_extract_tensor::<f32>()
        .map_err(|e| TranscriptionError::InferenceError(format!("Joiner output error: {}", e)))?;

    if logits_flat.len() < vocab_size + 5 {
        return Err(TranscriptionError::InferenceError(format!(
            "Joiner output too small: {} (expected at least {})",
            logits_flat.len(),
            vocab_size + 5
        )));
    }

    let token = argmax(&logits_flat[..vocab_size]) as u32;
    let duration = argmax(&logits_flat[vocab_size..vocab_size + 5]);
    Ok((token, duration))
}

pub fn greedy_decode_tdt(
    encoder_output: &ArrayD<f32>, // shape: [B, 1024, T]
    encoded_length: usize,        // actual number of valid encoder frames
    decoder: &Mutex<Session>,
    joiner: &Mutex<Session>,
    vocab_size: usize,
    blank_id: u32,
    max_steps: usize,
) -> Result<Vec<u32>, TranscriptionError> {
    let num_frames = encoded_length;
    let enc_dim = encoder_output.shape().get(1).copied().unwrap_or(0);
    if num_frames == 0 || enc_dim == 0 {
        return Ok(Vec::new());
    }

    let mut tokens: Vec<u32> = Vec::new();
    let mut t: usize = 0;

    let target_length = Tensor::from_array(([1usize], vec![1i32]))
        .map_err(|e| TranscriptionError::InferenceError(format!("Tensor error: {}", e)))?;

    // Initialize decoder state with zeros
    let initial_state = DecoderState {
        output: Tensor::from_array(([1usize, 640, 1], vec![0.0f32; 640]))
            .map_err(|e| TranscriptionError::InferenceError(format!("Tensor error: {}", e)))?
            .into_dyn(),
        states: Tensor::from_array(([2usize, 1, 640], vec![0.0f32; 2 * 640]))
            .map_err(|e| TranscriptionError::InferenceError(format!("Tensor error: {}", e)))?
            .into_dyn(),
        concat_state: Tensor::from_array(([2usize, 1, 640], vec![0.0f32; 2 * 640]))
            .map_err(|e| TranscriptionError::InferenceError(format!("Tensor error: {}", e)))?
            .into_dyn(),
    };

    // Lock both sessions once for the full decode loop.
    let mut decoder_session = decoder.lock();
    let mut joiner_session = joiner.lock();

    // Run decoder with blank token to get initial state
    let mut dec_state = run_decoder(
        &mut decoder_session,
        blank_id,
        &target_length,
        &initial_state,
    )?;
    // Cap same-frame emissions on duration == 0 so a degenerate frame cannot loop.
    const MAX_SYMBOLS_PER_STEP: usize = 10;
    let mut enc_frame_buf = vec![0.0f32; enc_dim];
    let mut loaded_frame: Option<usize> = None;
    let mut emitted_on_frame: usize = 0;

    let mut step_count = 0;
    while t < num_frames && step_count < max_steps {
        step_count += 1;

        if loaded_frame != Some(t) {
            for (dst, &src) in enc_frame_buf
                .iter_mut()
                .zip(encoder_output.slice(s![0, .., t]).iter())
            {
                *dst = src;
            }
            loaded_frame = Some(t);
        }

        let (token, duration) = run_joiner_step(
            &mut joiner_session,
            &enc_frame_buf,
            &dec_state.output,
            vocab_size,
        )?;

        if token != blank_id {
            tokens.push(token);
            dec_state = run_decoder(&mut decoder_session, token, &target_length, &dec_state)?;
            if duration == 0 {
                emitted_on_frame += 1;
                if emitted_on_frame >= MAX_SYMBOLS_PER_STEP {
                    t += 1;
                    emitted_on_frame = 0;
                }
            } else {
                t += duration;
                emitted_on_frame = 0;
            }
        } else {
            t += duration.max(1);
            emitted_on_frame = 0;
        }
    }

    Ok(tokens)
}

fn argmax(slice: &[f32]) -> usize {
    slice
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}
