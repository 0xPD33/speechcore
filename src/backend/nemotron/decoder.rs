//! RNNT greedy decoding: LSTM prediction network + joint network.
//!
//! State (`h`, `c`, last prediction output) is exposed so it can persist across
//! streaming chunks; the offline path just primes it once per utterance.

use crate::backend::traits::TranscriptionError;
use ort::session::Session;
use ort::value::{DynValue, Tensor, TensorRef};
use parking_lot::Mutex;

const D_MODEL: usize = 1024;
const DEC_LAYERS: usize = 2;
const DEC_HIDDEN: usize = 640;
const VOCAB: usize = 13088;
pub const BLANK: i64 = 13087;
const MAX_SYMBOLS: usize = 10;

/// Prediction-network recurrent state for one utterance.
pub struct RnntState {
    h: DynValue,       // [2, 1, 640]
    c: DynValue,       // [2, 1, 640]
    dec_out: Vec<f32>, // [640] fed as [1, 1, 640] to the joint network
}

impl RnntState {
    /// Initialize and prime the prediction net with a blank token.
    pub fn primed(decoder: &Mutex<Session>) -> Result<Self, TranscriptionError> {
        let h = Tensor::from_array((
            [DEC_LAYERS, 1, DEC_HIDDEN],
            vec![0.0f32; DEC_LAYERS * DEC_HIDDEN],
        ))
        .map_err(|e| TranscriptionError::InferenceError(format!("init h: {e}")))?
        .into_dyn();
        let c = Tensor::from_array((
            [DEC_LAYERS, 1, DEC_HIDDEN],
            vec![0.0f32; DEC_LAYERS * DEC_HIDDEN],
        ))
        .map_err(|e| TranscriptionError::InferenceError(format!("init c: {e}")))?
        .into_dyn();
        let mut dec_out = vec![0.0f32; DEC_HIDDEN];
        let mut session = decoder.lock();
        let (h, c) = run_decoder(&mut session, BLANK, &h, &c, &mut dec_out)?;
        Ok(Self { h, c, dec_out })
    }
}

/// Greedy-decode a batch of encoder frames, appending emitted token ids to
/// `tokens` and advancing `state`. `enc_frames` is row-major `[T, 1024]`.
pub fn decode_frames(
    decoder: &Mutex<Session>,
    joiner: &Mutex<Session>,
    state: &mut RnntState,
    enc_frames: &[Vec<f32>],
    tokens: &mut Vec<i64>,
) -> Result<(), TranscriptionError> {
    if enc_frames.is_empty() {
        return Ok(());
    }
    let mut decoder_session = decoder.lock();
    let mut joiner_session = joiner.lock();

    for frame in enc_frames {
        let mut emitted = 0;
        loop {
            let k = run_joiner_argmax(&mut joiner_session, frame, &state.dec_out)?;
            if k == BLANK || emitted >= MAX_SYMBOLS {
                break;
            }
            tokens.push(k);
            emitted += 1;
            let (h, c) = run_decoder(
                &mut decoder_session,
                k,
                &state.h,
                &state.c,
                &mut state.dec_out,
            )?;
            state.h = h;
            state.c = c;
        }
    }
    Ok(())
}

fn run_decoder(
    session: &mut Session,
    token: i64,
    h: &DynValue,
    c: &DynValue,
    dec_out: &mut Vec<f32>,
) -> Result<(DynValue, DynValue), TranscriptionError> {
    let target_val = [token];
    let targets = TensorRef::from_array_view(([1usize, 1], target_val.as_slice()))
        .map_err(|e| TranscriptionError::InferenceError(format!("targets tensor: {e}")))?;

    let mut outputs = session
        .run(ort::inputs! {
            "targets" => targets,
            "h_in" => h,
            "c_in" => c,
        })
        .map_err(|e| TranscriptionError::InferenceError(format!("decoder run: {e}")))?;

    {
        let (_, dec_slice) = outputs
            .get("decoder_output")
            .ok_or_else(|| TranscriptionError::InferenceError("missing decoder_output".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| {
                TranscriptionError::InferenceError(format!("decoder_output extract: {e}"))
            })?;
        dec_out.clear();
        dec_out.extend_from_slice(dec_slice);
    }

    let h_out = outputs
        .remove("h_out")
        .ok_or_else(|| TranscriptionError::InferenceError("missing h_out".into()))?;
    let c_out = outputs
        .remove("c_out")
        .ok_or_else(|| TranscriptionError::InferenceError("missing c_out".into()))?;
    Ok((h_out, c_out))
}

fn run_joiner_argmax(
    session: &mut Session,
    enc_frame: &[f32], // [1024]
    dec_out: &[f32],   // [640]
) -> Result<i64, TranscriptionError> {
    let enc = TensorRef::from_array_view(([1usize, 1, D_MODEL], enc_frame))
        .map_err(|e| TranscriptionError::InferenceError(format!("enc frame tensor: {e}")))?;
    let dec = TensorRef::from_array_view(([1usize, 1, DEC_HIDDEN], dec_out))
        .map_err(|e| TranscriptionError::InferenceError(format!("dec out tensor: {e}")))?;

    let outputs = session
        .run(ort::inputs! {
            "encoder_output" => enc,
            "decoder_output" => dec,
        })
        .map_err(|e| TranscriptionError::InferenceError(format!("joiner run: {e}")))?;

    let (_, logits) = outputs
        .get("joint_output")
        .ok_or_else(|| TranscriptionError::InferenceError("missing joint_output".into()))?
        .try_extract_tensor::<f32>()
        .map_err(|e| TranscriptionError::InferenceError(format!("joint extract: {e}")))?;
    let vocab_logits = &logits[..VOCAB.min(logits.len())];
    Ok(argmax(vocab_logits) as i64)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}
