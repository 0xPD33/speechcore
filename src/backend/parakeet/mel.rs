#![allow(clippy::needless_range_loop)]

use ndarray::{ArrayD, IxDyn};
use rustfft::{num_complex::Complex, FftPlanner};
use std::sync::Arc;

const SAMPLE_RATE: f32 = 16000.0;
const FFT_SIZE: usize = 512;
const WINDOW_SIZE: usize = 400;
const HOP_SIZE: usize = 160;
const N_MELS: usize = 128;
const PREEMPHASIS: f32 = 0.97;
/// NeMo FilterbankFeatures additive log guard (2^-24).
const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8;
/// NeMo per-feature normalization stability constant.
const NORM_EPS: f32 = 1e-5;

pub struct MelSpectrogram {
    fft_size: usize,
    window_size: usize,
    hop_size: usize,
    n_mels: usize,
    preemphasis: f32,
    hann_window: Vec<f32>,
    /// Sparse triangular filters stored as `(start_bin, weights)`.
    mel_filterbank: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn rustfft::Fft<f32>>,
}

fn hz_to_mel(hz: f32) -> f32 {
    if hz < 1000.0 {
        hz / 200.0 * 3.0
    } else {
        15.0 + (hz / 1000.0).ln() * (27.0 / (6400.0f32 / 1000.0).ln())
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * (6400.0f32 / 1000.0).ln() / 27.0).exp()
    }
}

fn build_mel_filterbank(
    n_mels: usize,
    fft_size: usize,
    sample_rate: f32,
) -> Vec<(usize, Vec<f32>)> {
    let num_fft_bins = fft_size / 2 + 1;
    let f_min = 0.0f32;
    let f_max = sample_rate / 2.0;

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);

    // n_mels + 2 equally spaced points in mel scale
    let mel_points: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32)
        .collect();

    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz(m)).collect();

    // Convert Hz to FFT bin indices (floating point)
    let bin_points: Vec<f32> = hz_points
        .iter()
        .map(|&hz| hz * fft_size as f32 / sample_rate)
        .collect();

    let mut filterbank = Vec::with_capacity(n_mels);

    for m in 0..n_mels {
        let f_left = bin_points[m];
        let f_center = bin_points[m + 1];
        let f_right = bin_points[m + 2];
        // Slaney normalization: normalize each filter to have unit area
        let enorm = 2.0 / (mel_to_hz(mel_points[m + 2]) - mel_to_hz(mel_points[m]));

        let mut start = None;
        let mut weights = Vec::new();
        for k in 0..num_fft_bins {
            let k_f = k as f32;
            let mut weight = 0.0f32;
            if k_f >= f_left && k_f <= f_center && f_center > f_left {
                weight = (k_f - f_left) / (f_center - f_left);
            } else if k_f > f_center && k_f <= f_right && f_right > f_center {
                weight = (f_right - k_f) / (f_right - f_center);
            }
            weight *= enorm;
            if weight > 0.0 {
                if start.is_none() {
                    start = Some(k);
                }
                weights.push(weight);
            } else if start.is_some() {
                break;
            }
        }

        filterbank.push((start.unwrap_or(0), weights));
    }

    filterbank
}

/// Symmetric Hann window matching PyTorch `torch.hann_window(size, periodic=False)`.
fn build_hann_window(size: usize) -> Vec<f32> {
    let denom = (size.saturating_sub(1)).max(1) as f32;
    (0..size)
        .map(|n| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / denom).cos()))
        .collect()
}

impl Default for MelSpectrogram {
    fn default() -> Self {
        Self::new()
    }
}

impl MelSpectrogram {
    pub fn new() -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);
        let hann_window = build_hann_window(WINDOW_SIZE);
        let mel_filterbank = build_mel_filterbank(N_MELS, FFT_SIZE, SAMPLE_RATE);

        Self {
            fft_size: FFT_SIZE,
            window_size: WINDOW_SIZE,
            hop_size: HOP_SIZE,
            n_mels: N_MELS,
            preemphasis: PREEMPHASIS,
            hann_window,
            mel_filterbank,
            fft,
        }
    }

    pub fn compute(&self, samples: &[f32]) -> ArrayD<f32> {
        if samples.is_empty() {
            return ArrayD::zeros(IxDyn(&[1, self.n_mels, 0]));
        }

        // 1. Preemphasis
        let mut emphasized = Vec::with_capacity(samples.len());
        emphasized.push(samples[0]);
        for i in 1..samples.len() {
            emphasized.push(samples[i] - self.preemphasis * samples[i - 1]);
        }

        // 2. Match torch.stft(..., center=True, pad_mode="constant"): n_fft / 2 zeros each side.
        let pad = self.fft_size / 2;
        let win_offset = (self.fft_size - self.window_size) / 2;
        let num_frames = emphasized.len() / self.hop_size + 1;

        // 3. Frame, window, FFT, and sparse mel filterbank into flat [n_mels, num_frames]
        let num_fft_bins = self.fft_size / 2 + 1;
        let mut data = vec![0.0f32; self.n_mels * num_frames];
        let mut power = vec![0.0f32; num_fft_bins];
        let mut fft_buffer: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); self.fft_size];
        let zero = Complex::new(0.0, 0.0);
        let sig_len = emphasized.len() as isize;
        let base_shift = win_offset as isize - pad as isize;

        for frame_idx in 0..num_frames {
            let frame_origin = (frame_idx * self.hop_size) as isize + base_shift;
            fft_buffer[..win_offset].fill(zero);
            fft_buffer[win_offset + self.window_size..].fill(zero);

            for i in 0..self.window_size {
                let src = frame_origin + i as isize;
                let sample = if src >= 0 && src < sig_len {
                    emphasized[src as usize]
                } else {
                    0.0
                };
                fft_buffer[win_offset + i] = Complex::new(sample * self.hann_window[i], 0.0);
            }

            // FFT
            self.fft.process(&mut fft_buffer);

            // Power spectrum (magnitude squared)
            for (dst, c) in power.iter_mut().zip(&fft_buffer[..num_fft_bins]) {
                *dst = c.norm_sqr();
            }

            // Apply sparse mel filterbank
            for (m, (start_bin, weights)) in self.mel_filterbank.iter().enumerate() {
                let sum: f32 = weights
                    .iter()
                    .zip(&power[*start_bin..*start_bin + weights.len()])
                    .map(|(w, p)| w * p)
                    .sum();
                data[m * num_frames + frame_idx] = sum;
            }
        }

        // 5. Log mel spectrogram with additive guard and 6. NeMo unbiased per-feature normalization
        let inv_frames = 1.0 / num_frames as f32;
        let var_denom = if num_frames > 1 {
            (num_frames - 1) as f32
        } else {
            1.0
        };
        for bin in data.chunks_exact_mut(num_frames) {
            let mut sum = 0.0f32;
            for val in bin.iter_mut() {
                let logged = (*val + LOG_ZERO_GUARD).ln();
                *val = logged;
                sum += logged;
            }
            let mean = sum * inv_frames;
            let var = bin
                .iter()
                .map(|&v| {
                    let diff = v - mean;
                    diff * diff
                })
                .sum::<f32>()
                / var_denom;
            let inv_std = 1.0 / (var.sqrt() + NORM_EPS);
            for val in bin.iter_mut() {
                *val = (*val - mean) * inv_std;
            }
        }

        // 7. Reshape to [1, 128, T]
        ArrayD::from_shape_vec(IxDyn(&[1, self.n_mels, num_frames]), data)
            .expect("mel spectrogram shape mismatch")
    }
}
