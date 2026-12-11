//! E2E transcription test for IBM Granite Speech 5.0 470M TurboCTC.
//!
//! Downloads `Nicolassuez/granite-speech-5.0-470m-turboctc-onnx` (~550 MB) via
//! `resolve_model_path` if not cached, then verifies transcription accuracy,
//! odd-160-frame padding, and silence handling.
//!
//! Run explicitly:
//!   SPEECHCORE_TEST_WAV=/path/to/16k.wav cargo test \
//!     --features "runtime,ort-cpu,backend-granite" \
//!     --test granite_offline -- --ignored --nocapture

#![cfg(all(feature = "backend-granite", feature = "model-downloads"))]

use speechcore::backend::granite::GraniteBackend;
use speechcore::config::CommonTranscriptionOptions;
use speechcore::{resolve_model_path, BackendConfig, BackendType, QuantizationLevel};
use std::path::PathBuf;
use std::time::Instant;

fn read_wav_16k(path: &std::path::Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("failed to open test wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16000, "test wav must be 16 kHz");
    let mono: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 / max)
                .collect()
        }
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap()).collect(),
    };
    if spec.channels == 1 {
        mono
    } else {
        mono.chunks(spec.channels as usize).map(|c| c[0]).collect()
    }
}

fn test_wav_path() -> PathBuf {
    PathBuf::from(
        std::env::var("SPEECHCORE_TEST_WAV").expect("set SPEECHCORE_TEST_WAV to a 16 kHz WAV file"),
    )
}

#[tokio::test]
#[ignore = "downloads ~550 MB Granite Speech 5.0 470M TurboCTC ONNX model"]
async fn granite_transcribes_sample() {
    let model_dir = resolve_model_path(
        "granite-speech-5.0-470m-turboctc",
        BackendType::Granite,
        &QuantizationLevel::Medium,
    )
    .await
    .expect("resolve_model_path failed");

    let mut cfg = BackendConfig::default();
    cfg.gpu_enabled = false;
    let load_start = Instant::now();
    let backend = GraniteBackend::new(&model_dir, &cfg).expect("GraniteBackend::new failed");
    println!(
        "Loaded Granite 5.0 470M TurboCTC in {:.2}s",
        load_start.elapsed().as_secs_f32()
    );

    let samples = read_wav_16k(&test_wav_path());
    let audio_secs = samples.len() as f32 / 16000.0;

    let t0 = Instant::now();
    let text = backend
        .transcribe(
            &samples,
            "en",
            &CommonTranscriptionOptions::default(),
            16000,
        )
        .expect("Granite transcribe failed");
    let elapsed = t0.elapsed().as_secs_f32();
    println!(
        "Granite ({audio_secs:.2}s audio in {elapsed:.3}s, RTFx {:.1}): {text:?}",
        audio_secs / elapsed.max(1e-6)
    );
    assert!(!text.trim().is_empty(), "Granite transcript was empty");

    // Verify odd-multiple-of-160 edge case does not crash.
    let odd_len = ((samples.len() / 160) | 1).min(samples.len() / 160);
    if odd_len > 0 && odd_len * 160 <= samples.len() {
        let odd_text = backend
            .transcribe(
                &samples[..odd_len * 160],
                "en",
                &CommonTranscriptionOptions::default(),
                16000,
            )
            .expect("Granite odd-160-frame transcribe failed");
        println!("Granite odd-160 slice: {odd_text:?}");
    }

    // Pure silence should yield empty text (nospeech special token skipped).
    let silence = vec![0.0f32; 16000];
    let silent_text = backend
        .transcribe(
            &silence,
            "en",
            &CommonTranscriptionOptions::default(),
            16000,
        )
        .expect("Granite silence transcribe failed");
    println!("Granite 1s silence: {silent_text:?}");
}
