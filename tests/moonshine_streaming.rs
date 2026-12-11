//! E2E transcription test for Moonshine v2 Streaming (`streaming-small`).
//!
//! Downloads `Masterx/moonshine-streaming-small-ONNX` (~207 MB) via `resolve_model_path`
//! if not cached, then verifies both offline and incremental streaming paths.
//!
//! Run explicitly:
//!   SPEECHCORE_TEST_WAV=/path/to/16k.wav cargo test \
//!     --features "runtime,ort-cpu,backend-moonshine" \
//!     --test moonshine_streaming -- --ignored --nocapture

#![cfg(all(feature = "backend-moonshine", feature = "model-downloads"))]

use speechcore::backend::moonshine::MoonshineBackend;
use speechcore::config::{CommonTranscriptionOptions, MoonshineOptions};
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
#[ignore = "downloads ~207 MB Moonshine v2 streaming-small ONNX model"]
async fn moonshine_streaming_offline_and_incremental() {
    let model_dir = resolve_model_path(
        "streaming-small",
        BackendType::Moonshine,
        &QuantizationLevel::Medium,
    )
    .await
    .expect("resolve_model_path failed");

    let mut cfg = BackendConfig::default();
    cfg.gpu_enabled = false;
    let load_start = Instant::now();
    let backend = MoonshineBackend::new(&model_dir, &cfg).expect("MoonshineBackend::new failed");
    println!(
        "Loaded Moonshine streaming-small in {:.2}s",
        load_start.elapsed().as_secs_f32()
    );
    assert!(
        backend.capabilities().supports_streaming,
        "streaming-small must report supports_streaming = true"
    );

    let samples = read_wav_16k(&test_wav_path());
    let audio_secs = samples.len() as f32 / 16000.0;

    let t0 = Instant::now();
    let offline = backend
        .transcribe(
            &samples,
            "en",
            &CommonTranscriptionOptions::default(),
            &MoonshineOptions::default(),
            16000,
        )
        .expect("offline transcribe failed");
    let offline_secs = t0.elapsed().as_secs_f32();
    println!(
        "Offline ({audio_secs:.2}s audio in {offline_secs:.3}s, RTFx {:.1}): {offline:?}",
        audio_secs / offline_secs.max(1e-6)
    );
    assert!(!offline.trim().is_empty(), "offline transcript was empty");

    let t1 = Instant::now();
    backend.stream_reset().expect("stream_reset failed");
    let mut partials = 0usize;
    let mut last_partial = String::new();
    for chunk in samples.chunks(5120) {
        let partial = backend.stream_push(chunk).expect("stream_push failed");
        if partial != last_partial && !partial.is_empty() {
            partials += 1;
            println!("  partial #{partials}: {partial:?}");
            last_partial = partial;
        }
    }
    let streamed = backend.stream_finish().expect("stream_finish failed");
    let stream_secs = t1.elapsed().as_secs_f32();
    println!(
        "Streamed ({audio_secs:.2}s audio in {stream_secs:.3}s, RTFx {:.1}): {streamed:?}",
        audio_secs / stream_secs.max(1e-6)
    );
    assert!(!streamed.trim().is_empty(), "streamed transcript was empty");
    assert!(partials > 0, "expected at least one incremental partial");
    let offline_words: Vec<&str> = offline.split_whitespace().collect();
    let streamed_words: Vec<&str> = streamed.split_whitespace().collect();
    let matching = offline_words
        .iter()
        .filter(|w| streamed_words.iter().any(|s| s.eq_ignore_ascii_case(w)))
        .count();
    assert!(
        matching * 5 >= offline_words.len() * 4,
        "streamed transcript diverged too far from offline:\n  offline:  {offline}\n  streamed: {streamed}"
    );
}
