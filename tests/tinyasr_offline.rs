//! E2E transcription test for Telegram TinyASR (quantized INT4 Zipformer/Zapformer).
//!
//! Downloads `TelegramMessenger/TinyASR` (`en-ru-uk.tzf.gz`, `tinylid.bin.gz`,
//! `silero_vad.onnx.gz`, ~38 MiB total) via `resolve_model_path` if not cached,
//! then verifies explicit-language transcription, `auto` LID detection,
//! context-biased vocabulary, and silence handling.
//!
//! Run explicitly:
//!   SPEECHCORE_TEST_PCM=/path/to/16k_s16le.pcm cargo test --release \
//!     --no-default-features --features backend-tinyasr \
//!     --test tinyasr_offline -- --ignored --nocapture

#![cfg(all(feature = "backend-tinyasr", feature = "model-downloads"))]

use speechcore::backend::tinyasr::TinyAsrBackend;
use speechcore::config::CommonTranscriptionOptions;
use speechcore::{resolve_model_path, BackendConfig, BackendType, QuantizationLevel};
use std::path::PathBuf;
use std::time::Instant;

fn read_audio_16k() -> Vec<f32> {
    if let Ok(pcm_path) = std::env::var("SPEECHCORE_TEST_PCM") {
        let bytes = std::fs::read(&pcm_path).expect("failed to read SPEECHCORE_TEST_PCM");
        return bytes
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0)
            .collect();
    }
    let wav_path = PathBuf::from(
        std::env::var("SPEECHCORE_TEST_WAV")
            .expect("set SPEECHCORE_TEST_PCM or SPEECHCORE_TEST_WAV to 16 kHz audio"),
    );
    let mut reader = hound::WavReader::open(wav_path).expect("failed to open test wav");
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

#[tokio::test]
#[ignore = "downloads ~38 MiB TinyASR en-ru-uk pack + tinylid + silero_vad"]
async fn tinyasr_transcribes_sample() {
    let model_path = resolve_model_path("en-ru-uk", BackendType::TinyAsr, &QuantizationLevel::Low)
        .await
        .expect("resolve_model_path failed");

    let cfg = BackendConfig {
        gpu_enabled: false,
        ..Default::default()
    };
    let load_start = Instant::now();
    let backend = TinyAsrBackend::new(&model_path, &cfg).expect("TinyAsrBackend::new failed");
    println!(
        "Loaded TinyASR en-ru-uk in {:.2}s (langs: {:?})",
        load_start.elapsed().as_secs_f32(),
        backend.capabilities().supported_languages
    );

    let samples = read_audio_16k();
    let audio_secs = samples.len() as f32 / 16000.0;

    // 1. Explicit English with default beam search.
    let t0 = Instant::now();
    let text = backend
        .transcribe(
            &samples,
            "en",
            &CommonTranscriptionOptions::default(),
            16000,
        )
        .expect("TinyASR transcribe (en) failed");
    let elapsed = t0.elapsed().as_secs_f32();
    println!(
        "TinyASR en ({audio_secs:.2}s audio in {elapsed:.3}s, RTFx {:.1}): {text:?}",
        audio_secs / elapsed.max(1e-6)
    );
    assert!(!text.trim().is_empty(), "TinyASR en transcript was empty");

    // 2. Auto language detection via tinylid.
    let t1 = Instant::now();
    let auto_text = backend
        .transcribe(
            &samples,
            "auto",
            &CommonTranscriptionOptions::default(),
            16000,
        )
        .expect("TinyASR transcribe (auto) failed");
    let auto_elapsed = t1.elapsed().as_secs_f32();
    println!(
        "TinyASR auto ({audio_secs:.2}s audio in {auto_elapsed:.3}s, RTFx {:.1}): {auto_text:?}",
        audio_secs / auto_elapsed.max(1e-6)
    );
    assert!(
        !auto_text.trim().is_empty(),
        "TinyASR auto transcript was empty"
    );

    // 3. Greedy mode (beam_size = 1) + vocabulary context biasing.
    let greedy_opts = CommonTranscriptionOptions {
        beam_size: 1,
        vocabulary: vec!["Sonori".to_string(), "NixOS".to_string()],
        ..Default::default()
    };
    let t2 = Instant::now();
    let greedy_text = backend
        .transcribe(&samples, "en", &greedy_opts, 16000)
        .expect("TinyASR greedy transcribe failed");
    let greedy_elapsed = t2.elapsed().as_secs_f32();
    println!(
        "TinyASR greedy+vocab ({audio_secs:.2}s audio in {greedy_elapsed:.3}s, RTFx {:.1}): {greedy_text:?}",
        audio_secs / greedy_elapsed.max(1e-6)
    );
    assert!(
        !greedy_text.trim().is_empty(),
        "TinyASR greedy transcript was empty"
    );

    // 4. Unsupported language returns a clear error.
    let bad_lang = backend.transcribe(
        &samples,
        "de",
        &CommonTranscriptionOptions::default(),
        16000,
    );
    assert!(
        bad_lang.is_err(),
        "Expected UnsupportedLanguage for 'de' on en-ru-uk pack"
    );

    // 5. Pure silence yields empty text.
    let silence = vec![0.0f32; 16000];
    let silent_text = backend
        .transcribe(
            &silence,
            "en",
            &CommonTranscriptionOptions::default(),
            16000,
        )
        .expect("TinyASR silence transcribe failed");
    println!("TinyASR 1s silence: {silent_text:?}");
    assert!(
        silent_text.trim().is_empty(),
        "Expected empty transcript for pure silence, got {silent_text:?}"
    );
}
