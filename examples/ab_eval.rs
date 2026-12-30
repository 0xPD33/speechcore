//! Reproducible A/B pipeline evaluator for speechcore.
//!
//! Runs recordings through the real manual-mode pipeline (`SileroVad` +
//! 320 ms parts + `ManualAssembly` + optional live preview + post-processing)
//! and compares Policy A (`ManualAudioPolicy::legacy_global()`) against Policy B
//! (each backend's adaptive `ManualAudioPolicy`), reporting exact WER, dropped
//! words (deletions), hallucinations (insertions), and Stop latency.
//!
//! Usage:
//!   cargo run --release --features "runtime,backend-tinyasr,backend-granite,backend-parakeet,backend-moonshine,backend-whisper-cpp" \
//!     --example ab_eval -- \
//!     --backend tiny_asr:en-ru-uk \
//!     --backend granite:granite-speech-5.0-470m-turboctc \
//!     --backend parakeet:parakeet-tdt-0.6b-v3 \
//!     --backend moonshine:streaming-small \
//!     --backend whisper_cpp:large-v3-turbo \
//!     --live-preview \
//!     --out /tmp/ab_report.md
//!
//!   # Or evaluate against your own Sonori training-data manifest:
//!   cargo run --release --features "runtime,backend-tinyasr" --example ab_eval -- \
//!     --backend tiny_asr:en-ru-uk \
//!     --manifest ~/.local/share/sonori/training-data/manifest.jsonl

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use speechcore::config::{SpeechConfig, VadConfigSerde};
use speechcore::{
    create_backend, replay_manual_session, resolve_model_path, BackendConfig, BackendType,
    ManualAudioPolicy, QuantizationLevel, SileroVad, SAMPLE_RATE,
};

struct EvalCase {
    name: String,
    language: String,
    reference: String,
    samples: Vec<f32>,
}

#[derive(Debug, Default, Clone, Copy)]
struct Alignment {
    ref_words: usize,
    subs: usize,
    dels: usize,
    ins: usize,
}

impl Alignment {
    fn errors(&self) -> usize {
        self.subs + self.dels + self.ins
    }

    fn wer_pct(&self) -> f64 {
        if self.ref_words == 0 {
            if self.ins == 0 {
                0.0
            } else {
                100.0
            }
        } else {
            (self.errors() as f64 / self.ref_words as f64) * 100.0
        }
    }

    fn add(&mut self, other: Alignment) {
        self.ref_words += other.ref_words;
        self.subs += other.subs;
        self.dels += other.dels;
        self.ins += other.ins;
    }
}

fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric() || *c == '\'')
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

fn align_words(reference: &str, hypothesis: &str) -> Alignment {
    let r = normalize_words(reference);
    let h = normalize_words(hypothesis);
    let (m, n) = (r.len(), h.len());

    // DP storing (cost, subs, dels, ins)
    let mut dp = vec![vec![(0usize, 0usize, 0usize, 0usize); n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().skip(1) {
        row[0] = (i, 0, i, 0);
    }
    for (j, cell) in dp[0].iter_mut().enumerate().skip(1) {
        *cell = (j, 0, 0, j);
    }
    for i in 1..=m {
        for j in 1..=n {
            let sub_cost = usize::from(r[i - 1] != h[j - 1]);
            let diag = (
                dp[i - 1][j - 1].0 + sub_cost,
                dp[i - 1][j - 1].1 + sub_cost,
                dp[i - 1][j - 1].2,
                dp[i - 1][j - 1].3,
            );
            let del = (
                dp[i - 1][j].0 + 1,
                dp[i - 1][j].1,
                dp[i - 1][j].2 + 1,
                dp[i - 1][j].3,
            );
            let ins = (
                dp[i][j - 1].0 + 1,
                dp[i][j - 1].1,
                dp[i][j - 1].2,
                dp[i][j - 1].3 + 1,
            );
            dp[i][j] = [diag, del, ins].into_iter().min_by_key(|x| x.0).unwrap();
        }
    }
    let (_, subs, dels, ins) = dp[m][n];
    Alignment {
        ref_words: m,
        subs,
        dels,
        ins,
    }
}

fn read_wav_16k(path: &Path) -> anyhow::Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    anyhow::ensure!(
        spec.sample_rate == SAMPLE_RATE as u32,
        "{} has sample rate {}, expected {}",
        path.display(),
        spec.sample_rate,
        SAMPLE_RATE
    );
    let mono: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max))
                .collect::<Result<Vec<_>, _>>()?
        }
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
    };
    if spec.channels == 1 {
        Ok(mono)
    } else {
        Ok(mono.chunks(spec.channels as usize).map(|c| c[0]).collect())
    }
}

fn synthesize_espeak(text: &str, voice: &str) -> anyhow::Result<Vec<f32>> {
    let tmp = std::env::temp_dir().join(format!(
        "speechcore_eval_{}_{}.wav",
        std::process::id(),
        voice.replace('/', "_")
    ));
    let status = Command::new("espeak-ng")
        .args(["-v", voice, "-s", "150", "-w"])
        .arg(&tmp)
        .arg(text)
        .status()?;
    anyhow::ensure!(status.success(), "espeak-ng failed for voice {voice}");
    let mut reader = hound::WavReader::open(&tmp)?;
    let spec = reader.spec();
    let raw: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.0))
        .collect::<Result<Vec<_>, _>>()?;
    let _ = std::fs::remove_file(&tmp);
    Ok(resample_linear(
        &raw,
        spec.sample_rate as usize,
        SAMPLE_RATE,
    ))
}

fn resample_linear(input: &[f32], src_rate: usize, dst_rate: usize) -> Vec<f32> {
    if src_rate == dst_rate || input.is_empty() {
        return input.to_vec();
    }
    let out_len = ((input.len() as u64 * dst_rate as u64) / src_rate as u64) as usize;
    let ratio = src_rate as f64 / dst_rate as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input[idx.min(input.len() - 1)];
        let b = input[(idx + 1).min(input.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

fn room_noise(len: usize, rms: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let scale = rms * 1.5_f32.sqrt();
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32) * (2.0 / ((1u32 << 24) as f32)) - 1.0
    };
    (0..len).map(|_| (next() + next()) * scale).collect()
}

fn scale_audio(samples: &[f32], gain: f32) -> Vec<f32> {
    samples
        .iter()
        .map(|&s| (s * gain).clamp(-1.0, 1.0))
        .collect()
}

fn mix_noise(samples: &[f32], noise_rms: f32, seed: u64) -> Vec<f32> {
    let noise = room_noise(samples.len(), noise_rms, seed);
    samples
        .iter()
        .zip(noise)
        .map(|(&s, n)| (s + n).clamp(-1.0, 1.0))
        .collect()
}

fn build_stress_suite() -> anyhow::Result<Vec<EvalCase>> {
    let clean_text =
        "When the sun comes out we can walk along the river and take the long way home";
    let clean = synthesize_espeak(clean_text, "en")?;

    let part_a_text = "First check the network configuration";
    let part_b_text = "then restart the background service";
    let part_a = synthesize_espeak(part_a_text, "en")?;
    let part_b = synthesize_espeak(part_b_text, "en")?;

    let mut cases = Vec::new();

    // 1. Clean baseline
    cases.push(EvalCase {
        name: "clean".into(),
        language: "en".into(),
        reference: clean_text.into(),
        samples: clean.clone(),
    });

    // 2. Very quiet short utterance (0.02x gain — tests VAD silent-skip & onset EMA lag)
    let mut quiet_short = room_noise(SAMPLE_RATE / 2, 0.001, 0x1111);
    quiet_short.extend(scale_audio(&part_a, 0.02));
    quiet_short.extend(room_noise(SAMPLE_RATE / 2, 0.001, 0x2222));
    cases.push(EvalCase {
        name: "quiet_short".into(),
        language: "en".into(),
        reference: part_a_text.into(),
        samples: mix_noise(&quiet_short, 0.001, 0x3333),
    });

    // 3. Soft opening clause + 0.9s pause + loud second clause (tests LEAD_KEEP crop)
    let mut quiet_lead = room_noise(SAMPLE_RATE / 2, 0.001, 0x4444);
    quiet_lead.extend(scale_audio(&part_a, 0.02));
    quiet_lead.extend(room_noise(
        (SAMPLE_RATE as f32 * 0.9) as usize,
        0.001,
        0x5555,
    ));
    quiet_lead.extend(&part_b);
    quiet_lead.extend(room_noise(SAMPLE_RATE / 2, 0.001, 0x6666));
    cases.push(EvalCase {
        name: "quiet_lead_clause".into(),
        language: "en".into(),
        reference: format!("{part_a_text} {part_b_text}"),
        samples: quiet_lead,
    });

    // 4. Loud opening clause + 1.4s pause + soft trailing clause (tests TAIL_KEEP crop & Stop preview reuse)
    let mut quiet_tail = room_noise(SAMPLE_RATE / 4, 0.001, 0x7777);
    quiet_tail.extend(&part_a);
    quiet_tail.extend(room_noise(
        (SAMPLE_RATE as f32 * 1.4) as usize,
        0.001,
        0x8888,
    ));
    quiet_tail.extend(scale_audio(&part_b, 0.02));
    quiet_tail.extend(room_noise(SAMPLE_RATE / 4, 0.001, 0x9999));
    cases.push(EvalCase {
        name: "quiet_tail_clause".into(),
        language: "en".into(),
        reference: format!("{part_a_text} {part_b_text}"),
        samples: quiet_tail,
    });

    // 5. Mid-utterance 2.5s pause under 30s (tests Whisper single_segment truncation)
    let mut mid_pause = room_noise(SAMPLE_RATE / 4, 0.002, 0xAAAA);
    mid_pause.extend(&part_a);
    mid_pause.extend(room_noise(
        (SAMPLE_RATE as f32 * 2.5) as usize,
        0.002,
        0xBBBB,
    ));
    mid_pause.extend(&part_b);
    mid_pause.extend(room_noise(SAMPLE_RATE / 4, 0.002, 0xCCCC));
    cases.push(EvalCase {
        name: "mid_pause_2.5s".into(),
        language: "en".into(),
        reference: format!("{part_a_text} {part_b_text}"),
        samples: mid_pause,
    });

    // 6. Speech in realistic room-tone noise floor (-38 dBFS)
    cases.push(EvalCase {
        name: "room_noise".into(),
        language: "en".into(),
        reference: clean_text.into(),
        samples: mix_noise(&clean, 0.012, 0xDDDD),
    });

    // 7. Pure room-tone silence (3.0s — checks for silence hallucinations)
    cases.push(EvalCase {
        name: "pure_silence".into(),
        language: "en".into(),
        reference: String::new(),
        samples: room_noise(SAMPLE_RATE * 3, 0.003, 0xEEEE),
    });

    Ok(cases)
}

fn load_manifest(path: &Path) -> anyhow::Result<Vec<EvalCase>> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let content = std::fs::read_to_string(path)?;
    let mut cases = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)?;
        let audio_rel = v["audio_filepath"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("line {}: missing audio_filepath", idx + 1))?;
        let text = v["text"].as_str().unwrap_or("").to_string();
        let lang = v["language"].as_str().unwrap_or("en").to_string();
        let audio_path = if Path::new(audio_rel).is_absolute() {
            PathBuf::from(audio_rel)
        } else {
            dir.join(audio_rel)
        };
        let samples = read_wav_16k(&audio_path)?;
        cases.push(EvalCase {
            name: format!("clip_{:03}", idx + 1),
            language: lang,
            reference: text,
            samples,
        });
    }
    Ok(cases)
}

fn parse_backend_spec(spec: &str) -> anyhow::Result<(BackendType, String)> {
    let (kind, model) = match spec.split_once(':') {
        Some((k, m)) => (k, m.to_string()),
        None => (spec, String::new()),
    };
    let (backend, default_model) = match kind.to_ascii_lowercase().as_str() {
        "tiny_asr" | "tinyasr" => (BackendType::TinyAsr, "en-ru-uk"),
        "granite" => (BackendType::Granite, "granite-speech-5.0-470m-turboctc"),
        "parakeet" => (BackendType::Parakeet, "parakeet-tdt-0.6b-v3"),
        "moonshine" => (BackendType::Moonshine, "streaming-small"),
        "nemotron" => (BackendType::Nemotron, "nemotron-3.5-asr-streaming-0.6b"),
        "whisper_cpp" | "whisper" => (BackendType::WhisperCpp, "large-v3-turbo"),
        "ctranslate2" | "ct2" => (BackendType::CTranslate2, "small.en"),
        other => anyhow::bail!("unknown backend: {other}"),
    };
    let model = if model.is_empty() {
        default_model.to_string()
    } else {
        model
    };
    Ok((backend, model))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut backends: Vec<(BackendType, String)> = Vec::new();
    let mut manifest: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut live_preview = false;
    let mut gpu = false;
    let mut threads = num_cpus::get().min(4);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" => {
                let spec = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--backend requires a value"))?;
                backends.push(parse_backend_spec(&spec)?);
            }
            "--manifest" => {
                manifest =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        anyhow::anyhow!("--manifest requires a path")
                    })?));
            }
            "--out" => {
                out_path = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--out requires a path"))?,
                ));
            }
            "--live-preview" => live_preview = true,
            "--gpu" => gpu = true,
            "--threads" => {
                threads = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--threads requires a number"))?
                    .parse()?;
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
    }

    if backends.is_empty() {
        #[cfg(feature = "backend-tinyasr")]
        backends.push((BackendType::TinyAsr, "en-ru-uk".into()));
        #[cfg(feature = "backend-granite")]
        backends.push((
            BackendType::Granite,
            "granite-speech-5.0-470m-turboctc".into(),
        ));
        #[cfg(feature = "backend-parakeet")]
        backends.push((BackendType::Parakeet, "parakeet-tdt-0.6b-v3".into()));
        #[cfg(feature = "backend-moonshine")]
        backends.push((BackendType::Moonshine, "streaming-small".into()));
    }
    anyhow::ensure!(!backends.is_empty(), "pass at least one --backend");

    let cases = match manifest {
        Some(ref path) => load_manifest(path)?,
        None => build_stress_suite()?,
    };

    let silero_path = speechcore::model_cache_dir()?.join("silero_vad.onnx");
    anyhow::ensure!(
        silero_path.exists(),
        "Silero VAD missing at {}",
        silero_path.display()
    );

    let mut report = String::new();
    let _ = writeln!(
        report,
        "# Speechcore Pipeline A/B Report (live_preview={live_preview}, threads={threads}, gpu={gpu})\n"
    );
    let _ = writeln!(
        report,
        "Compares **A (legacy global policy)** vs **B (per-backend adaptive policy)** through the full manual pipeline (`SileroVad` + 320 ms parts + `ManualAssembly` + `post_processor`).\n"
    );

    for (backend_type, model_name) in backends {
        let mut cfg = SpeechConfig::default();
        cfg.general_config.model = model_name.clone();
        cfg.backend_config = BackendConfig {
            backend: backend_type,
            threads,
            gpu_enabled: gpu,
            quantization_level: speechcore::effective_quantization(
                backend_type,
                &model_name,
                QuantizationLevel::Medium,
                gpu,
            ),
        };
        cfg.manual_mode_config.live_preview = live_preview;

        let model_path = resolve_model_path(
            &model_name,
            backend_type,
            &cfg.backend_config.quantization_level,
        )
        .await?;
        let backend =
            Arc::new(create_backend(backend_type, model_path, &cfg.backend_config).await?);
        let adaptive_policy = backend.capabilities().manual_audio_policy;

        let mut vad = SileroVad::new(
            (
                VadConfigSerde::default(),
                cfg.realtime_mode_config.clone(),
                cfg.audio_processor_config.buffer_size,
                SAMPLE_RATE,
            )
                .into(),
            &silero_path,
        )?;

        let _ = writeln!(report, "## {backend_type} / `{model_name}`\n");
        let _ = writeln!(
            report,
            "Adaptive policy: `trim_silence={}`, `skip_silent_chunks={}`, `tail_pad={:?}`, `strict_preview_reuse={}`\n",
            adaptive_policy.trim_silence,
            adaptive_policy.skip_silent_chunks,
            adaptive_policy.tail_pad,
            adaptive_policy.strict_preview_reuse
        );
        let _ = writeln!(
            report,
            "| Case | VAD s | A WER% (del/ins) | B WER% (del/ins) | Stop ms A→B | A text | B text |"
        );
        let _ = writeln!(report, "|---|---:|---:|---:|---:|---|---|");

        let mut tot_a = Alignment::default();
        let mut tot_b = Alignment::default();
        let mut stop_a_ms = 0.0f64;
        let mut stop_b_ms = 0.0f64;

        for case in &cases {
            let res_a = replay_manual_session(
                Arc::clone(&backend),
                &mut vad,
                &case.samples,
                SAMPLE_RATE,
                &case.language,
                &cfg,
                Some(ManualAudioPolicy::legacy_global()),
            );
            let res_b = replay_manual_session(
                Arc::clone(&backend),
                &mut vad,
                &case.samples,
                SAMPLE_RATE,
                &case.language,
                &cfg,
                None,
            );

            let al_a = align_words(&case.reference, &res_a.text);
            let al_b = align_words(&case.reference, &res_b.text);
            tot_a.add(al_a);
            tot_b.add(al_b);
            stop_a_ms += res_a.stop_latency_secs as f64 * 1000.0;
            stop_b_ms += res_b.stop_latency_secs as f64 * 1000.0;

            let vad_secs: f64 = res_b
                .record
                .as_ref()
                .and_then(|r| r.speech.as_ref())
                .map(|ranges| ranges.iter().map(|(s, e)| e - s).sum())
                .unwrap_or(0.0);

            let _ = writeln!(
                report,
                "| `{}` | {:.2} | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {:.0} → {:.0} | {} | {} |",
                case.name,
                vad_secs,
                al_a.wer_pct(),
                al_a.dels,
                al_a.ins,
                al_b.wer_pct(),
                al_b.dels,
                al_b.ins,
                res_a.stop_latency_secs * 1000.0,
                res_b.stop_latency_secs * 1000.0,
                res_a.text.replace('|', "\\|"),
                res_b.text.replace('|', "\\|"),
            );
        }

        let n = cases.len().max(1) as f64;
        let _ = writeln!(
            report,
            "| **TOTAL** | | **{:.1}% ({}/{})** | **{:.1}% ({}/{})** | **{:.0} → {:.0} avg** | | |\n",
            tot_a.wer_pct(),
            tot_a.dels,
            tot_a.ins,
            tot_b.wer_pct(),
            tot_b.dels,
            tot_b.ins,
            stop_a_ms / n,
            stop_b_ms / n,
        );
    }

    print!("{report}");
    if let Some(path) = out_path {
        std::fs::write(&path, &report)?;
        eprintln!("Wrote A/B report to {}", path.display());
    }
    Ok(())
}
