use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{DynValue, Tensor, TensorRef};
use std::collections::VecDeque;
use std::path::Path;
use std::time::Duration;

/// Samples of the previous frame that Silero v5 reads before each frame, at 16 kHz.
const CONTEXT_SAMPLES: usize = 64;

/// Voice Activity Detection states
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadState {
    Silence,
    PossibleSpeech,
    Speech,
    PossibleSilence,
}

/// Audio segment containing speech
#[derive(Debug, Clone)]
pub struct AudioSegment {
    pub samples: Vec<f32>,
    pub start_time: f64,
    pub end_time: f64,
    pub sample_rate: usize,
    /// Session ID to track which session this segment belongs to
    /// Realtime mode uses Some("realtime"), manual mode uses session ID
    pub session_id: Option<String>,
    /// Explicit flag indicating if this is a manual transcription segment
    /// Replaces duration-based heuristic (>5s) for better accuracy
    pub is_manual: bool,
    /// Manual only: sent while recording, so more audio of the session follows.
    /// The segment without this flag ends the session.
    pub partial: bool,
    /// Manual only: where the live VAD heard speech, as sample ranges in
    /// `samples`. `None` when the VAD did not run.
    pub speech: Option<Vec<std::ops::Range<usize>>>,
}

/// Configuration for Voice Activity Detection
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Probability threshold for speech detection (0.0-1.0)
    pub threshold: f32,
    /// Size of audio frames in samples
    pub frame_size: usize,
    /// Audio sample rate in Hz (8000 or 16000)
    pub sample_rate: usize,
    /// Number of frames before confirming speech
    pub hangbefore_frames: usize,
    /// Number of frames after speech before silence
    pub hangover_frames: usize,
    /// Number of samples to advance between frames
    pub hop_samples: usize,
    /// Maximum buffer size in samples
    pub max_buffer_duration: usize,
    /// Maximum number of segments to process at once
    pub max_segment_count: usize,
    /// Number of non-speech frames to tolerate in PossibleSpeech before giving up
    pub silence_tolerance_frames: usize,
    /// Lower threshold for speech continuation (hysteresis)
    pub speech_end_threshold: f32,
    /// Exponential moving average smoothing factor (0.0-1.0, higher = more smoothing)
    pub speech_prob_smoothing: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.2,
            frame_size: 512,      // 32ms window at 16kHz
            sample_rate: 16000,   // 16kHz (supported by Silero VAD)
            hangbefore_frames: 1, // ~32ms before confirming speech (noise robustness)
            hangover_frames: 6,   // ~192ms after speech before silence
            // Silero v5 is a stateful recurrent model and MUST be fed contiguous,
            // non-overlapping 512-sample frames; a smaller hop re-feeds overlapping
            // audio and corrupts the recurrent state (probabilities collapse).
            hop_samples: 512,            // 32ms non-overlapping frame
            max_buffer_duration: 480000, // 30 seconds at 16kHz
            max_segment_count: 20,       // Maximum segments to keep in memory
            silence_tolerance_frames: 2, // ~64ms tolerance in PossibleSpeech (@32ms frames)
            speech_end_threshold: 0.15,  // Lower threshold for speech continuation (hysteresis)
            speech_prob_smoothing: 0.3,  // EMA smoothing factor (production standard)
        }
    }
}

/// Represents the sample rate for the Silero VAD model
#[derive(Debug, Clone, Copy)]
pub enum SampleRate {
    EightkHz,
    SixteenkHz,
}

impl From<SampleRate> for i64 {
    fn from(value: SampleRate) -> Self {
        match value {
            SampleRate::EightkHz => 8000,
            SampleRate::SixteenkHz => 16000,
        }
    }
}

impl From<SampleRate> for usize {
    fn from(value: SampleRate) -> Self {
        match value {
            SampleRate::EightkHz => 8000,
            SampleRate::SixteenkHz => 16000,
        }
    }
}

impl From<usize> for SampleRate {
    fn from(value: usize) -> Self {
        match value {
            8000 => SampleRate::EightkHz,
            _ => SampleRate::SixteenkHz,
        }
    }
}

#[derive(Debug)]
pub struct SileroVad {
    session: Session,
    sample_rate: Tensor<i64>,
    state: DynValue,
    config: VadConfig,
    buffer: VecDeque<f32>,
    speeches: Vec<AudioSegment>,
    current_state: VadState,
    frames_in_state: usize,
    silence_frames: usize,
    current_time: f64,
    time_offset: f64,
    speech_start_time: Option<f64>,
    smoothed_prob: f32,
    sample_buffer: Vec<f32>,
    /// The last `CONTEXT_SAMPLES` of the previous frame.
    context: [f32; CONTEXT_SAMPLES],
    frame_buffer: Vec<f32>,
    sample_rate_f64: f64,
    frame_counter: usize,
    buffer_check_interval: usize,
    samples_since_trim: usize,
    trim_threshold: usize,
}

impl SileroVad {
    pub fn new(config: VadConfig, model_path: impl AsRef<Path>) -> Result<Self, ort::Error> {
        let sample_rate: SampleRate = config.sample_rate.into();
        let frame_size = config.frame_size;

        // Create ONNX session with optimized settings and limited threading
        let env = crate::backend::onnx_utils::get_ort_environment()
            .map_err(|e| ort::Error::new(e.to_string()))?;
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(1)? // Single thread for individual operations
            .with_inter_threads(1)? // Single thread for operator parallelism
            .with_intra_op_spinning(false)?
            .commit_from_file(model_path)?;

        // Initialize model state tensors once for zero-copy reuse across frames
        let state = Tensor::from_array(([2usize, 1, 128], vec![0.0f32; 2 * 128]))?.into_dyn();
        let sample_rate_tensor = Tensor::from_array(([1usize], vec![i64::from(sample_rate)]))?;
        let frame_buffer = vec![0.0f32; CONTEXT_SAMPLES + frame_size];

        // Precompute derived values
        let sample_rate_f64 = config.sample_rate as f64;
        let max_segment_count = config.max_segment_count;

        let buffer_check_interval = 30; // Check buffer every 30 frames
        let trim_threshold = frame_size * 60; // Check for trim after ~60 frames of data

        // Allocate sample_buffer lazily so manual mode avoids reserving 1.92 MB
        let buffer = VecDeque::with_capacity(frame_size * 2);
        let speeches = Vec::with_capacity(max_segment_count);
        let sample_buffer = Vec::new();

        Ok(Self {
            session,
            sample_rate: sample_rate_tensor,
            state,
            config,
            buffer,
            speeches,
            current_state: VadState::Silence,
            frames_in_state: 0,
            silence_frames: 0,
            current_time: 0.0,
            time_offset: 0.0,
            speech_start_time: None,
            smoothed_prob: 0.0,
            sample_buffer,
            context: [0.0; CONTEXT_SAMPLES],
            frame_buffer,
            sample_rate_f64,
            frame_counter: 0,
            buffer_check_interval,
            samples_since_trim: 0,
            trim_threshold,
        })
    }

    /// Reset the model state
    pub fn reset(&mut self) {
        if let Ok(state) = Tensor::from_array(([2usize, 1, 128], vec![0.0f32; 2 * 128])) {
            self.state = state.into_dyn();
        }
        self.buffer.clear();
        self.speeches.clear();
        self.current_state = VadState::Silence;
        self.frames_in_state = 0;
        self.silence_frames = 0;
        self.current_time = 0.0;
        self.time_offset = 0.0;
        self.speech_start_time = None;
        self.smoothed_prob = 0.0;
        self.sample_buffer.clear();
        self.context = [0.0; CONTEXT_SAMPLES];
        self.frame_counter = 0;
        self.samples_since_trim = 0;
        tracing::info!("SileroVad state has been reset");
    }

    /// Calculate speech probability for an audio frame
    fn calc_speech_prob(&mut self, audio_frame: &[f32]) -> Result<f32, ort::Error> {
        // Silero v5 reads each 512-sample frame after the last 64 samples of the
        // frame before, as the upstream wrapper feeds it. Without them the
        // probabilities come out too low.
        let frame_len = audio_frame.len().min(self.config.frame_size);
        let input_len = CONTEXT_SAMPLES + frame_len;
        self.frame_buffer[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        self.frame_buffer[CONTEXT_SAMPLES..input_len].copy_from_slice(&audio_frame[..frame_len]);
        self.context
            .copy_from_slice(&self.frame_buffer[input_len - CONTEXT_SAMPLES..input_len]);

        let frame_tensor =
            TensorRef::from_array_view(([1usize, input_len], &self.frame_buffer[..input_len]))?;

        // Run inference with NAMED inputs (positional binding proved unreliable
        // here and left Silero returning a frozen ~0 probability on real speech).
        let mut res = self.session.run(ort::inputs! {
            "input" => frame_tensor,
            "state" => &self.state,
            "sr" => &self.sample_rate,
        })?;

        let prob = res["output"].try_extract_tensor::<f32>()?.1[0];
        self.state = res
            .remove("stateN")
            .ok_or_else(|| ort::Error::new("Missing Silero VAD stateN output"))?;
        Ok(prob)
    }

    /// Runs one frame through the model and the state machine.
    fn classify(&mut self, frame: &[f32]) -> Result<(), ort::Error> {
        let raw_prob = self.calc_speech_prob(frame)?;

        // Apply exponential moving average smoothing (production standard),
        // but prime on speech onset so short/soft words are not damped below
        // threshold by prior silence.
        let alpha = self.config.speech_prob_smoothing;
        self.smoothed_prob = alpha * raw_prob + (1.0 - alpha) * self.smoothed_prob;
        if self.current_state == VadState::Silence && raw_prob > self.config.threshold {
            self.smoothed_prob = self.smoothed_prob.max(raw_prob);
        }

        // Asymmetric smoothing: use raw probability for fast onset detection,
        // smoothed probability for noise-robust continuation
        self.update_vad_state(raw_prob, self.smoothed_prob);
        Ok(())
    }

    /// Runs the VAD over a live stream without keeping its audio. Returns for
    /// each 512-sample frame whether it holds speech. Leftover samples wait for
    /// the next call, so frame `n` always covers samples `512 n..512 (n + 1)`.
    pub fn speech_frames(&mut self, samples: &[f32]) -> Result<Vec<bool>, ort::Error> {
        let frame_size = self.config.frame_size;
        self.buffer.extend(samples);
        let mut frames = Vec::with_capacity(self.buffer.len() / frame_size);
        let mut frame = Vec::with_capacity(frame_size);
        while self.buffer.len() >= frame_size {
            frame.clear();
            frame.extend(self.buffer.drain(..frame_size));
            self.classify(&frame)?;
            self.current_time += frame_size as f64 / self.sample_rate_f64;
            frames.push(self.is_speaking());
        }
        Ok(frames)
    }

    /// Process a frame of audio samples and update VAD state
    pub fn process_frame(&mut self, frame: &[f32], hop_len: usize) -> Result<VadState, ort::Error> {
        self.classify(frame)?;

        let effective_hop = if self.sample_buffer.is_empty() {
            frame.len()
        } else {
            hop_len.min(frame.len())
        };

        // Update current time using hop advancement
        let time_increment = effective_hop as f64 / self.sample_rate_f64;
        self.current_time += time_increment;

        // Add only the newly observed samples to the buffer to avoid duplication
        let start_idx = frame.len().saturating_sub(effective_hop);
        self.sample_buffer.extend_from_slice(&frame[start_idx..]);

        // Track number of samples added since last trim
        self.samples_since_trim += effective_hop;

        // Only check buffer size every N frames
        self.frame_counter += 1;
        if self.frame_counter >= self.buffer_check_interval {
            self.frame_counter = 0;
            self.trim_buffer_if_needed();
        }

        Ok(self.current_state)
    }

    /// Trim the buffer if it exceeds the maximum size
    fn trim_buffer_if_needed(&mut self) {
        if self.sample_buffer.len() <= self.config.max_buffer_duration {
            return;
        }

        // Calculate trim parameters
        let excess = self.sample_buffer.len() - self.config.max_buffer_duration;

        // Avoid flushing tiny slivers of audio (which produce blank transcripts)
        // We only trim once we have a meaningful slice so the transcription backend
        // continues to receive context-rich chunks instead of 10ms fragments.
        let min_trim_samples = self.min_trim_samples();
        let trim_samples = excess.max(min_trim_samples).min(self.sample_buffer.len());

        let time_trimmed = trim_samples as f64 / self.sample_rate_f64;
        let new_time_offset = self.time_offset + time_trimmed;

        // This function does the actual trimming work, reused for both trim cases
        self.trim_buffer(trim_samples, new_time_offset);

        // Reset trim accounting so proactive trimming logic has fresh baseline
        self.samples_since_trim = 0;
    }

    /// Trim buffer by specified number of samples, updating time offset
    fn trim_buffer(&mut self, trim_samples: usize, new_time_offset: f64) {
        if trim_samples == 0 {
            return;
        }

        // Update time_offset BEFORE extracting segment so calculations are correct
        let _old_time_offset = self.time_offset;
        self.time_offset = new_time_offset;

        if let Some(start_time) = self.speech_start_time {
            if start_time < new_time_offset {
                // Create a segment for the part being trimmed
                let segment = AudioSegment {
                    samples: self.extract_speech_segment(start_time, new_time_offset),
                    start_time,
                    end_time: new_time_offset,
                    sample_rate: self.config.sample_rate,
                    session_id: None, // Will be set by AudioProcessor
                    is_manual: false, // VAD-generated segments are always realtime
                    partial: false,
                    speech: None,
                };

                if !segment.samples.is_empty() {
                    self.speeches.push(segment);

                    if self.speeches.len() > self.config.max_segment_count {
                        self.speeches.remove(0);
                    }
                }

                self.speech_start_time = Some(new_time_offset);
            }
        }

        // Use drain for efficiency
        self.sample_buffer.drain(0..trim_samples);
    }

    /// Update the VAD state based on speech probability
    ///
    /// Asymmetric smoothing: raw_prob for fast onset detection, smoothed_prob for noise robustness
    fn update_vad_state(&mut self, raw_prob: f32, smoothed_prob: f32) {
        // Cache config values to reduce field accesses (hot path optimization)
        let threshold = self.config.threshold;
        let speech_end_threshold = self.config.speech_end_threshold;
        let hangbefore_frames = self.config.hangbefore_frames;
        let hangover_frames = self.config.hangover_frames;
        let silence_tolerance_frames = self.config.silence_tolerance_frames;

        // Asymmetric smoothing strategy:
        // - Silence → PossibleSpeech: Use raw_prob for fast onset detection
        // - All other states: Use smoothed_prob for noise robustness
        let detection_prob = if self.current_state == VadState::Silence {
            raw_prob // Fast onset detection
        } else {
            smoothed_prob // Noise-robust continuation
        };

        // Dual-threshold logic for hysteresis:
        // - is_starting_speech: Use higher threshold (0.2) to detect initial speech
        // - is_continuing_speech: Use lower threshold (0.15) to maintain ongoing speech
        let is_starting_speech = detection_prob > threshold;
        let is_continuing_speech = detection_prob > speech_end_threshold;

        match self.current_state {
            VadState::Silence => {
                // Entering speech requires exceeding the higher threshold
                if is_starting_speech {
                    self.current_state = VadState::PossibleSpeech;
                    self.frames_in_state = 1;
                }
            }
            VadState::PossibleSpeech => {
                // Confirming speech requires consistently exceeding the higher threshold
                if is_starting_speech {
                    self.frames_in_state += 1;
                    self.silence_frames = 0;

                    if self.frames_in_state >= hangbefore_frames {
                        // Optimize: Only compute lookback time once we confirm speech
                        // Cache frequently used values to reduce field access
                        let hop = self.config.hop_samples.max(1);
                        let frame_samples = self.config.frame_size;

                        // Calculate time offset for hangbefore frames
                        let lookback_samples = if hangbefore_frames == 0 {
                            0
                        } else {
                            frame_samples + (hangbefore_frames - 1) * hop
                        };
                        let lookback_time = lookback_samples as f64 / self.sample_rate_f64;

                        // Set speech start time, accounting for the hangbefore frames
                        self.speech_start_time = Some((self.current_time - lookback_time).max(0.0));
                        self.current_state = VadState::Speech;
                        self.frames_in_state = 0;
                    }
                } else if is_continuing_speech {
                    // In the "dead zone" (between end and start thresholds)
                    // Reset silence counter but don't advance speech confirmation
                    self.silence_frames = 0;
                } else {
                    // Below continuation threshold - count as silence
                    self.silence_frames += 1;

                    if self.silence_frames >= silence_tolerance_frames {
                        self.current_state = VadState::Silence;
                        self.frames_in_state = 0;
                        self.silence_frames = 0;
                    }
                }
            }
            VadState::Speech => {
                // Use lower threshold to decide when to potentially end speech
                if !is_continuing_speech {
                    self.current_state = VadState::PossibleSilence;
                    self.frames_in_state = 1;
                }
            }
            VadState::PossibleSilence => {
                // Use lower threshold for all decisions in this state
                if !is_continuing_speech {
                    self.frames_in_state += 1;
                    if self.frames_in_state >= hangover_frames {
                        self.current_state = VadState::Silence;
                        self.frames_in_state = 0;

                        // Finalize the speech segment if we have one
                        self.finalize_speech_segment();
                    }
                } else {
                    // Back above continuation threshold - return to speech
                    self.current_state = VadState::Speech;
                    self.frames_in_state = 0;
                }
            }
        }
    }

    /// Finalize a speech segment when transitioning to silence
    fn finalize_speech_segment(&mut self) {
        if let Some(start_time) = self.speech_start_time.take() {
            let segment = AudioSegment {
                samples: self.extract_speech_segment(start_time, self.current_time),
                start_time,
                end_time: self.current_time,
                sample_rate: self.config.sample_rate,
                session_id: None, // Will be set by AudioProcessor
                is_manual: false, // VAD-generated segments are always realtime
                partial: false,
                speech: None,
            };

            if !segment.samples.is_empty() {
                // Add the segment and cap the total number
                self.speeches.push(segment);
                if self.speeches.len() > self.config.max_segment_count {
                    self.speeches.remove(0);
                }
            }
        }
    }

    /// Extract speech segment from the sample history
    fn extract_speech_segment(&mut self, start_time: f64, end_time: f64) -> Vec<f32> {
        // Precompute constants once
        let context_duration = 0.1; // 100ms pre-roll buffer (industry standard)
        let _context_samples = (context_duration * self.sample_rate_f64) as usize;

        // Adjust times for the current buffer window - doing calculations only once
        // Use asymmetric padding: add context before speech (for onset detection),
        // but not after (hangover_frames already provides adequate tail buffer)
        let adjusted_start = (start_time - self.time_offset - context_duration).max(0.0);
        let adjusted_end = (end_time - self.time_offset).max(0.0);

        // Convert to sample indices within buffer bounds, with context window
        // Cache the sample rate conversion to avoid repeated multiplication
        let sample_idx_converter = |time: f64| -> usize { (time * self.sample_rate_f64) as usize };

        let start_idx = sample_idx_converter(adjusted_start).min(self.sample_buffer.len());

        let end_idx = sample_idx_converter(adjusted_end).min(self.sample_buffer.len());

        // Check for valid indices
        if start_idx >= end_idx || start_idx >= self.sample_buffer.len() {
            return Vec::new();
        }

        // Get a slice of the buffer and convert to Vec directly
        self.sample_buffer[start_idx..end_idx].to_vec()
    }

    /// Minimum number of samples to remove when the buffer grows too large
    fn min_trim_samples(&self) -> usize {
        let max_buffer = self.config.max_buffer_duration.max(1);
        let sample_rate = self.config.sample_rate.max(1);
        let frame_size = self.config.frame_size.max(1);

        // Target roughly one-sixth of the buffer (≈5s for 30s history)
        // This mirrors human phrase cadence and keeps the language model happy.
        let fraction = (max_buffer / 6).max(frame_size);
        let half_second = (sample_rate / 2).max(frame_size);

        fraction.max(half_second).min(max_buffer).max(1)
    }

    /// Process a batch of audio samples
    pub fn process_audio(&mut self, samples: &[f32]) -> Result<Vec<AudioSegment>, ort::Error> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }

        // Pre-allocate frame vector once and reuse it
        let frame_size = self.config.frame_size;
        let hop_samples = self.config.hop_samples.max(1);
        let mut frame = Vec::with_capacity(frame_size);

        // Add the new samples to our buffer
        self.buffer.extend(samples);

        // Process as many full frames as we can using a sliding window
        while self.buffer.len() >= frame_size {
            frame.clear();

            frame.extend(self.buffer.iter().take(frame_size).copied());

            // Process this frame; advance time by hop size while keeping overlap
            let hop = hop_samples.min(frame.len());
            self.process_frame(&frame, hop)?;

            let drain = hop.min(self.buffer.len());
            self.buffer.drain(0..drain);
        }

        // Leftover samples wait for the next call: Silero needs contiguous frames.

        // Only check for proactive trimming when we've added enough
        // new samples to potentially require it
        if self.samples_since_trim >= self.trim_threshold {
            self.samples_since_trim = 0;

            // Proactively trim sample buffer to prevent excessive memory growth
            let max_buffer = self.config.max_buffer_duration;
            let current_size = self.sample_buffer.len();

            // If buffer exceeds 75% of max, trim it to 50% for headroom
            if current_size > max_buffer * 3 / 4 {
                let target_size = max_buffer / 2;
                let excess = current_size - target_size;

                // Calculate time offset change
                let time_trimmed = excess as f64 / self.sample_rate_f64;
                let new_time_offset = self.time_offset + time_trimmed;

                // Use the common trim function
                self.trim_buffer(excess, new_time_offset);
            }
        }

        // If we have any speeches, return them and clear our buffer
        if self.speeches.is_empty() {
            Ok(Vec::new())
        } else {
            let speeches = std::mem::take(&mut self.speeches);
            Ok(speeches)
        }
    }

    /// Get current VAD state
    #[inline]
    pub fn get_state(&self) -> VadState {
        self.current_state
    }

    /// Check if currently in speech state (including hangover / PossibleSilence
    /// so brief dips inside words do not shatter speech ranges or drop trailing syllables).
    #[inline]
    pub fn is_speaking(&self) -> bool {
        matches!(
            self.current_state,
            VadState::Speech | VadState::PossibleSpeech | VadState::PossibleSilence
        )
    }

    /// Get duration of current speech if any
    #[inline]
    pub fn get_current_speech_duration(&self) -> Option<Duration> {
        self.speech_start_time.map(|start| {
            let duration_secs = self.current_time - start;
            Duration::from_secs_f64(duration_secs)
        })
    }

    /// Get detected speech segments
    #[inline]
    pub fn get_speeches(&self) -> &[AudioSegment] {
        &self.speeches
    }

    /// Drain detected speech segments
    #[inline]
    pub fn drain_speeches(&mut self) -> Vec<AudioSegment> {
        std::mem::take(&mut self.speeches)
    }

    /// Get current speech segment if active
    pub fn get_current_speech(&mut self) -> Option<AudioSegment> {
        if self.is_speaking() && self.speech_start_time.is_some() {
            let start_time = self.speech_start_time.unwrap();
            Some(AudioSegment {
                samples: self.extract_speech_segment(start_time, self.current_time),
                start_time,
                end_time: self.current_time,
                sample_rate: self.config.sample_rate,
                session_id: None, // Will be set by AudioProcessor
                is_manual: false, // VAD-generated segments are always realtime
                partial: false,
                speech: None,
            })
        } else {
            None
        }
    }
}
