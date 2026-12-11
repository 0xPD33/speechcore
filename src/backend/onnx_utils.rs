use anyhow::Result;
use ndarray::{ArrayD, IxDyn};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::path::Path;
use std::sync::OnceLock;

static ORT_ENV: OnceLock<anyhow::Result<Environment>> = OnceLock::new();

/// Execution provider preference for ONNX sessions
#[derive(Debug, Clone, Default)]
pub enum ExecutionProviderPreference {
    /// Use CPU only
    #[default]
    CpuOnly,
    /// Prefer GPU (CUDA), fall back to CPU if unavailable
    PreferGpu,
}

#[derive(Debug, Clone)]
pub struct OnnxSessionOptions {
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub execution_provider: ExecutionProviderPreference,
}

impl Default for OnnxSessionOptions {
    fn default() -> Self {
        Self {
            intra_threads: 1,
            inter_threads: 1,
            execution_provider: ExecutionProviderPreference::CpuOnly,
        }
    }
}

pub fn init_ort_environment() -> Result<()> {
    get_ort_environment().map(|_| ())
}

pub fn get_ort_environment() -> Result<&'static Environment> {
    let init_result = ORT_ENV.get_or_init(|| ort::init().build().map_err(|e| e.into()));
    init_result
        .as_ref()
        .map_err(|e| anyhow::anyhow!(e.to_string()))
}

pub fn load_session(path: impl AsRef<Path>, options: &OnnxSessionOptions) -> Result<Session> {
    let env = get_ort_environment()?;
    let ort_err = |e: ort::Error<ort::session::builder::SessionBuilder>| anyhow::anyhow!("{e}");

    let builder = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(ort_err)?
        .with_intra_threads(options.intra_threads)
        .map_err(ort_err)?
        .with_inter_threads(options.inter_threads)
        .map_err(ort_err)?
        .with_intra_op_spinning(false)
        .map_err(ort_err)?;

    // Configure GPU execution providers when requested and compiled in; ORT falls
    // back to CPU automatically if a provider is unavailable at runtime.
    let mut builder = if matches!(
        options.execution_provider,
        ExecutionProviderPreference::PreferGpu
    ) {
        #[allow(unused_mut)]
        let mut providers: Vec<ort::ep::ExecutionProviderDispatch> = Vec::new();
        #[cfg(feature = "ort-tensorrt")]
        providers.push(ort::ep::TensorRT::default().build());
        #[cfg(feature = "ort-cuda")]
        providers.push(ort::ep::CUDA::default().build());
        #[cfg(feature = "ort-rocm")]
        providers.push(ort::ep::ROCm::default().build());
        #[cfg(feature = "ort-coreml")]
        providers.push(ort::ep::CoreML::default().build());
        #[cfg(feature = "ort-directml")]
        providers.push(ort::ep::DirectML::default().build());

        if !providers.is_empty() {
            tracing::info!(
                "ONNX session configured with {} GPU execution provider(s)",
                providers.len()
            );
            builder
                .with_execution_providers(providers)
                .map_err(ort_err)?
        } else {
            builder
        }
    } else {
        builder
    };

    let session = builder.commit_from_file(path)?;
    Ok(session)
}

pub fn tensor_f32_from_slice(shape: &[usize], data: &[f32]) -> Result<Tensor<f32>> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), data.to_vec())?;
    Ok(Tensor::from_array(array)?)
}
