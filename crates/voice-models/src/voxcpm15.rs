//! End-to-end **VoxCPM 1.5** (`44.1 kHz` / `6.25 Hz`) multi-model plugin for `voice-models`.
//!
//! Architecture (100% faithful to `OpenBMB/VoxCPM` 1.5, reusing `voice-hal` primitives):
//! - **Tokenizer**: Pure-Rust SentencePiece-style Llama BPE (`tokenizer.json` embedded in `.qtts`)
//!   + `mask_multichar_chinese_tokens` post-pass + `<|audio_start|>` (`101`).
//! - **Unified `MiniCpmBlock`** (`H=1024, I=4096, 16 heads / 2 kv_heads, head_dim=64`, RMSNorm `1e-5`,
//!   LongRoPE `theta=10000`, SwiGLU, Arm KleidiAI `Q4_0_G32` + NEON `Q8_0_G32`) powering all **48 layers**:
//!   - `base_lm` (24L causal with KV cache)
//!   - `residual_lm` (8L causal with KV cache)
//!   - `feat_encoder` (`VoxCPMLocEnc`, 8L bidirectional, `L = 5`)
//!   - `feat_decoder` (`VoxCPMLocDiT` + `UnifiedCFM` CFG-Zero* Euler solver, 8L bidirectional,
//!     batched `CFG=2` with `m = 2 * 9 = 18` for peak Arm KleidiAI `i8mm SMMLA` throughput!)
//! - **FSQ + Stop Predictor**: `ScalarQuantizationLayer` (`256`, `scale=9`, `round_ties_even`)
//!   and `stop_proj -> SiLU -> stop_head`.
//! - **44.1 kHz Causal `AudioVAE` Decoder**: DAC causal ConvNet (`[7, 7, 6, 3, 2]` = `1764×`,
//!   `patch_size = 4` → `7056` samples/patch @ `44.1 kHz`) using M3 ARM64 NEON FP16-weight
//!   `sgemm_nt_f32_f16`, unit-stride depthwise causal conv1d, NEON `Snake1d`, and exact stateful
//!   causal ring-buffer streaming (0 redundant overlap recomputation, mathematically identical to
//!   full-sequence decode).
//! - **Unified `VoicePipeline`**: Resamples `44.1 kHz -> 24 kHz` via stateful windowed-sinc filter
//!   for the frozen 24 kHz `voice-contract` C-ABI while exposing native `44.1 kHz` synthesis to CLI.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

use voice_contract::{CancelToken, ThermalLevel, TtsError};
#[cfg(test)]
use voice_contract::VoiceInfo;
use voice_hal::{
    ClusterRole, ClusterThreadPool, DeviceProfile, IsaTier, KleidiCpuBackend, RepackCache,
    StaticArena,
};

use voice_nn::{BiasedLinear, CpuBackend, EmbeddingTable, KvCache};
#[cfg(test)]
use voice_nn::{DepthwiseCausalConv1d, LinearWeight};

use voice_runtime::accel::{ExecutionProfile, PerfHint};
use voice_runtime::diagnostics;
use voice_runtime::observation;
use voice_runtime::package::QttsContainer;
use voice_runtime::profile::{Stage, StageTimer};
use voice_runtime::thermal;
use voice_runtime::{VocoderPrecision, INTER_SENTENCE_PAUSE_MS};

pub mod accel;
mod audio_vae;
pub mod audio_vae_encoder;
mod backbone;
mod local_modules;
mod pipeline;
mod scheduler;
mod shared_cache;
#[cfg(test)]
mod tests;
mod tokenizer;
mod voice_cache;

use accel::{
    encode_patches_checked, solve_patches_checked, LmBackboneAccel, LmBackboneSession,
    PatchDiffusionSolver, PatchEncodeInput, PatchEncoder, PatchSolveInput, VoxCpmHtpBundle,
};
pub use audio_vae::{AudioVaeDecoder, AudioVaeStage, AudioVaeStreamState, StreamingResampler};
pub use voice_nn::{LongRopeTable, Snake1dParams};
pub use local_modules::{
    cfg_zero_star_scale, cfm_sway_t_span, fill_deterministic_gaussian, fsq_quantize_inplace,
    sinusoidal_pos_emb, solve_cfm_euler_cfg, MAX_DIFFUSION_STEPS,
};
pub(crate) use local_modules::solve_cfm_euler_cfg_guarded;
pub(crate) use pipeline::batch_alignment_segments;
pub use pipeline::{VoxCpm15Pipeline, VoxCpmLoadStats, VoxCpmModelFactory};
use shared_cache::hash_ref_audio_prefix;
#[cfg(test)]
pub(crate) use shared_cache::{MAX_STYLE_PROMPT_CACHE_ENTRIES, STYLE_PROMPT_KEY_SEP};
pub(crate) use shared_cache::{is_style_prompt_cache_key, prompt_cache_key};
pub use shared_cache::{VoxCpmSharedCache, VoxCpmVoicePrompt};
pub use tokenizer::VoxCpmTokenizer;

#[cfg(test)]
use std::f32::consts::PI;

#[cfg(test)]
use audio_vae::{CausalTransConv1d, FinalAudioConv1d, PointwiseConv1d};
#[cfg(test)]
use backbone::MiniCpmBlock;
use backbone::{MiniCpmBackbone, MiniCpmScratch};
use local_modules::{
    FsqLayer, LocDiTBuffers, RngState, StopPredictor, VoxCpmLocDiT, VoxCpmLocEnc,
};

pub const VOXCPM15_SAMPLE_RATE: u32 = 44_100;
pub const VOXCPM15_AUDIO_START_TOKEN: u32 = 101;
pub const VOXCPM15_AUDIO_END_TOKEN: u32 = 102;
pub const VOXCPM2_REF_AUDIO_START_TOKEN: u32 = 103;
pub const VOXCPM2_REF_AUDIO_END_TOKEN: u32 = 104;
/// Maximum reference audio patches kept in the VoxCPM2 reference-only prefix
/// (`103 + <=30 ref patches + 104` => `<= 32` tokens, aligned with two `m=16` HTP prefill chunks).
pub const VOXCPM2_REF_PREFIX_MAX_PATCHES: usize = 30;
pub const VOXCPM15_DEFAULT_PATCH_SIZE: usize = 4;
pub const VOXCPM15_DEFAULT_FEAT_DIM: usize = 64;
pub const VOXCPM15_DEFAULT_HOP_LENGTH: usize = 1764;
pub const VOXCPM15_DEFAULT_PATCH_SAMPLES: usize =
    VOXCPM15_DEFAULT_PATCH_SIZE * VOXCPM15_DEFAULT_HOP_LENGTH; // 7056 @ 44.1kHz

const DEFAULT_RMS_EPS: f32 = 1e-5;
const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const RESUNIT_DILATIONS: [usize; 3] = [1, 3, 9];
const PREFILL_CHUNK: usize = 32;
const VOCODER_JOB_QUEUE_CAPACITY: usize = 32;

// ============================================================================
// 1. Configuration parsed from `.qtts` embedded `model_config`
// ============================================================================

#[derive(Debug, Clone)]
pub struct VoxCpm15Dims {
    pub is_v2: bool,
    pub residual_lm_no_rope: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub enc_hidden_size: usize,
    pub enc_intermediate_size: usize,
    pub enc_num_heads: usize,
    pub enc_head_dim: usize,
    pub dit_hidden_size: usize,
    pub dit_intermediate_size: usize,
    pub dit_num_heads: usize,
    pub dit_head_dim: usize,
    pub base_lm_layers: usize,
    pub residual_lm_layers: usize,
    pub encoder_layers: usize,
    pub dit_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: usize,
    pub short_factor: Vec<f32>,
    pub long_factor: Vec<f32>,
    pub use_mup: bool,
    pub scale_emb: f32,
    pub scale_depth: f32,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub fsq_latent_dim: usize,
    pub fsq_scale: f32,
    pub dit_mean_mode: bool,
    pub default_cfg_value: f32,
    pub sample_rate: u32,
    pub encode_sample_rate: u32,
    pub sr_bin_boundaries: Vec<u32>,
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub encoder_hop_length: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub hop_length: usize,
    pub max_length: usize,
}

impl VoxCpm15Dims {
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        let cfg = &container.metadata.model_config;
        let lm = &cfg["lm_config"];
        let enc = &cfg["encoder_config"];
        let dit = &cfg["dit_config"];
        let vae = &cfg["audio_vae_config"];

        let is_v2 = cfg["architecture"]
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("voxcpm2"))
            || container.metadata.model_arch.eq_ignore_ascii_case("voxcpm2")
            || container.tensor_bytes("fusion_concat_proj.weight").is_some();
        let residual_lm_no_rope = cfg["residual_lm_no_rope"].as_bool().unwrap_or(false);

        let hidden_size = lm["hidden_size"]
            .as_u64()
            .unwrap_or(if is_v2 { 2048 } else { 1024 }) as usize;
        let intermediate_size = lm["intermediate_size"]
            .as_u64()
            .unwrap_or(if is_v2 { 6144 } else { 4096 }) as usize;
        let num_heads = lm["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let num_kv_heads = lm["num_key_value_heads"].as_u64().unwrap_or(2) as usize;
        let head_dim = lm["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_heads.max(1));

        let enc_hidden_size = enc["hidden_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size);
        let enc_intermediate_size = enc["ffn_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(intermediate_size);
        let enc_num_heads = enc["num_heads"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let enc_head_dim = enc["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(head_dim);

        let dit_hidden_size = dit["hidden_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size);
        let dit_intermediate_size = dit["ffn_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(intermediate_size);
        let dit_num_heads = dit["num_heads"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let dit_head_dim = dit["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(head_dim);

        let base_lm_layers = lm["num_hidden_layers"]
            .as_u64()
            .unwrap_or(if is_v2 { 28 } else { 24 }) as usize;
        let residual_lm_layers = cfg["residual_lm_num_layers"].as_u64().unwrap_or(8) as usize;
        let encoder_layers = enc["num_layers"]
            .as_u64()
            .unwrap_or(if is_v2 { 12 } else { 8 }) as usize;
        let dit_layers = dit["num_layers"]
            .as_u64()
            .unwrap_or(if is_v2 { 12 } else { 8 }) as usize;
        let vocab_size = lm["vocab_size"].as_u64().unwrap_or(73448) as usize;
        let rms_norm_eps = lm["rms_norm_eps"]
            .as_f64()
            .map(|v| v as f32)
            .unwrap_or(DEFAULT_RMS_EPS);
        let rope_theta = lm["rope_theta"]
            .as_f64()
            .map(|v| v as f32)
            .unwrap_or(DEFAULT_ROPE_THETA);
        let max_position_embeddings = lm["max_position_embeddings"]
            .as_u64()
            .unwrap_or(32768) as usize;
        let rope_scaling = &lm["rope_scaling"];
        let original_max_position_embeddings = rope_scaling["original_max_position_embeddings"]
            .as_u64()
            .unwrap_or(max_position_embeddings as u64)
            as usize;

        // Reject impossible metadata before allocating RoPE tables or layer vectors.
        if hidden_size < 4
            || !hidden_size.is_multiple_of(2)
            || intermediate_size == 0
            || num_heads == 0
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || enc_hidden_size < 4
            || !enc_hidden_size.is_multiple_of(2)
            || enc_intermediate_size == 0
            || enc_num_heads == 0
            || !enc_num_heads.is_multiple_of(num_kv_heads)
            || enc_head_dim != head_dim
            || dit_hidden_size < 4
            || !dit_hidden_size.is_multiple_of(2)
            || dit_intermediate_size == 0
            || dit_num_heads == 0
            || !dit_num_heads.is_multiple_of(num_kv_heads)
            || dit_head_dim != head_dim
            || [
                base_lm_layers,
                residual_lm_layers,
                encoder_layers,
                dit_layers,
            ]
            .iter()
            .any(|&n| n == 0 || n > container.tensors.len())
            || container
                .tensor_bytes("base_lm.embed_tokens.weight")
                .is_none_or(|(entry, _)| {
                    entry.ndim != 2 || entry.shape[..2] != [vocab_size as u64, hidden_size as u64]
                })
        {
            return Err(TtsError::InvalidModel(
                "invalid VoxCPM embedding, layer count or GQA dimensions".into(),
            ));
        }

        let parse_factors = |v: &serde_json::Value| -> Vec<f32> {
            if let Some(arr) = v.as_array() {
                let parsed: Vec<f32> = arr
                    .iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect();
                if parsed.len() == head_dim / 2 {
                    return parsed;
                }
            }
            vec![1.0f32; head_dim / 2]
        };
        let short_factor = parse_factors(&rope_scaling["short_factor"]);
        let long_factor = parse_factors(&rope_scaling["long_factor"]);

        let use_mup = lm["use_mup"].as_bool().unwrap_or(false);
        let scale_emb = lm["scale_emb"].as_f64().unwrap_or(12.0) as f32;
        let scale_depth = lm["scale_depth"].as_f64().unwrap_or(1.4) as f32;

        let patch_size = cfg["patch_size"]
            .as_u64()
            .unwrap_or(VOXCPM15_DEFAULT_PATCH_SIZE as u64) as usize;
        let feat_dim = cfg["feat_dim"]
            .as_u64()
            .unwrap_or(VOXCPM15_DEFAULT_FEAT_DIM as u64) as usize;
        let fsq_latent_dim = cfg["scalar_quantization_latent_dim"]
            .as_u64()
            .unwrap_or(if is_v2 { 512 } else { 256 }) as usize;
        let fsq_scale = cfg["scalar_quantization_scale"].as_f64().unwrap_or(9.0) as f32;
        let dit_mean_mode = dit["mean_mode"]
            .as_bool()
            .or_else(|| cfg["dit_mean_mode"].as_bool())
            .unwrap_or(false);
        let default_cfg_value = dit["cfm_config"]["inference_cfg_rate"]
            .as_f64()
            .unwrap_or(2.0) as f32;

        let sample_rate = vae["out_sample_rate"]
            .as_u64()
            .or_else(|| vae["sample_rate"].as_u64())
            .unwrap_or(u64::from(container.metadata.sample_rate));
        if !(16_000..=192_000).contains(&sample_rate) {
            return Err(TtsError::InvalidModel(format!("invalid decoder sample rate: {sample_rate}")));
        }
        let sample_rate = sample_rate as u32;
        let encode_sample_rate = vae["sample_rate"]
            .as_u64()
            .map(|v| v as u32)
            .unwrap_or(if is_v2 { 16_000 } else { sample_rate })
            .max(8_000);
        let encoder_dim = vae["encoder_dim"].as_u64().unwrap_or(128) as usize;
        let encoder_rates: Vec<usize> = vae["encoder_rates"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| {
                if is_v2 {
                    vec![2, 5, 8, 8]
                } else {
                    vec![2, 3, 6, 7, 7]
                }
            });
        let encoder_hop_length = encoder_rates
            .iter()
            .try_fold(1usize, |n, &stride| {
                if stride == 0 || stride.checked_mul(2).is_none() {
                    None
                } else {
                    n.checked_mul(stride)
                }
            })
            .ok_or_else(|| TtsError::InvalidModel("invalid AudioVAE encoder stride".into()))?;
        let sr_bin_boundaries: Vec<u32> = vae["sr_bin_boundaries"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as u32))
                    .collect()
            })
            .unwrap_or_default();
        let decoder_dim = vae["decoder_dim"].as_u64().unwrap_or(2048) as usize;
        let decoder_rates: Vec<usize> = vae["decoder_rates"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| {
                if is_v2 {
                    vec![8, 6, 5, 2, 2, 2]
                } else {
                    vec![7, 7, 6, 3, 2]
                }
            });
        let hop_length = decoder_rates
            .iter()
            .try_fold(1usize, |n, &stride| {
                if stride == 0 || stride.checked_mul(2).is_none() {
                    None
                } else {
                    n.checked_mul(stride)
                }
            })
            .ok_or_else(|| TtsError::InvalidModel("invalid AudioVAE decoder stride".into()))?;
        if feat_dim == 0
            || patch_size == 0
            || patch_size.checked_mul(hop_length).is_none()
            || patch_size.checked_mul(feat_dim).is_none()
            || patch_size > (max_position_embeddings.saturating_sub(3) / 2)
        {
            return Err(TtsError::InvalidModel(
                "invalid VoxCPM patch dimensions".into(),
            ));
        }
        let max_length = cfg["max_length"].as_u64().unwrap_or(8192) as usize;
        if patch_size > (max_length.clamp(512, 4096) - 3) / 2 {
            return Err(TtsError::InvalidModel(
                "LocDiT patch exceeds RoPE window".into(),
            ));
        }

        Ok(Self {
            is_v2,
            residual_lm_no_rope,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            enc_hidden_size,
            enc_intermediate_size,
            enc_num_heads,
            enc_head_dim,
            dit_hidden_size,
            dit_intermediate_size,
            dit_num_heads,
            dit_head_dim,
            base_lm_layers,
            residual_lm_layers,
            encoder_layers,
            dit_layers,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            original_max_position_embeddings,
            short_factor,
            long_factor,
            use_mup,
            scale_emb,
            scale_depth,
            patch_size,
            feat_dim,
            fsq_latent_dim,
            fsq_scale,
            dit_mean_mode,
            default_cfg_value,
            sample_rate,
            encode_sample_rate,
            sr_bin_boundaries,
            encoder_dim,
            encoder_rates,
            encoder_hop_length,
            decoder_dim,
            decoder_rates,
            hop_length,
            max_length,
        })
    }

    pub fn patch_samples(&self) -> usize {
        self.patch_size * self.hop_length
    }
}

// ============================================================================
// 8. End-to-End `VoxCpm15Engine` & `VoxCpm15Pipeline` (`VoicePipeline`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct VoxCpmGenerateConfig {
    pub text: String,
    pub min_len: usize,
    pub max_len: usize,
    pub inference_timesteps: usize,
    pub cfg_value: f32,
    pub temperature: f32,
    pub use_cfg_zero_star: bool,
    pub retry_badcase: bool,
    pub retry_badcase_max_times: usize,
    pub retry_badcase_ratio_threshold: f32,
    pub seed: u64,
    /// Performance hint forwarded to heterogeneous LocDiT accelerators (e.g. QNN HTP).
    pub perf_hint: PerfHint,
    /// Optional performance hint override used only during prompt/sentence prefill.
    /// When `None`, prefill inherits `perf_hint`.
    pub prefill_perf_hint: Option<PerfHint>,
    /// Optional acoustic prompt for zero-shot voice locking across sentences/utterances.
    pub prompt: Option<VoxCpmVoicePrompt>,
    /// On VoxCPM2, use native reference-only isolation `[103, ref_audio, 104, target_text, 101]`
    /// combined with in-place persistent HTP LM KV prefix caching across utterances.
    pub use_ref_audio_prefix_cache: bool,
    /// Optional semantic style/pace control instruction (e.g. `"语速很快，紧凑利落"`).
    /// On VoxCPM2:
    /// - With a locked `prompt`: sanitized and formatted as `({control})` inside the cached KV
    ///   prefix `[103, ref_audio, 104, control_tokens...]` for 0 extra warm prefill latency.
    /// - Without a `prompt` (cold-start Voice Design): formatted as `({control})text` so the
    ///   opening anchor sentence synthesizes the requested persona directly.
    ///
    /// Ignored on VoxCPM 1.5.
    pub style_control: Option<String>,
}

impl Default for VoxCpmGenerateConfig {
    fn default() -> Self {
        Self {
            text: String::new(),
            min_len: 2,
            max_len: 2000,
            inference_timesteps: 6,
            cfg_value: 2.0,
            temperature: 1.0,
            use_cfg_zero_star: true,
            retry_badcase: true,
            retry_badcase_max_times: 2,
            retry_badcase_ratio_threshold: 8.5,
            seed: 42,
            perf_hint: PerfHint::Sustained,
            prefill_perf_hint: None,
            prompt: None,
            use_ref_audio_prefix_cache: true,
            style_control: None,
        }
    }
}

/// Result of native-rate VoxCPM synthesis when callers also capture raw acoustic patches
/// (e.g. for building a voice-locking `VoxCpmVoicePrompt`).
#[derive(Debug, Clone)]
pub struct VoxCpmNativeSynthOutput {
    pub pcm: Vec<f32>,
    pub patches: Vec<Vec<f32>>,
    pub stats: VoxCpmSynthStats,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmStageBreakdown {
    pub prefill_ms: f64,
    pub ar_dit_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmSynthStats {
    pub text_tokens: usize,
    pub patches_generated: usize,
    pub stopped_by_head: bool,
    pub prefill_ms: f64,
    pub ar_dit_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
    pub vae_ms: f64,
    pub ttfa_ms: f64,
    pub wall_ms: f64,
    pub audio_sec: f64,
    pub rtf: f64,
    pub ar_threads: usize,
    pub vocoder_threads: usize,
    pub loc_enc_backend: String,
    pub cpu_loc_enc_loaded: bool,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmBatchStats {
    pub sentences: usize,
    pub batch_size: usize,
    pub total_patches: usize,
    pub audio_sec: f64,
    pub prefill_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
    pub vae_ms: f64,
    pub ttfa_ms: f64,
    pub wall_ms: f64,
    pub rtf: f64,
    pub peak_rss_mb: f64,
    pub execution_profile: String,
    pub loc_dit_backend: String,
    pub loc_enc_backend: String,
    pub cpu_loc_dit_loaded: bool,
    pub cpu_loc_enc_loaded: bool,
    pub loc_dit_b4_active: bool,
    pub loc_enc_b4_active: bool,
    pub per_sentence_patches: Vec<usize>,
}

fn read_peak_rss_mb_proc() -> f64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
    }
    0.0
}

struct PrefilledSentence {
    target_text_len: usize,
    prefill_len: usize,
    effective_max_len: usize,
    base_kv: KvCache,
    res_kv: KvCache,
    lm_hidden: Vec<f32>,
    res_hidden: Vec<f32>,
    prefix_cond: Vec<f32>,
}

/// Zero-copy `VoxCPM 1.5` / `VoxCPM2` inference engine borrowing weights from `QttsContainer` & `RepackCache`.
pub struct VoxCpm15Engine<'a> {
    execution_profile: ExecutionProfile,
    pub dims: VoxCpm15Dims,
    pub tokenizer: Arc<VoxCpmTokenizer>,
    backend: KleidiCpuBackend,
    rope: LongRopeTable,
    embed_tokens: EmbeddingTable<'a>,
    /// CPU `base_lm` weights: `None` when `external_lm` is active (single-owner residency!).
    base_lm: Option<MiniCpmBackbone<'a>>,
    /// CPU `residual_lm` weights: `None` when `external_lm` is active (single-owner residency!).
    residual_lm: Option<MiniCpmBackbone<'a>>,
    /// CPU `LocEnc` weights (`feat_encoder.*` + `enc_to_lm_proj`): `None` when `external_loc_enc_b1`
    /// is active (single-owner residency, saving ~115 MB RSS!).
    feat_encoder: Option<VoxCpmLocEnc<'a>>,
    /// CPU `LocDiT` weights: `None` when `external_loc_dit` is active (single-owner residency!).
    feat_decoder: Option<VoxCpmLocDiT<'a>>,
    catalog: observation::Catalog,
    /// Optional external static-KV Full-NPU LM accelerator (`base_lm` + `residual_lm`).
    external_lm: Option<Arc<dyn LmBackboneAccel>>,
    /// Optional external B=1 `PatchDiffusionSolver` (e.g. QNN HTP plugin).
    external_loc_dit: Option<Arc<dyn PatchDiffusionSolver>>,
    /// Optional external B=4 `PatchDiffusionSolver` (e.g. QNN HTP plugin).
    external_loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>>,
    /// Optional external B=1 `PatchEncoder` (e.g. QNN HTP `LocEnc` plugin).
    external_loc_enc_b1: Option<Arc<dyn PatchEncoder>>,
    /// Optional external B=4 `PatchEncoder` (e.g. QNN HTP `LocEnc` plugin).
    external_loc_enc_b4: Option<Arc<dyn PatchEncoder>>,
    fsq_layer: FsqLayer<'a>,
    lm_to_dit_proj: BiasedLinear<'a>,
    res_to_dit_proj: BiasedLinear<'a>,
    fusion_concat_proj: Option<BiasedLinear<'a>>,
    stop_predictor: StopPredictor<'a>,
    pub audio_vae: AudioVaeDecoder<'a>,
}

impl<'a> VoxCpm15Engine<'a> {
    pub fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
    ) -> Result<Self, TtsError> {
        let shared = VoxCpmSharedCache::from_qtts(container)?;
        Self::load_with_bundle(container, repack, isa, &shared, &VoxCpmHtpBundle::cpu_only())
    }

    pub fn load_with_shared(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
    ) -> Result<Self, TtsError> {
        Self::load_with_bundle(container, repack, isa, shared, &VoxCpmHtpBundle::cpu_only())
    }

    /// Load `VoxCpm15Engine` with a resolved `VoxCpmHtpBundle` (`LocDiT` B=1/B=4 + optional `LocEnc` B=1/B=4).
    ///
    /// Enforces single-owner weight residency:
    /// - When `bundle.loc_dit_b1.is_some()`, skips loading CPU `feat_decoder.*`.
    /// - When `bundle.loc_enc_b1.is_some()`, skips loading CPU `feat_encoder.*` & `enc_to_lm_proj`.
    pub fn load_with_bundle(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
        bundle: &VoxCpmHtpBundle,
    ) -> Result<Self, TtsError> {
        Self::load_with_bundle_and_precision(
            container,
            repack,
            isa,
            shared,
            bundle,
            VocoderPrecision::Auto,
        )
    }

    pub fn load_with_bundle_and_precision(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
        bundle: &VoxCpmHtpBundle,
        vocoder_precision: VocoderPrecision,
    ) -> Result<Self, TtsError> {
        let dims = VoxCpm15Dims::from_qtts(container)?;
        let tokenizer = Arc::clone(&shared.tokenizer);
        let backend = KleidiCpuBackend::new(isa);

        let rope_len = dims.max_length.clamp(512, 4096);
        let rope = LongRopeTable::new(
            dims.head_dim,
            rope_len,
            dims.rope_theta,
            dims.max_position_embeddings,
            dims.original_max_position_embeddings,
            &dims.short_factor,
        );

        let embed_tokens = container.load_embedding("base_lm.embed_tokens.weight")?;
        let is_npu_only_slim = container
            .metadata
            .model_config
            .get("npu_only")
            .and_then(|v| v.as_bool())
            == Some(true);
        if is_npu_only_slim
            && (bundle.lm_backbone.is_none()
                || bundle.loc_enc_b1.is_none()
                || bundle.loc_dit_b1.is_none())
        {
            return Err(TtsError::InvalidModel(
                "NPU-only slim VoxCPM2 bundle requires Full-NPU acceleration (CPU fallback weights omitted)".into(),
            ));
        }
        // Single-owner weight residency: skip CPU base_lm & residual_lm whenever Full-NPU LM is active!
        let base_lm = if bundle.lm_backbone.is_some() {
            None
        } else {
            Some(MiniCpmBackbone::load(
                container,
                repack,
                "base_lm",
                dims.base_lm_layers,
                dims.hidden_size,
                dims.intermediate_size,
                dims.num_heads,
                dims.num_kv_heads,
                dims.head_dim,
                true,
                &dims,
            )?)
        };
        let residual_lm = if bundle.lm_backbone.is_some() {
            None
        } else {
            Some(MiniCpmBackbone::load(
                container,
                repack,
                "residual_lm",
                dims.residual_lm_layers,
                dims.hidden_size,
                dims.intermediate_size,
                dims.num_heads,
                dims.num_kv_heads,
                dims.head_dim,
                !dims.residual_lm_no_rope,
                &dims,
            )?)
        };
        // Single-owner weight residency: skip CPU LocEnc whenever external LocEnc B=1 is active!
        let feat_encoder = if bundle.loc_enc_b1.is_some() {
            None
        } else {
            Some(VoxCpmLocEnc::load(container, repack, &dims)?)
        };
        // Single-owner weight residency: skip CPU LocDiT binding whenever external solver is active!
        let feat_decoder = if bundle.loc_dit_b1.is_some() {
            None
        } else {
            Some(VoxCpmLocDiT::load(container, repack, &dims, &backend)?)
        };
        let fsq_layer = FsqLayer::load(container, repack, dims.fsq_scale)?;
        let lm_to_dit_proj = container.load_biased_linear(repack, "lm_to_dit_proj")?;
        let res_to_dit_proj = container.load_biased_linear(repack, "res_to_dit_proj")?;
        let fusion_concat_proj = if dims.is_v2 {
            Some(container.load_biased_linear(repack, "fusion_concat_proj")?)
        } else {
            None
        };
        let stop_predictor = StopPredictor::load(container, repack)?;
        let h = dims.hidden_size;
        let enc_h = dims.enc_hidden_size;
        let dit_h = dims.dit_hidden_size;
        if let Some(enc) = feat_encoder.as_ref() {
            if !enc.in_proj.weight.matches(enc_h, dims.feat_dim)
                || !enc.enc_to_lm_proj.weight.matches(h, enc_h)
            {
                return Err(TtsError::InvalidModel(
                    "inconsistent VoxCPM feat_encoder projection".into(),
                ));
            }
        }
        if !fsq_layer.in_proj.weight.matches(dims.fsq_latent_dim, h)
            || !fsq_layer.out_proj.weight.matches(h, dims.fsq_latent_dim)
            || !lm_to_dit_proj.weight.matches(dit_h, h)
            || !res_to_dit_proj.weight.matches(dit_h, h)
            || fusion_concat_proj
                .as_ref()
                .is_some_and(|p| !p.weight.matches(h, 2 * h))
            || !stop_predictor.stop_proj.weight.matches(h, h)
            || !stop_predictor.stop_head.matches(2, h)
        {
            return Err(TtsError::InvalidModel(
                "inconsistent VoxCPM feature, FSQ or stop projection".into(),
            ));
        }
        let audio_vae = AudioVaeDecoder::load_with_precision(container, &dims, vocoder_precision)?;

        Ok(Self {
            execution_profile: bundle.profile,
            dims,
            tokenizer,
            backend,
            rope,
            embed_tokens,
            base_lm,
            residual_lm,
            feat_encoder,
            feat_decoder,
            catalog: {
                use observation::Op;
                let mut catalog = bundle.catalog;
                if bundle.lm_backbone.is_none() { catalog.cpu(&[Op::P0, Op::P1, Op::Res]); }
                if bundle.loc_dit_b1.is_none() { catalog.cpu(&[Op::Dit]); }
                if bundle.loc_enc_b1.is_none() { catalog.cpu(&[Op::Enc]); }
                catalog.publish();
                catalog
            },
            external_lm: bundle.lm_backbone.clone(),
            external_loc_dit: bundle.loc_dit_b1.clone(),
            external_loc_dit_b4: bundle.loc_dit_b4.clone(),
            external_loc_enc_b1: bundle.loc_enc_b1.clone(),
            external_loc_enc_b4: bundle.loc_enc_b4.clone(),
            fsq_layer,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_predictor,
            audio_vae,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    #[inline]
    fn cpu_backend<'b>(&'b self, pool: &'b ClusterThreadPool, arena: &'b StaticArena) -> CpuBackend<'b> {
        CpuBackend::new(&self.backend, pool, arena)
    }

    pub fn execution_profile(&self) -> ExecutionProfile {
        self.execution_profile
    }

    /// Name of the active `LocDiT` diffusion backend (`"cpu"` or plugin backend name e.g. `"qnn-htp-v69"`).
    pub fn loc_dit_backend_name(&self) -> &str {
        self.external_loc_dit
            .as_ref()
            .map(|s| s.backend_name())
            .unwrap_or("cpu")
    }

    /// Name of the active `LocEnc` backend (`"cpu"` or plugin backend name e.g. `"qnn-htp-v69"`).
    pub fn loc_enc_backend_name(&self) -> &str {
        self.external_loc_enc_b1
            .as_ref()
            .map(|e| e.backend_name())
            .unwrap_or("cpu")
    }

    /// Returns true if CPU `feat_decoder` weights are bound (`false` under single-owner NPU offload).
    pub fn has_cpu_loc_dit(&self) -> bool {
        self.feat_decoder.is_some()
    }

    /// Returns true if CPU `feat_encoder` weights are bound (`false` under single-owner NPU offload).
    pub fn has_cpu_loc_enc(&self) -> bool {
        self.feat_encoder.is_some()
    }

    pub fn has_loc_dit_b4(&self) -> bool {
        self.external_loc_dit_b4.is_some()
    }

    pub fn has_loc_enc_b4(&self) -> bool {
        self.external_loc_enc_b4.is_some()
    }

    /// Static KV sequence length limit of the active external (HTP) LM backbone, if offloaded.
    pub fn external_lm_max_seq(&self) -> Option<usize> {
        self.external_lm.as_ref().map(|lm| lm.max_seq())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_patches(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        batch_size: usize,
        patches: &[f32],
        perf_hint: PerfHint,
        enc_seq: &mut [f32],
        enc_cls: &mut [f32],
        scratch: &mut MiniCpmScratch,
        out_embeds: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let h = self.dims.hidden_size;
        if batch_size > 1 {
            if let Some(enc_b4) = self.external_loc_enc_b4.as_ref() {
                let enc_in = PatchEncodeInput {
                    batch_size,
                    patch_size: p,
                    feat_dim: d,
                    patch_feat: patches,
                    perf_hint,
                };
                return encode_patches_checked(enc_b4.as_ref(), &enc_in, out_embeds, cancel);
            }
        }
        if let Some(ext_enc) = self.external_loc_enc_b1.as_ref() {
            for j in 0..batch_size {
                let enc_in = PatchEncodeInput {
                    batch_size: 1,
                    patch_size: p,
                    feat_dim: d,
                    patch_feat: &patches[j * pd..(j + 1) * pd],
                    perf_hint,
                };
                encode_patches_checked(
                    ext_enc.as_ref(),
                    &enc_in,
                    &mut out_embeds[j * h..(j + 1) * h],
                    cancel,
                )?;
            }
            Ok(())
        } else if let Some(cpu_enc) = self.feat_encoder.as_ref() {
            let probe = observation::Probe::start(observation::Op::Enc);
            let cpu = self.cpu_backend(pool, arena);
            cpu_enc.encode_patches_batch(
                &cpu,
                &self.rope,
                batch_size,
                patches,
                enc_seq,
                enc_cls,
                scratch,
                out_embeds,
                cancel,
            ).inspect_err(|err| probe.record_error(err))?;
            probe.finish(out_embeds);
            Ok(())
        } else {
            Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocEnc encoder".into(),
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_single_patch(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        patch: &[f32],
        perf_hint: PerfHint,
        enc_seq: &mut [f32],
        scratch: &mut MiniCpmScratch,
        out_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        self.encode_patches(
            pool,
            arena,
            1,
            patch,
            perf_hint,
            enc_seq,
            &mut [],
            scratch,
            out_embed,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_loc_dit_patches(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        input: &PatchSolveInput<'_>,
        dit_bufs: Option<&mut LocDiTBuffers>,
        scratch: &mut MiniCpmScratch,
        out_patches: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let n_act = input.batch_size;
        let pd = input.patch_size * input.feat_dim;
        let mu_dim = if self.dims.is_v2 {
            2 * self.dims.dit_hidden_size
        } else {
            self.dims.dit_hidden_size
        };
        if n_act > 1 {
            if let Some(solver_b4) = self.external_loc_dit_b4.as_ref() {
                return solve_patches_checked(solver_b4.as_ref(), input, out_patches, pool, cancel);
            }
        }
        if let Some(solver_b1) = self.external_loc_dit.as_ref() {
            for a in 0..n_act {
                let single = PatchSolveInput {
                    batch_size: 1,
                    mu: &input.mu[a * mu_dim..(a + 1) * mu_dim],
                    prefix_cond: &input.prefix_cond[a * pd..(a + 1) * pd],
                    init_noise: &input.init_noise[a * pd..(a + 1) * pd],
                    ..*input
                };
                solve_patches_checked(
                    solver_b1.as_ref(),
                    &single,
                    &mut out_patches[a * pd..(a + 1) * pd],
                    pool,
                    cancel,
                )?;
            }
            Ok(())
        } else if let (Some(cpu_dit), Some(bufs)) = (self.feat_decoder.as_ref(), dit_bufs) {
            let cpu = self.cpu_backend(pool, arena);
            for a in 0..n_act {
                cpu_dit.sample_patch_with_noise(
                    &cpu,
                    &self.rope,
                    &input.mu[a * mu_dim..(a + 1) * mu_dim],
                    &input.prefix_cond[a * pd..(a + 1) * pd],
                    &input.init_noise[a * pd..(a + 1) * pd],
                    input.steps,
                    input.cfg_scale,
                    input.use_cfg_zero_star,
                    bufs,
                    scratch,
                    &mut out_patches[a * pd..(a + 1) * pd],
                    cancel,
                )?;
            }
            Ok(())
        } else {
            Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocDiT solver".into(),
            ))
        }
    }

    fn resolve_active_prompt<'c>(&self, cfg: &'c VoxCpmGenerateConfig) -> Option<&'c VoxCpmVoicePrompt> {
        let ref_only_ok = self.dims.is_v2 && cfg.use_ref_audio_prefix_cache;
        cfg.prompt.as_ref().filter(|pr| {
            !pr.prompt_patches.is_empty() && (ref_only_ok || !pr.prompt_text.trim().is_empty())
        })
    }

    /// Compute the exact prefill token length for a VoxCPM2 controlled utterance using the exact
    /// same `resolve_ref_controlled_prompt_tokens` budgeting path as prefill.
    pub fn exact_controlled_prefill_len(
        &self,
        ref_patches: usize,
        sentence: &str,
        control: &str,
    ) -> usize {
        let ref_len = ref_patches.min(VOXCPM2_REF_PREFIX_MAX_PATCHES);
        let (control_tokens, target_tokens, _) = resolve_ref_controlled_prompt_tokens(
            &self.tokenizer,
            ref_len,
            sentence,
            Some(control),
            self.rope.max_seq,
            self.external_lm_max_seq(),
        );
        ref_len + 2 + control_tokens.len() + target_tokens.len()
    }

    /// VoxCPM2 native reference-only prefill with in-place persistent HTP LM KV prefix reuse:
    /// `[103 (<|ref_audio_start|>), ref_audio_patches[0..ref_len], 104 (<|ref_audio_end|>), target_text..., 101 (<|audio_start|>)]`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_sentence_ref_isolated(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        sentence: &str,
        pr: &VoxCpmVoicePrompt,
        cfg: &VoxCpmGenerateConfig,
        mut ext_lm: Option<&mut (dyn LmBackboneSession + '_)>,
        enc_seq: &mut [f32],
        fsq_latent: &mut [f32],
        scratch: &mut MiniCpmScratch,
        cancel: &CancelToken,
    ) -> Result<Option<PrefilledSentence>, TtsError> {
        let h = self.dims.hidden_size;
        let pd = self.dims.patch_size * self.dims.feat_dim;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;

        let prefill_hint = cfg.prefill_perf_hint.unwrap_or(cfg.perf_hint);
        let ref_len = pr.prompt_patches.len().min(VOXCPM2_REF_PREFIX_MAX_PATCHES);
        let ext_lm_max_seq = ext_lm.as_deref().map(|lm| lm.max_seq());
        let (control_tokens, target_tokens, target_text_len) = resolve_ref_controlled_prompt_tokens(
            &self.tokenizer,
            ref_len,
            sentence,
            cfg.style_control.as_deref(),
            self.rope.max_seq,
            ext_lm_max_seq,
        );
        if is_empty_prompt_tokens(&target_tokens, target_text_len) {
            return Ok(None);
        }
        let prefix_len = ref_len + 2 + control_tokens.len(); // 103 + ref_len + 104 + control_tokens
        let prefill_len = prefix_len + target_tokens.len();

        let effective_max_len = compute_prefill_effective_max_len(
            prefill_len,
            target_text_len,
            cfg,
            self.rope.max_seq,
            ext_lm_max_seq,
        )?;
        let total_max_seq = (prefill_len + effective_max_len + 2).min(self.rope.max_seq);
        let (mut base_kv, mut res_kv) = if ext_lm.is_some() {
            (KvCache::new(0, kv_dim, 1), KvCache::new(0, kv_dim, 1))
        } else {
            (
                KvCache::new(self.dims.base_lm_layers, kv_dim, total_max_seq),
                KvCache::new(self.dims.residual_lm_layers, kv_dim, total_max_seq),
            )
        };
        let cpu = self.cpu_backend(pool, arena);

        let scale_emb = if self.dims.use_mup {
            self.dims.scale_emb
        } else {
            1.0f32
        };
        let prefix_cond = vec![0.0f32; pd];
        let prefix_hash = hash_ref_audio_prefix(&pr.prompt_patches[..ref_len], &control_tokens);
        let prefix_hit = !observation::checking() && ext_lm
            .as_deref()
            .is_some_and(|lm| lm.has_cached_prefix(prefix_hash, prefix_len));

        if prefix_hit {
            // FAST PATH: KV[0..prefix_len] is already populated in HTP for both base_lm & res_lm.
            // Only prefill the target text tokens `[prefix_len..prefill_len)` (all text_mask=1, feat_mask=0).
            let ext_lm = ext_lm.expect("prefix_hit implies ext_lm");
            let seq_len = target_tokens.len();
            let mut hidden = vec![0.0f32; seq_len * h];
            for (idx, &tok) in target_tokens.iter().enumerate() {
                self.embed_tokens.lookup_clamped_scaled(
                    tok as usize,
                    scale_emb,
                    &mut hidden[idx * h..(idx + 1) * h],
                );
            }
            let hd = self.dims.head_dim;
            let mut rope_cos_buf = vec![0.0f32; seq_len * hd];
            let mut rope_sin_buf = vec![0.0f32; seq_len * hd];
            for i in 0..seq_len {
                let pos_idx = prefix_len + i;
                self.rope.fill_cos_sin_full(
                    pos_idx,
                    &mut rope_cos_buf[i * hd..(i + 1) * hd],
                    &mut rope_sin_buf[i * hd..(i + 1) * hd],
                );
            }
            let mut prefill_out = vec![0.0f32; seq_len * h];
            ext_lm.prefill_base(
                &hidden,
                prefix_len,
                seq_len,
                &rope_cos_buf,
                &rope_sin_buf,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            // Target tokens all have feat_mask == 0 => skip FSQ & zero feat_embed half.
            let lm_hidden = prefill_out[(seq_len - 1) * h..seq_len * h].to_vec();
            let mut res_in = vec![0.0f32; seq_len * h];
            if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                let mut cat_buf = vec![0.0f32; seq_len * 2 * h];
                for i in 0..seq_len {
                    cat_buf[i * 2 * h..i * 2 * h + h]
                        .copy_from_slice(&prefill_out[i * h..(i + 1) * h]);
                }
                fusion_proj.forward(&cpu, seq_len, &cat_buf, &mut res_in);
            } else {
                res_in.copy_from_slice(&prefill_out);
            }
            let mut res_out = vec![0.0f32; seq_len * h];
            ext_lm.prefill_res(
                &res_in,
                prefix_len,
                seq_len,
                prefill_hint,
                &mut res_out,
                cancel,
            )?;
            let res_hidden = res_out[(seq_len - 1) * h..seq_len * h].to_vec();
            diagnostics::log(|| {
                format!(
                    "stage=vox_prefill mode=ref_iso_kv_hit prefix_len={prefix_len} target_len={seq_len}"
                )
            });
            return Ok(Some(PrefilledSentence {
                target_text_len,
                prefill_len,
                effective_max_len,
                base_kv,
                res_kv,
                lm_hidden,
                res_hidden,
                prefix_cond,
            }));
        }

        // COLD PATH: Build `[103, ref_patches[..ref_len], 104, target_tokens...]`
        let mut hidden = vec![0.0f32; prefill_len * h];
        self.embed_tokens.lookup_clamped_scaled(
            VOXCPM2_REF_AUDIO_START_TOKEN as usize,
            scale_emb,
            &mut hidden[0..h],
        );
        let mut prompt_feat_embeds = vec![0.0f32; ref_len * h];
        if let Some(cached) = pr.cached_feat_embeds.as_ref().filter(|c| {
            c.len() == pr.prompt_patches.len() * h || c.len() == ref_len * h
        }) {
            prompt_feat_embeds.copy_from_slice(&cached[..ref_len * h]);
            hidden[h..(1 + ref_len) * h].copy_from_slice(&prompt_feat_embeds);
        } else {
            for (a, patch) in pr.prompt_patches[..ref_len].iter().enumerate() {
                if patch.len() != pd {
                    return Err(TtsError::InvalidArgument(format!(
                        "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                        patch.len()
                    )));
                }
                let feat_dst = &mut prompt_feat_embeds[a * h..(a + 1) * h];
                self.encode_single_patch(
                    pool,
                    arena,
                    patch,
                    prefill_hint,
                    enc_seq,
                    scratch,
                    feat_dst,
                    cancel,
                )?;
                let pos_idx = 1 + a;
                hidden[pos_idx * h..(pos_idx + 1) * h].copy_from_slice(feat_dst);
            }
        }
        self.embed_tokens.lookup_clamped_scaled(
            VOXCPM2_REF_AUDIO_END_TOKEN as usize,
            scale_emb,
            &mut hidden[(1 + ref_len) * h..(2 + ref_len) * h],
        );
        for (idx, &tok) in control_tokens.iter().enumerate() {
            let pos_idx = (2 + ref_len) + idx;
            self.embed_tokens.lookup_clamped_scaled(
                tok as usize,
                scale_emb,
                &mut hidden[pos_idx * h..(pos_idx + 1) * h],
            );
        }
        for (idx, &tok) in target_tokens.iter().enumerate() {
            let pos_idx = prefix_len + idx;
            self.embed_tokens.lookup_clamped_scaled(
                tok as usize,
                scale_emb,
                &mut hidden[pos_idx * h..(pos_idx + 1) * h],
            );
        }

        if let Some(ext_lm) = ext_lm.as_deref_mut() {
            let hd = self.dims.head_dim;
            let mut rope_cos_buf = vec![0.0f32; prefill_len * hd];
            let mut rope_sin_buf = vec![0.0f32; prefill_len * hd];
            for pos_idx in 0..prefill_len {
                self.rope.fill_cos_sin_full(
                    pos_idx,
                    &mut rope_cos_buf[pos_idx * hd..(pos_idx + 1) * hd],
                    &mut rope_sin_buf[pos_idx * hd..(pos_idx + 1) * hd],
                );
            }
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_base(
                &hidden,
                0,
                prefill_len,
                &rope_cos_buf,
                &rope_sin_buf,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
        } else {
            let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU base_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            base_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                prefill_len,
                &mut base_kv,
                scratch,
                cancel,
            )?;
        }

        // Apply FSQ ONLY on ref audio positions (`1..1+ref_len`).
        let mut fsq_out = vec![0.0f32; h];
        for a in 0..ref_len {
            let pos_idx = 1 + a;
            let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
            self.fsq_layer.forward_one(&cpu, row, fsq_latent, &mut fsq_out);
            row.copy_from_slice(&fsq_out);
        }
        let lm_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();

        if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
            let mut cat_buf = vec![0.0f32; prefill_len * 2 * h];
            for pos_idx in 0..prefill_len {
                let dst = &mut cat_buf[pos_idx * 2 * h..(pos_idx + 1) * 2 * h];
                dst[..h].copy_from_slice(&hidden[pos_idx * h..(pos_idx + 1) * h]);
                if (1..1 + ref_len).contains(&pos_idx) {
                    let a = pos_idx - 1;
                    dst[h..2 * h].copy_from_slice(&prompt_feat_embeds[a * h..(a + 1) * h]);
                }
            }
            fusion_proj.forward(&cpu, prefill_len, &cat_buf, &mut hidden);
        } else {
            for a in 0..ref_len {
                let pos_idx = 1 + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                let feat = &prompt_feat_embeds[a * h..(a + 1) * h];
                for j in 0..h {
                    row[j] += feat[j];
                }
            }
        }
        if let Some(ext_lm) = ext_lm {
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_res(
                &hidden,
                0,
                prefill_len,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
            ext_lm.mark_prefix_cached(prefix_hash, prefix_len);
        } else {
            let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU residual_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            residual_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                prefill_len,
                &mut res_kv,
                scratch,
                cancel,
            )?;
        }
        let res_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();
        diagnostics::log(|| {
            format!(
                "stage=vox_prefill mode=ref_iso_kv_miss prefix_len={prefix_len} target_len={}",
                target_tokens.len()
            )
        });
        Ok(Some(PrefilledSentence {
            target_text_len,
            prefill_len,
            effective_max_len,
            base_kv,
            res_kv,
            lm_hidden,
            res_hidden,
            prefix_cond,
        }))
    }

    /// Prefill one sentence (text tokens + optional voice prompt patches) into fresh
    /// `(base_kv, res_kv)` caches, returning `Ok(None)` when the text encodes to 0 tokens.
    #[allow(clippy::too_many_arguments)]
    fn prefill_sentence(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        sentence: &str,
        active_prompt: Option<&VoxCpmVoicePrompt>,
        cfg: &VoxCpmGenerateConfig,
        mut ext_lm: Option<&mut (dyn LmBackboneSession + '_)>,
        enc_seq: &mut [f32],
        fsq_latent: &mut [f32],
        scratch: &mut MiniCpmScratch,
        cancel: &CancelToken,
    ) -> Result<Option<PrefilledSentence>, TtsError> {
        let prefill_hint = cfg.prefill_perf_hint.unwrap_or(cfg.perf_hint);
        if let (true, true, Some(pr)) = (
            self.dims.is_v2,
            cfg.use_ref_audio_prefix_cache,
            active_prompt,
        ) {
            if !pr.prompt_patches.is_empty() {
                return self.prefill_sentence_ref_isolated(
                    pool, arena, sentence, pr, cfg, ext_lm, enc_seq, fsq_latent, scratch, cancel,
                );
            }
        }

        let h = self.dims.hidden_size;
        let pd = self.dims.patch_size * self.dims.feat_dim;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;

        let (prompt_tokens, target_text_len) = if let Some(pr) = active_prompt {
            let mut combined = String::with_capacity(pr.prompt_text.len() + sentence.len());
            combined.push_str(&pr.prompt_text);
            combined.push_str(sentence);
            let (full_tokens, _) = self.tokenizer.encode_tts_prompt(&combined);
            let (_, tgt_len) = self.tokenizer.encode_tts_prompt(sentence);
            (full_tokens, tgt_len)
        } else {
            encode_cold_start_prompt_tokens(
                &self.tokenizer,
                self.dims.is_v2,
                sentence,
                cfg.style_control.as_deref(),
            )
        };
        let text_prefill_len = prompt_tokens.len();
        let audio_prompt_len = active_prompt.map_or(0, |pr| pr.prompt_patches.len());
        let prefill_len = text_prefill_len + audio_prompt_len;
        if is_empty_prompt_tokens(&prompt_tokens, target_text_len) {
            return Ok(None);
        }

        let effective_max_len = compute_prefill_effective_max_len(
            prefill_len,
            target_text_len,
            cfg,
            self.rope.max_seq,
            ext_lm.as_deref().map(|lm| lm.max_seq()),
        )?;
        let total_max_seq = (prefill_len + effective_max_len + 2).min(self.rope.max_seq);

        let (mut base_kv, mut res_kv) = if ext_lm.is_some() {
            (KvCache::new(0, kv_dim, 1), KvCache::new(0, kv_dim, 1))
        } else {
            (
                KvCache::new(self.dims.base_lm_layers, kv_dim, total_max_seq),
                KvCache::new(self.dims.residual_lm_layers, kv_dim, total_max_seq),
            )
        };
        let cpu = self.cpu_backend(pool, arena);

        let scale_emb = if self.dims.use_mup {
            self.dims.scale_emb
        } else {
            1.0f32
        };
        let mut hidden = vec![0.0f32; prefill_len * h];
        for (idx, &tok) in prompt_tokens.iter().enumerate() {
            self.embed_tokens.lookup_clamped_scaled(
                tok as usize,
                scale_emb,
                &mut hidden[idx * h..(idx + 1) * h],
            );
        }

        let mut prompt_feat_embeds = vec![0.0f32; audio_prompt_len * h];
        let mut prefix_cond = vec![0.0f32; pd];
        if let Some(pr) = active_prompt {
            if let Some(cached) = pr
                .cached_feat_embeds
                .as_ref()
                .filter(|c| c.len() == audio_prompt_len * h)
            {
                prompt_feat_embeds.copy_from_slice(cached);
                hidden[text_prefill_len * h..prefill_len * h].copy_from_slice(cached);
            } else {
                for (a, patch) in pr.prompt_patches.iter().enumerate() {
                    if patch.len() != pd {
                        return Err(TtsError::InvalidArgument(format!(
                            "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                            patch.len()
                        )));
                    }
                    let feat_dst = &mut prompt_feat_embeds[a * h..(a + 1) * h];
                    self.encode_single_patch(
                        pool,
                        arena,
                        patch,
                        prefill_hint,
                        enc_seq,
                        scratch,
                        feat_dst,
                        cancel,
                    )?;
                    let pos_idx = text_prefill_len + a;
                    hidden[pos_idx * h..(pos_idx + 1) * h].copy_from_slice(feat_dst);
                }
            }
            if let Some(last_p) = pr.prompt_patches.last() {
                prefix_cond.copy_from_slice(last_p);
            }
        }

        if let Some(ext_lm) = ext_lm.as_deref_mut() {
            let hd = self.dims.head_dim;
            let mut rope_cos_buf = vec![0.0f32; prefill_len * hd];
            let mut rope_sin_buf = vec![0.0f32; prefill_len * hd];
            for pos_idx in 0..prefill_len {
                self.rope.fill_cos_sin_full(
                    pos_idx,
                    &mut rope_cos_buf[pos_idx * hd..(pos_idx + 1) * hd],
                    &mut rope_sin_buf[pos_idx * hd..(pos_idx + 1) * hd],
                );
            }
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_base(
                &hidden,
                0,
                prefill_len,
                &rope_cos_buf,
                &rope_sin_buf,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
        } else {
            let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU base_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            base_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                prefill_len,
                &mut base_kv,
                scratch,
                cancel,
            )?;
        }

        // Apply FSQ ONLY on audio prompt positions (`text_prefill_len..prefill_len`), matching:
        // `enc_outputs = fsq_layer(enc_outputs) * feat_mask + enc_outputs * text_mask`
        if audio_prompt_len > 0 {
            let mut fsq_out = vec![0.0f32; h];
            for a in 0..audio_prompt_len {
                let pos_idx = text_prefill_len + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                self.fsq_layer.forward_one(&cpu, row, fsq_latent, &mut fsq_out);
                row.copy_from_slice(&fsq_out);
            }
        }
        let lm_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();

        // Residual LM prefill:
        // - VoxCPM2: `fusion_concat_proj(cat(enc_outputs, feat_mask * feat_embed))`
        // - VoxCPM 1.5: `enc_outputs + feat_mask * feat_embed`
        if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
            let mut cat_buf = vec![0.0f32; prefill_len * 2 * h];
            for pos_idx in 0..prefill_len {
                let dst = &mut cat_buf[pos_idx * 2 * h..(pos_idx + 1) * 2 * h];
                dst[..h].copy_from_slice(&hidden[pos_idx * h..(pos_idx + 1) * h]);
                if pos_idx >= text_prefill_len {
                    let a = pos_idx - text_prefill_len;
                    dst[h..2 * h].copy_from_slice(&prompt_feat_embeds[a * h..(a + 1) * h]);
                }
            }
            fusion_proj.forward(&cpu, prefill_len, &cat_buf, &mut hidden);
        } else if audio_prompt_len > 0 {
            for a in 0..audio_prompt_len {
                let pos_idx = text_prefill_len + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                let feat = &prompt_feat_embeds[a * h..(a + 1) * h];
                for j in 0..h {
                    row[j] += feat[j];
                }
            }
        }
        if let Some(ext_lm) = ext_lm {
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_res(
                &hidden,
                0,
                prefill_len,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
        } else {
            let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU residual_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            residual_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                prefill_len,
                &mut res_kv,
                scratch,
                cancel,
            )?;
        }
        let res_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();

        Ok(Some(PrefilledSentence {
            target_text_len,
            prefill_len,
            effective_max_len,
            base_kv,
            res_kv,
            lm_hidden,
            res_hidden,
            prefix_cond,
        }))
    }

    /// Solve a single deterministic `PatchSolveInput` through the active LocDiT backend
    /// (CPU `VoxCpmLocDiT` or external `PatchDiffusionSolver`), for isolated stage benchmarking.
    pub fn solve_loc_dit_patch(
        &self,
        pool: &ClusterThreadPool,
        input: &PatchSolveInput<'_>,
        out_patch: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if let Some(solver) = self.external_loc_dit.as_ref() {
            return solve_patches_checked(solver.as_ref(), input, out_patch, pool, cancel);
        }
        let Some(cpu_dit) = self.feat_decoder.as_ref() else {
            return Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocDiT solver".into(),
            ));
        };
        if input.batch_size != 1 {
            return Err(TtsError::InvalidArgument(format!(
                "CPU LocDiT solver currently supports batch_size=1, got {}",
                input.batch_size
            )));
        }
        let arena = StaticArena::new(4 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut dit_bufs = LocDiTBuffers::new(
            self.dims.dit_hidden_size,
            self.dims.patch_size,
            self.dims.feat_dim,
            self.dims.is_v2,
        );
        let cpu = self.cpu_backend(pool, &arena);
        cpu_dit.sample_patch_with_noise(
            &cpu,
            &self.rope,
            input.mu,
            input.prefix_cond,
            input.init_noise,
            input.steps,
            input.cfg_scale,
            input.use_cfg_zero_star,
            &mut dit_bufs,
            &mut scratch,
            out_patch,
            cancel,
        )?;
        if !out_patch.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal(
                "CPU LocDiT produced non-finite output".into(),
            ));
        }
        Ok(())
    }

    /// Pre-encode acoustic prompt patches via `feat_encoder` (`LocEnc` -> `enc_to_lm_proj`) ONCE
    /// so every subsequent voice-locked sentence skips `LocEnc` prefill work completely!
    pub fn preencode_prompt_patches(
        &self,
        pool: &ClusterThreadPool,
        patches: &[Vec<f32>],
        perf_hint: PerfHint,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let h = self.dims.hidden_size;
        let enc_h = self.dims.enc_hidden_size;
        let p = self.dims.patch_size;
        let pd = p * self.dims.feat_dim;
        let arena = StaticArena::new(4 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut enc_seq = vec![0.0f32; (1 + p) * enc_h];
        let mut out = vec![0.0f32; patches.len() * h];
        for (a, patch) in patches.iter().enumerate() {
            if patch.len() != pd {
                return Err(TtsError::InvalidArgument(format!(
                    "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                    patch.len()
                )));
            }
            self.encode_single_patch(
                pool,
                &arena,
                patch,
                perf_hint,
                &mut enc_seq,
                &mut scratch,
                &mut out[a * h..(a + 1) * h],
                cancel,
            )?;
        }
        Ok(out)
    }

    /// Generate acoustic latent patches (`[num_patches * patch_size, feat_dim]`), invoking
    /// `on_patch(patch_idx, &[patch_size * feat_dim])` after every AR+LocDiT step for true
    /// patch-by-patch streaming!
    pub fn generate_latents_streaming<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, f64, f64), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        self.generate_latents_with_thermal(pool, cfg, cancel, None, on_patch)
    }

    pub(crate) fn generate_latents_with_thermal<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        thermal_status: Option<&AtomicU8>,
        on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, f64, f64), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        let (latents, stopped, tok_n, brk) = self.generate_latents_streaming_detailed_with_thermal(
            pool,
            cfg,
            cancel,
            thermal_status,
            on_patch,
        )?;
        Ok((latents, stopped, tok_n, brk.prefill_ms, brk.ar_dit_ms))
    }

    /// Same as `generate_latents_streaming`, returning exact per-stage timing breakdown
    /// (`prefill_ms`, `lm_ms`, `locdit_ms`, `locenc_ms`, `ar_dit_ms`).
    pub fn generate_latents_streaming_detailed<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, VoxCpmStageBreakdown), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        self.generate_latents_streaming_detailed_with_thermal(pool, cfg, cancel, None, on_patch)
    }

    fn generate_latents_streaming_detailed_with_thermal<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        thermal_status: Option<&AtomicU8>,
        mut on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, VoxCpmStageBreakdown), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        let h = self.dims.hidden_size;
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let enc_h = self.dims.enc_hidden_size;
        let dit_h = self.dims.dit_hidden_size;

        let active_prompt = self.resolve_active_prompt(cfg);

        // Arena sized for up to PREFILL_CHUNK=32 (H=2048) or LocDiT m=22 KleidiAI LHS packing
        let arena = StaticArena::new(8 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut dit_bufs = if self.feat_decoder.is_some() {
            Some(LocDiTBuffers::new(dit_h, p, d, self.dims.is_v2))
        } else {
            None
        };
        let mut rope_cos_buf = vec![0.0f32; self.dims.head_dim];
        let mut rope_sin_buf = vec![0.0f32; self.dims.head_dim];
        let mut enc_seq = vec![0.0f32; (1 + p) * enc_h];
        let mut fsq_latent = vec![0.0f32; self.dims.fsq_latent_dim];

        // Prefill: [prompt_text + target_text + <|audio_start|>, feat_encoder(prompt_patches)]
        use observation::{enter, record, Phase};
        let phase = enter(Phase::RunPrefill);
        let t_prefill = Instant::now();
        let mut lm_session = self
            .external_lm
            .as_deref()
            .map(|lm| lm.acquire_session(cancel))
            .transpose()?;

        let pre = self.prefill_sentence(
            pool,
            &arena,
            &cfg.text,
            active_prompt,
            cfg,
            lm_session.as_deref_mut(),
            &mut enc_seq,
            &mut fsq_latent,
            &mut scratch,
            cancel,
        );
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        record(|s| s.prefill += prefill_ms);
        let Some(pre) = pre? else {
            return Ok((Vec::new(), true, 0, VoxCpmStageBreakdown::default()));
        };
        drop(phase);
        let _lm = enter(Phase::RunLm);
        let PrefilledSentence {
            target_text_len,
            prefill_len,
            effective_max_len,
            mut base_kv,
            mut res_kv,
            mut lm_hidden,
            mut res_hidden,
            mut prefix_cond,
        } = pre;

        // Decode loop: `prefix_cond` starts from the last prompt audio patch (or zeros if unprompted)
        let locdit_label = if self.external_loc_dit.is_some() {
            "plugin"
        } else {
            "cpu"
        };
        let mut locdit = StageTimer::new(Stage::LocDit, locdit_label);
        let t_ar = Instant::now();
        let mut rng = RngState::new(cfg.seed);
        let mut init_noise = vec![0.0f32; pd];
        let mut pred_patch = vec![0.0f32; pd];
        let mut dit_h1 = vec![0.0f32; dit_h];
        let mut dit_h2 = vec![0.0f32; dit_h];
        let mut dit_mu = vec![0.0f32; if self.dims.is_v2 { 2 * dit_h } else { dit_h }];
        let mut curr_embed = vec![0.0f32; h];
        let mut stop_tmp = vec![0.0f32; h];
        let mut next_lm_raw = vec![0.0f32; h];
        let mut res_cat = vec![0.0f32; 2 * h];
        let mut res_in = vec![0.0f32; h];
        let mut next_res = vec![0.0f32; h];

        let mut all_latents = Vec::with_capacity(effective_max_len.min(128) * pd);
        let mut stopped_by_head = false;
        let mut lm_ms = 0.0f64;
        let mut locdit_ms = 0.0f64;
        let mut locenc_ms = 0.0f64;

        let mut limited = None;
        for step in 0..effective_max_len {
            let pool = thermal::frame_pool(pool, &mut limited, thermal_status);
            let cpu = self.cpu_backend(pool, &arena);
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let pos = prefill_len + step;
            if pos >= self.rope.max_seq {
                break;
            }

            // 1. VoxCPM2: cat(lm_to_dit_proj(lm_hidden), res_to_dit_proj(res_hidden)) [2 * dit_h]
            //    VoxCPM1.5: lm_to_dit_proj(lm_hidden) + res_to_dit_proj(res_hidden) [dit_h]
            let t_proj = Instant::now();
            self.lm_to_dit_proj.forward(&cpu, 1, &lm_hidden, &mut dit_h1);
            self.res_to_dit_proj.forward(&cpu, 1, &res_hidden, &mut dit_h2);
            if self.dims.is_v2 {
                dit_mu[..dit_h].copy_from_slice(&dit_h1);
                dit_mu[dit_h..2 * dit_h].copy_from_slice(&dit_h2);
            } else {
                for i in 0..dit_h {
                    dit_mu[i] = dit_h1[i] + dit_h2[i];
                }
            }
            let elapsed = t_proj.elapsed().as_secs_f64() * 1000.0;
            lm_ms += elapsed;
            record(|s| s.lm += elapsed);

            // 2. Deterministic host noise + LocDiT CFG-Zero* Euler CFM -> pred_patch [P, D]
            let phase = enter(Phase::RunDit);
            let t_dit = Instant::now();
            for v in init_noise.iter_mut() {
                *v = rng.next_normal() * cfg.temperature;
            }
            let active_perf_hint = match thermal_status
                .map(|s| ThermalLevel::from(s.load(Ordering::Acquire)))
            {
                Some(t) if t >= ThermalLevel::Moderate => PerfHint::Eco,
                _ => cfg.perf_hint,
            };
            let patch_steps = effective_patch_diffusion_steps(
                step,
                cfg.inference_timesteps,
                self.dims.dit_mean_mode,
            );
            let solved = locdit.measure(|| {
                let solve_in = PatchSolveInput {
                    batch_size: 1,
                    patch_size: p,
                    feat_dim: d,
                    mu: &dit_mu,
                    prefix_cond: &prefix_cond,
                    init_noise: &init_noise,
                    steps: patch_steps,
                    cfg_scale: cfg.cfg_value,
                    use_cfg_zero_star: cfg.use_cfg_zero_star,
                    perf_hint: active_perf_hint,
                };
                self.solve_loc_dit_patches(
                    pool,
                    &arena,
                    &solve_in,
                    dit_bufs.as_mut(),
                    &mut scratch,
                    &mut pred_patch,
                    cancel,
                )
            });
            let elapsed = t_dit.elapsed().as_secs_f64() * 1000.0;
            locdit_ms += elapsed;
            record(|s| s.dit += elapsed);
            solved?;

            drop(phase);
            record(|s| s.patch(&pred_patch));
            // 3. Emit patch immediately to streaming callback
            all_latents.extend_from_slice(&pred_patch);
            prefix_cond.copy_from_slice(&pred_patch);
            on_patch(step, &pred_patch)?;

            // 4. Stop check uses CURRENT `lm_hidden` BEFORE advancing LMs!
            let t_stop = Instant::now();
            let stop_flag = self.stop_predictor.should_stop(&cpu, &lm_hidden, &mut stop_tmp);
            let elapsed = t_stop.elapsed().as_secs_f64() * 1000.0;
            lm_ms += elapsed;
            record(|s| s.lm += elapsed);
            if step > cfg.min_len && stop_flag {
                stopped_by_head = true;
                break;
            }

            // 5. Encode predicted patch via LocEnc -> enc_to_lm_proj (HTP or CPU)
            let t_enc = Instant::now();
            self.encode_single_patch(
                pool,
                &arena,
                &pred_patch,
                active_perf_hint,
                &mut enc_seq,
                &mut scratch,
                &mut curr_embed,
                cancel,
            )?;
            locenc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;

            // 6. Advance base_lm -> FSQ -> residual_lm
            let t_lm = Instant::now();
            if let Some(ext_lm) = lm_session.as_deref_mut() {
                self.rope
                    .fill_cos_sin_full(pos, &mut rope_cos_buf, &mut rope_sin_buf);
                ext_lm.step_base(
                    &curr_embed,
                    pos,
                    &rope_cos_buf,
                    &rope_sin_buf,
                    active_perf_hint,
                    &mut next_lm_raw,
                    cancel,
                ).inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            } else {
                let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                    TtsError::Internal("VoxCPM CPU base_lm missing".into())
                })?;
                base_lm.forward_step_causal(
                    &cpu,
                    &self.rope,
                    &curr_embed,
                    pos,
                    &mut base_kv,
                    &mut scratch,
                    &mut next_lm_raw,
                    cancel,
                ).inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            }
            self.fsq_layer
                .forward_one(&cpu, &next_lm_raw, &mut fsq_latent, &mut lm_hidden);

            if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                res_cat[..h].copy_from_slice(&lm_hidden);
                res_cat[h..2 * h].copy_from_slice(&curr_embed);
                fusion_proj.forward(&cpu, 1, &res_cat, &mut res_in);
            } else {
                for i in 0..h {
                    res_in[i] = lm_hidden[i] + curr_embed[i];
                }
            }
            if let Some(ext_lm) = lm_session.as_deref_mut() {
                ext_lm.step_res(&res_in, pos, active_perf_hint, &mut next_res, cancel)
                    .inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            } else {
                let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                    TtsError::Internal("VoxCPM CPU residual_lm missing".into())
                })?;
                residual_lm.forward_step_causal(
                    &cpu,
                    &self.rope,
                    &res_in,
                    pos,
                    &mut res_kv,
                    &mut scratch,
                    &mut next_res,
                    cancel,
                ).inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            }
            res_hidden.copy_from_slice(&next_res);
            let elapsed = t_lm.elapsed().as_secs_f64() * 1000.0;
            lm_ms += elapsed;
            record(|s| s.lm += elapsed);
        }

        record(|s| {
            s.eos |= stopped_by_head;
            s.limit |= !stopped_by_head;
        });
        let ar_dit_ms = t_ar.elapsed().as_secs_f64() * 1000.0;
        diagnostics::log(|| {
            format!(
                "stage=vox_ar prefill_ms={prefill_ms:.2} lm_ms={lm_ms:.2} locdit_ms={locdit_ms:.2} locenc_ms={locenc_ms:.2} ar_inclusive_ms={ar_dit_ms:.2}"
            )
        });
        Ok((
            all_latents,
            stopped_by_head,
            target_text_len,
            VoxCpmStageBreakdown {
                prefill_ms,
                ar_dit_ms,
                lm_ms,
                locdit_ms,
                locenc_ms,
            },
        ))
    }

    /// Synthesize native `44.1 kHz` / `48 kHz` mono `f32` audio using dual-cluster async streaming.
    pub fn synthesize_native_44k(
        &self,
        profile: &DeviceProfile,
        cfg: &VoxCpmGenerateConfig,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, VoxCpmSynthStats), TtsError> {
        let out = self.synthesize_native_44k_with_patches(
            profile,
            cfg,
            ar_threads_override,
            voc_threads_override,
            cancel,
        )?;
        Ok((out.pcm, out.stats))
    }

    /// Synthesize native audio and also return generated acoustic patches (`[P][patch_size * feat_dim]`)
    /// so CLI benchmarks can build a voice-locking `VoxCpmVoicePrompt` identical to streaming playback.
    pub fn synthesize_native_44k_with_patches(
        &self,
        profile: &DeviceProfile,
        cfg: &VoxCpmGenerateConfig,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<VoxCpmNativeSynthOutput, TtsError> {
        let ar_threads = ar_threads_override
            .unwrap_or_else(|| profile.ar_worker_cores().len().clamp(1, 6));
        let voc_threads = voc_threads_override
            .unwrap_or_else(|| profile.vocoder_worker_cores().len().clamp(1, 4));
        let ar_pool = ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(ar_threads));
        let voc_pool =
            ClusterThreadPool::for_role(profile, ClusterRole::VocoderAsync, Some(voc_threads));

        let max_attempts = if cfg.retry_badcase {
            cfg.retry_badcase_max_times.max(1)
        } else {
            1
        };
        let mut attempt_cfg = cfg.clone();

        for attempt in 0..max_attempts {
            let t_wall = Instant::now();
            let (patch_tx, patch_rx) = mpsc::sync_channel::<Vec<f32>>(VOCODER_JOB_QUEUE_CAPACITY);
            let p_frames = self.dims.patch_size;
            let ar_done_flag = AtomicBool::new(false);
            let can_takeover = voc_threads_override.is_none()
                && profile.all_non_little_cores().len() > voc_pool.num_threads();

            let (pcm_result, vae_ms, ttfa_ms) = std::thread::scope(|s| {
                let audio_vae = &self.audio_vae;
                let voc_pool_ref = &voc_pool;
                let ar_done_ref = &ar_done_flag;
                let voc_handle = s.spawn(move || -> Result<(Vec<f32>, f64, f64), TtsError> {
                    let mut state = audio_vae.new_stream_state();
                    let mut pcm = Vec::new();
                    let mut vae_total_ms = 0.0f64;
                    let mut first_audio_ms = 0.0f64;
                    let mut all_cores_pool: Option<ClusterThreadPool> = None;
                    let mut batch_buf: Vec<f32> = Vec::new();
                    while let Ok(patch) = patch_rx.recv() {
                        if cancel.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        batch_buf.clear();
                        batch_buf.extend_from_slice(&patch);
                        let mut batched_patches = 1usize;
                        // After emitting first patch for <500ms TTFA, coalesce any immediately
                        // queued patches (up to 4) so AudioVAE runs larger M tiles (8..16) on vfmaq_f16!
                        if first_audio_ms > 0.0 {
                            while batched_patches < 4 {
                                match patch_rx.try_recv() {
                                    Ok(next_p) => {
                                        batch_buf.extend_from_slice(&next_p);
                                        batched_patches += 1;
                                    }
                                    Err(_) => break,
                                }
                            }
                        }
                        if can_takeover
                            && all_cores_pool.is_none()
                            && ar_done_ref.load(Ordering::Acquire)
                        {
                            // Eco cool tail: expand onto high-efficiency Perf cluster (6xPerf)
                            // instead of spiking 4.32 GHz Prime cores!
                            let tail_role = if profile.ar_worker_cores().len() > voc_pool_ref.num_threads() {
                                ClusterRole::PerfSteady
                            } else {
                                ClusterRole::AllNonLittle
                            };
                            all_cores_pool = Some(ClusterThreadPool::for_role(
                                profile,
                                tail_role,
                                None,
                            ));
                        }
                        let active_pool = all_cores_pool.as_ref().unwrap_or(voc_pool_ref);

                        let tv = Instant::now();
                        let chunk = audio_vae.decode_chunk_stateful(
                            active_pool,
                            &mut state,
                            &batch_buf,
                            batched_patches * p_frames,
                            cancel,
                        )?;
                        vae_total_ms += tv.elapsed().as_secs_f64() * 1000.0;
                        if first_audio_ms == 0.0 && !chunk.is_empty() {
                            first_audio_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                        }
                        pcm.extend_from_slice(&chunk);
                    }
                    Ok((pcm, vae_total_ms, first_audio_ms))
                });

                let ar_res = self.generate_latents_streaming_detailed(
                    &ar_pool,
                    &attempt_cfg,
                    cancel,
                    |_idx, patch| {
                        let _ = patch_tx.send(patch.to_vec());
                        Ok(())
                    },
                );
                // Signal AudioVAE that AR+LocDiT is done so tail patches can expand onto all big cores.
                ar_done_ref.store(true, Ordering::Release);
                drop(patch_tx);

                let voc_res = voc_handle
                    .join()
                    .map_err(|_| TtsError::Internal("AudioVAE worker thread panicked".into()))?;
                let (latents, stopped_by_head, text_tokens, brk) = ar_res?;
                let (pcm, vae_ms, ttfa_ms) = voc_res?;
                Ok::<_, TtsError>((
                    (pcm, latents, stopped_by_head, text_tokens, brk),
                    vae_ms,
                    ttfa_ms,
                ))
            })?;

            let (pcm, latents, stopped_by_head, text_tokens, brk) = pcm_result;
            let patches = latents.len() / (self.dims.patch_size * self.dims.feat_dim).max(1);

            let is_badcase = cfg.retry_badcase
                && text_tokens > 0
                && !stopped_by_head
                && (patches as f32) >= (text_tokens as f32) * cfg.retry_badcase_ratio_threshold;
            if is_badcase && attempt + 1 < max_attempts {
                attempt_cfg.seed = attempt_cfg.seed.wrapping_add(1);
                continue;
            }

            let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            let audio_sec = (pcm.len() as f64) / (self.dims.sample_rate as f64);
            let rtf = if audio_sec > 1e-6 {
                wall_ms / (audio_sec * 1000.0)
            } else {
                0.0
            };

            let pd = (self.dims.patch_size * self.dims.feat_dim).max(1);
            let patch_vecs: Vec<Vec<f32>> = latents.chunks_exact(pd).map(|c| c.to_vec()).collect();
            return Ok(VoxCpmNativeSynthOutput {
                pcm,
                patches: patch_vecs,
                stats: VoxCpmSynthStats {
                    text_tokens,
                    patches_generated: patches,
                    stopped_by_head,
                    prefill_ms: brk.prefill_ms,
                    ar_dit_ms: brk.ar_dit_ms,
                    lm_ms: brk.lm_ms,
                    locdit_ms: brk.locdit_ms,
                    locenc_ms: brk.locenc_ms,
                    vae_ms,
                    ttfa_ms,
                    wall_ms,
                    audio_sec,
                    rtf,
                    ar_threads,
                    vocoder_threads: voc_threads,
                    loc_enc_backend: self.loc_enc_backend_name().to_string(),
                    cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                },
            });
        }

        Err(TtsError::Internal("VoxCPM synthesis attempts exhausted".into()))
    }

    /// Synthesize multiple sentences in waves of up to `batch_size` (`1..=4`) using batched
    /// `MiniCpmBackbone::decode_step_batch` (amortizing 28L base_lm + 8L residual_lm bandwidth across
    /// active lanes with active-lane compaction) and batched HTP `LocDiT` / `LocEnc` (when available),
    /// while streaming lane-0 live and flushing subsequent lanes in strict sentence order onto the
    /// dedicated `AudioVAE` thread with 180 ms inter-sentence pauses!
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_sentences_batch(
        &self,
        sentences: &[String],
        batch_size: usize,
        cfg: &VoxCpmGenerateConfig,
        profile: &DeviceProfile,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, VoxCpmBatchStats), TtsError> {
        let batch_size = batch_size.clamp(1, 4);
        if sentences.is_empty() {
            return Ok((
                Vec::new(),
                VoxCpmBatchStats {
                    batch_size,
                    execution_profile: self.execution_profile.to_string(),
                    loc_dit_backend: self.loc_dit_backend_name().to_string(),
                    loc_enc_backend: self.loc_enc_backend_name().to_string(),
                    cpu_loc_dit_loaded: self.has_cpu_loc_dit(),
                    cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                    loc_dit_b4_active: self.has_loc_dit_b4(),
                    loc_enc_b4_active: self.has_loc_enc_b4(),
                    peak_rss_mb: read_peak_rss_mb_proc(),
                    ..Default::default()
                },
            ));
        }

        let ar_threads = ar_threads_override
            .unwrap_or_else(|| profile.ar_worker_cores_for_batch(batch_size).len().clamp(1, 6));
        let voc_threads = voc_threads_override
            .unwrap_or_else(|| profile.vocoder_worker_cores().len().clamp(1, 4));
        let ar_pool = ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(ar_threads));
        let voc_pool =
            ClusterThreadPool::for_role(profile, ClusterRole::VocoderAsync, Some(voc_threads));

        let t_wall = Instant::now();
        let p = self.dims.patch_size;
        let native_sr = self.dims.sample_rate;
        let pause_samples = (native_sr as usize * INTER_SENTENCE_PAUSE_MS) / 1000;

        enum BatchVocMsg {
            Patch(Vec<f32>),
            SentenceBreak,
        }

        let (patch_tx, patch_rx) = mpsc::sync_channel::<BatchVocMsg>(VOCODER_JOB_QUEUE_CAPACITY * 2);
        let ar_done_flag = AtomicBool::new(false);
        let ar_failed = AtomicBool::new(false);
        let can_takeover = voc_threads_override.is_none()
            && profile.all_non_little_cores().len() > voc_pool.num_threads();

        let (gen_stats, pcm, vae_ms, ttfa_ms) = std::thread::scope(|s| {
            let audio_vae = &self.audio_vae;
            let voc_pool_ref = &voc_pool;
            let ar_done_ref = &ar_done_flag;
            let ar_failed_ref = &ar_failed;
            let voc_handle = s.spawn(move || -> Result<(Vec<f32>, f64, f64), TtsError> {
                let mut state = audio_vae.new_stream_state();
                let mut pcm = Vec::new();
                let mut vae_total_ms = 0.0f64;
                let mut first_audio_ms = 0.0f64;
                let mut all_cores_pool: Option<ClusterThreadPool> = None;
                let mut batch_buf: Vec<f32> = Vec::new();

                while let Ok(msg) = patch_rx.recv() {
                    if cancel.is_cancelled() || ar_failed_ref.load(Ordering::Acquire) {
                        return Err(TtsError::Cancelled);
                    }
                    match msg {
                        BatchVocMsg::SentenceBreak => {
                            if pause_samples > 0 {
                                pcm.resize(pcm.len() + pause_samples, 0.0);
                            }
                            state = audio_vae.new_stream_state();
                        }
                        BatchVocMsg::Patch(patch) => {
                            batch_buf.clear();
                            batch_buf.extend_from_slice(&patch);
                            let mut batched_patches = 1usize;
                            let mut hit_break = false;
                            if first_audio_ms > 0.0 {
                                while batched_patches < 4 {
                                    match patch_rx.try_recv() {
                                        Ok(BatchVocMsg::Patch(next_p)) => {
                                            batch_buf.extend_from_slice(&next_p);
                                            batched_patches += 1;
                                        }
                                        Ok(BatchVocMsg::SentenceBreak) => {
                                            hit_break = true;
                                            break;
                                        }
                                        Err(_) => break,
                                    }
                                }
                            }
                            if can_takeover
                                && all_cores_pool.is_none()
                                && ar_done_ref.load(Ordering::Acquire)
                            {
                                let tail_role =
                                    if profile.ar_worker_cores().len() > voc_pool_ref.num_threads() {
                                        ClusterRole::PerfSteady
                                    } else {
                                        ClusterRole::AllNonLittle
                                    };
                                all_cores_pool =
                                    Some(ClusterThreadPool::for_role(profile, tail_role, None));
                            }
                            let active_pool = all_cores_pool.as_ref().unwrap_or(voc_pool_ref);
                            let tv = Instant::now();
                            let chunk = audio_vae.decode_chunk_stateful(
                                active_pool,
                                &mut state,
                                &batch_buf,
                                batched_patches * p,
                                cancel,
                            )?;
                            vae_total_ms += tv.elapsed().as_secs_f64() * 1000.0;
                            if first_audio_ms == 0.0 && !chunk.is_empty() {
                                first_audio_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                            }
                            pcm.extend_from_slice(&chunk);

                            if hit_break {
                                if pause_samples > 0 {
                                    pcm.resize(pcm.len() + pause_samples, 0.0);
                                }
                                state = audio_vae.new_stream_state();
                            }
                        }
                    }
                }
                Ok((pcm, vae_total_ms, first_audio_ms))
            });

            // Generation thread (main scoped body)
            let total_sentences = sentences.len();
            let gen_res = self.generate_latents_sentences_batch(
                &ar_pool,
                sentences,
                batch_size,
                cfg,
                cancel,
                |ev| match ev {
                    BatchPatchEvent::Patch { patch, .. } => patch_tx
                        .send(BatchVocMsg::Patch(patch))
                        .map_err(|_| TtsError::Cancelled),
                    BatchPatchEvent::SegmentBreak { .. } => patch_tx
                        .send(BatchVocMsg::SentenceBreak)
                        .map_err(|_| TtsError::Cancelled),
                    BatchPatchEvent::SentenceEnd { sentence_idx } => {
                        if sentence_idx + 1 < total_sentences {
                            patch_tx
                                .send(BatchVocMsg::SentenceBreak)
                                .map_err(|_| TtsError::Cancelled)
                        } else {
                            Ok(())
                        }
                    }
                },
            );

            if gen_res.is_err() {
                ar_failed_ref.store(true, Ordering::Release);
            }
            ar_done_ref.store(true, Ordering::Release);
            drop(patch_tx);

            let voc_res = voc_handle
                .join()
                .map_err(|_| TtsError::Internal("AudioVAE worker thread panicked".into()))?;
            let gen = gen_res?;
            let (pcm, vae_ms, ttfa_ms) = voc_res?;
            Ok::<_, TtsError>((gen, pcm, vae_ms, ttfa_ms))
        })?;

        let (prefill_ms, lm_ms, locdit_ms, locenc_ms, per_sentence_patches) = gen_stats;
        let total_patches: usize = per_sentence_patches.iter().sum();
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let audio_sec = (pcm.len() as f64) / (native_sr as f64);
        let rtf = if audio_sec > 1e-6 {
            wall_ms / (audio_sec * 1000.0)
        } else {
            0.0
        };

        Ok((
            pcm,
            VoxCpmBatchStats {
                sentences: sentences.len(),
                batch_size,
                total_patches,
                audio_sec,
                prefill_ms,
                lm_ms,
                locdit_ms,
                locenc_ms,
                vae_ms,
                ttfa_ms,
                wall_ms,
                rtf,
                peak_rss_mb: read_peak_rss_mb_proc(),
                execution_profile: self.execution_profile.to_string(),
                loc_dit_backend: self.loc_dit_backend_name().to_string(),
                loc_enc_backend: self.loc_enc_backend_name().to_string(),
                cpu_loc_dit_loaded: self.has_cpu_loc_dit(),
                cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                loc_dit_b4_active: self.has_loc_dit_b4() && batch_size > 1,
                loc_enc_b4_active: self.has_loc_enc_b4() && batch_size > 1,
                per_sentence_patches,
            },
        ))
    }

    /// Core batched latent generator shared by both offline batch benchmarking and live
    /// pull-based `Batch=4` streaming (`VoxCpm15Pipeline::synthesize_batch_stream`).
    ///
    /// Streams lane 0 live and flushes lanes `1..w-1` in strict sentence order, emitting an
    /// explicit [`BatchPatchEvent::SentenceEnd`] after every sentence (including empty ones).
    pub(crate) fn generate_latents_sentences_batch<F>(
        &self,
        ar_pool: &ClusterThreadPool,
        sentences: &[String],
        batch_size: usize,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        on_event: F,
    ) -> Result<(f64, f64, f64, f64, Vec<usize>), TtsError>
    where
        F: FnMut(BatchPatchEvent) -> Result<(), TtsError>,
    {
        self.generate_latents_sentences_batch_with_thermal(
            ar_pool,
            sentences,
            batch_size,
            cfg,
            cancel,
            None,
            None,
            on_event,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_latents_sentences_batch_with_thermal<F>(
        &self,
        ar_pool: &ClusterThreadPool,
        sentences: &[String],
        batch_size: usize,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        thermal_status: Option<&AtomicU8>,
        feedback: Option<&scheduler::PlaybackRunway>,
        mut on_event: F,
    ) -> Result<(f64, f64, f64, f64, Vec<usize>), TtsError>
    where
        F: FnMut(BatchPatchEvent) -> Result<(), TtsError>,
    {
        let batch_size = batch_size.clamp(1, 4);
        let h = self.dims.hidden_size;
        let enc_h = self.dims.enc_hidden_size;
        let dit_h = self.dims.dit_hidden_size;
        let mu_dim = if self.dims.is_v2 { 2 * dit_h } else { dit_h };
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;
        let fsq_dim = self.dims.fsq_latent_dim;

        let arena = StaticArena::new(8 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut dit_bufs = if self.feat_decoder.is_some() {
            Some(LocDiTBuffers::new(dit_h, p, d, self.dims.is_v2))
        } else {
            None
        };

        let active_prompt = self.resolve_active_prompt(cfg);

        // Reusable per-step batched scratch buffers (sized for max wave width = 4)
        let mut lm_hiddens_act = vec![0.0f32; 4 * h];
        let mut res_hiddens_act = vec![0.0f32; 4 * h];
        let mut dit_h1_act = vec![0.0f32; 4 * dit_h];
        let mut dit_h2_act = vec![0.0f32; 4 * dit_h];
        let mut mu_batch = vec![0.0f32; 4 * mu_dim];
        let mut prefix_batch = vec![0.0f32; 4 * pd];
        let mut noise_batch = vec![0.0f32; 4 * pd];
        let mut pred_patches = vec![0.0f32; 4 * pd];
        let mut pred_patches_next = vec![0.0f32; 4 * pd];
        let mut stop_tmp = vec![0.0f32; 4 * h];
        let mut enc_seq_batch = vec![0.0f32; 4 * (1 + p) * enc_h];
        let mut enc_cls_batch = vec![0.0f32; 4 * enc_h];
        let mut curr_embeds = vec![0.0f32; 4 * h];
        let mut next_lm_raw = vec![0.0f32; 4 * h];
        let mut fsq_latent_batch = vec![0.0f32; 4 * fsq_dim];
        let mut next_lm_hidden = vec![0.0f32; 4 * h];
        let mut res_cat_batch = vec![0.0f32; 4 * 2 * h];
        let mut res_in_batch = vec![0.0f32; 4 * h];
        let mut next_res_hidden = vec![0.0f32; 4 * h];
        let mut fsq_single = vec![0.0f32; fsq_dim];
        let mut enc_seq_single = vec![0.0f32; (1 + p) * enc_h];

        let mut prefill_ms = 0.0f64;
        let mut lm_ms = 0.0f64;
        let mut locdit_ms = 0.0f64;
        let mut locenc_ms = 0.0f64;
        let mut per_sentence_patches = vec![0usize; sentences.len()];
        let mut limited = None;

        let mut lm_session = self
            .external_lm
            .as_deref()
            .map(|lm| lm.acquire_session(cancel))
            .transpose()?;
        let mut positions = [0usize; 4];
        let mut cos = vec![0.; 4 * self.dims.head_dim];
        let mut sin = vec![0.; 4 * self.dims.head_dim];
        let mut planner = scheduler::WavePlanner::default();
        let mut wave_start = 0usize;
        while wave_start < sentences.len() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let runway = feedback.and_then(scheduler::PlaybackRunway::remaining);
            let w = planner.choose(&sentences[wave_start..], batch_size, runway);
            let wave_end = wave_start + w;
            let wave_clock = Instant::now();
            diagnostics::log(|| format!(
                "wave start={wave_start} width={w} runway={runway:?}"
            ));

            let mut base_kvs: Vec<KvCache> = Vec::with_capacity(w);
            let mut res_kvs: Vec<KvCache> = Vec::with_capacity(w);
            let mut lane_lm_hidden: Vec<Vec<f32>> = vec![vec![0.0f32; h]; w];
            let mut lane_res_hidden: Vec<Vec<f32>> = vec![vec![0.0f32; h]; w];
            let mut lane_prefix_cond: Vec<Vec<f32>> = vec![vec![0.0f32; pd]; w];
            let mut lane_latents: Vec<Vec<f32>> = vec![Vec::new(); w];
            let mut lane_rngs: Vec<RngState> = Vec::with_capacity(w);
            let mut lane_max_len: Vec<usize> = vec![0usize; w];
            let mut lane_finished: Vec<bool> = vec![false; w];
            let mut lane_patches_sent: Vec<usize> = vec![0usize; w];
            let mut active: Vec<usize> = Vec::with_capacity(w);

            // Stage 1: Per-sentence Prefill into independent (base_kv[b], res_kv[b])
            let t_pre = Instant::now();
            for b in 0..w {
                let global_idx = wave_start + b;
                let sentence = &sentences[global_idx];
                lane_rngs.push(RngState::new(cfg.seed.wrapping_add(global_idx as u64)));

                let Some(pre) = self.prefill_sentence(
                    ar_pool,
                    &arena,
                    sentence,
                    active_prompt,
                    cfg,
                    lm_session.as_deref_mut(),
                    &mut enc_seq_single,
                    &mut fsq_single,
                    &mut scratch,
                    cancel,
                )?
                else {
                    base_kvs.push(KvCache::new(self.dims.base_lm_layers, kv_dim, 64));
                    res_kvs.push(KvCache::new(self.dims.residual_lm_layers, kv_dim, 64));
                    lane_finished[b] = true;
                    continue;
                };

                if let Some(lm) = lm_session.as_deref_mut() {
                    if w > 1 {
                        lm.save_prefill_lane(b, pre.prefill_len, cancel)?;
                    }
                    positions[b] = pre.prefill_len;
                }
                lane_max_len[b] = pre.effective_max_len;
                lane_lm_hidden[b] = pre.lm_hidden;
                lane_res_hidden[b] = pre.res_hidden;
                lane_prefix_cond[b] = pre.prefix_cond;
                if pre.base_kv.len() < self.rope.max_seq && pre.effective_max_len > 0 {
                    active.push(b);
                } else {
                    lane_finished[b] = true;
                }
                base_kvs.push(pre.base_kv);
                res_kvs.push(pre.res_kv);
            }
            prefill_ms += t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut current_stream_lane = 0usize;
            let mut flush_stream = |current_stream_lane: &mut usize,
                                    lane_latents: &[Vec<f32>],
                                    lane_patches_sent: &mut [usize],
                                    lane_finished: &[bool]|
             -> Result<(), TtsError> {
                while *current_stream_lane < w {
                    let b = *current_stream_lane;
                    let global_idx = wave_start + b;
                    let ready = lane_latents[b].len() / pd;
                    while lane_patches_sent[b] < ready {
                        let idx = lane_patches_sent[b];
                        let slice = &lane_latents[b][idx * pd..(idx + 1) * pd];
                        on_event(BatchPatchEvent::Patch {
                            sentence_idx: global_idx,
                            patch: slice.to_vec(),
                        })?;
                        lane_patches_sent[b] += 1;
                    }
                    if lane_finished[b] {
                        on_event(BatchPatchEvent::SentenceEnd {
                            sentence_idx: global_idx,
                        })?;
                        *current_stream_lane += 1;
                    } else {
                        break;
                    }
                }
                Ok(())
            };

            // Flush any empty leading sentences immediately
            flush_stream(
                &mut current_stream_lane,
                &lane_latents,
                &mut lane_patches_sent,
                &lane_finished,
            )?;

            // Stage 2: Batched Patch Loop with Active-Lane Compaction
            let wave_max_steps = lane_max_len.iter().copied().max().unwrap_or(0);
            for step in 0..wave_max_steps {
                if active.is_empty() {
                    break;
                }
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                let pool = thermal::frame_pool(ar_pool, &mut limited, thermal_status);
                let cpu = self.cpu_backend(pool, &arena);
                let active_perf_hint = match thermal_status
                    .map(|s| ThermalLevel::from(s.load(Ordering::Acquire)))
                {
                    Some(t) if t >= ThermalLevel::Moderate => PerfHint::Eco,
                    _ => cfg.perf_hint,
                };
                let n_act = active.len();

                // 1. Batched mu_batch [n_act, mu_dim] via lm_to_dit_proj & res_to_dit_proj
                let t_proj = Instant::now();
                for (a, &b) in active.iter().enumerate() {
                    lm_hiddens_act[a * h..(a + 1) * h].copy_from_slice(&lane_lm_hidden[b]);
                    res_hiddens_act[a * h..(a + 1) * h].copy_from_slice(&lane_res_hidden[b]);
                    prefix_batch[a * pd..(a + 1) * pd].copy_from_slice(&lane_prefix_cond[b]);
                }
                self.lm_to_dit_proj.forward(
                    &cpu,
                    n_act,
                    &lm_hiddens_act[..n_act * h],
                    &mut dit_h1_act[..n_act * dit_h],
                );
                self.res_to_dit_proj.forward(
                    &cpu,
                    n_act,
                    &res_hiddens_act[..n_act * h],
                    &mut dit_h2_act[..n_act * dit_h],
                );
                for a in 0..n_act {
                    let h1 = &dit_h1_act[a * dit_h..(a + 1) * dit_h];
                    let h2 = &dit_h2_act[a * dit_h..(a + 1) * dit_h];
                    let dst = &mut mu_batch[a * mu_dim..(a + 1) * mu_dim];
                    if self.dims.is_v2 {
                        dst[..dit_h].copy_from_slice(h1);
                        dst[dit_h..2 * dit_h].copy_from_slice(h2);
                    } else {
                        for i in 0..dit_h {
                            dst[i] = h1[i] + h2[i];
                        }
                    }
                }
                lm_ms += t_proj.elapsed().as_secs_f64() * 1000.0;

                // 2. Per-lane deterministic noise + LocDiT (HTP B=4 -> HTP B=1 -> CPU)
                let t_dit = Instant::now();
                for (a, &b) in active.iter().enumerate() {
                    for v in noise_batch[a * pd..(a + 1) * pd].iter_mut() {
                        *v = lane_rngs[b].next_normal() * cfg.temperature;
                    }
                }
                let patch_steps = effective_patch_diffusion_steps(
                    step,
                    cfg.inference_timesteps,
                    self.dims.dit_mean_mode,
                );
                let solve_in = PatchSolveInput {
                    batch_size: n_act,
                    patch_size: p,
                    feat_dim: d,
                    mu: &mu_batch[..n_act * mu_dim],
                    prefix_cond: &prefix_batch[..n_act * pd],
                    init_noise: &noise_batch[..n_act * pd],
                    steps: patch_steps,
                    cfg_scale: cfg.cfg_value,
                    use_cfg_zero_star: cfg.use_cfg_zero_star,
                    perf_hint: active_perf_hint,
                };
                self.solve_loc_dit_patches(
                    pool,
                    &arena,
                    &solve_in,
                    dit_bufs.as_mut(),
                    &mut scratch,
                    &mut pred_patches[..n_act * pd],
                    cancel,
                )?;
                locdit_ms += t_dit.elapsed().as_secs_f64() * 1000.0;

                // 3. Store patches and evaluate StopPredictor BEFORE advancing LMs!
                for (a, &b) in active.iter().enumerate() {
                    let patch_slice = &pred_patches[a * pd..(a + 1) * pd];
                    lane_latents[b].extend_from_slice(patch_slice);
                    lane_prefix_cond[b].copy_from_slice(patch_slice);
                }

                let t_stop = Instant::now();
                let mut stop_flags = [false; 4];
                self.stop_predictor.should_stop_batch(
                    &cpu,
                    n_act,
                    &lm_hiddens_act[..n_act * h],
                    &mut stop_tmp,
                    &mut stop_flags,
                );
                lm_ms += t_stop.elapsed().as_secs_f64() * 1000.0;

                // Active-lane compaction
                let mut next_active_pairs: Vec<(usize, usize)> = Vec::with_capacity(n_act);
                let mut next_active: Vec<usize> = Vec::with_capacity(n_act);
                for (a, &b) in active.iter().enumerate() {
                    let hit_stop = step > cfg.min_len && stop_flags[a];
                    let hit_cap =
                        step + 1 >= lane_max_len[b] || base_kvs[b].len() + 1 >= self.rope.max_seq;
                    if hit_stop || hit_cap {
                        lane_finished[b] = true;
                    } else {
                        next_active_pairs.push((a, b));
                        next_active.push(b);
                    }
                }

                // Stream newly produced patches & flush completed lanes to AudioVAE!
                flush_stream(
                    &mut current_stream_lane,
                    &lane_latents,
                    &mut lane_patches_sent,
                    &lane_finished,
                )?;

                if next_active.is_empty() {
                    active.clear();
                    break;
                }
                let n_next = next_active.len();

                // 4. Batched LocEnc (HTP B=4 -> HTP B=1 -> CPU batched)
                let t_enc = Instant::now();
                for (j, &(old_a, _)) in next_active_pairs.iter().enumerate() {
                    pred_patches_next[j * pd..(j + 1) * pd]
                        .copy_from_slice(&pred_patches[old_a * pd..(old_a + 1) * pd]);
                }
                self.encode_patches(
                    pool,
                    &arena,
                    n_next,
                    &pred_patches_next[..n_next * pd],
                    active_perf_hint,
                    &mut enc_seq_batch,
                    &mut enc_cls_batch,
                    &mut scratch,
                    &mut curr_embeds[..n_next * h],
                    cancel,
                )?;
                locenc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;

                // 5. Batched LM step: base_lm -> FSQ -> fusion -> residual_lm
                let t_lm = Instant::now();
                if let Some(lm) = lm_session.as_deref_mut() {
                    for &b in &next_active {
                        let range = b * self.dims.head_dim..(b + 1) * self.dims.head_dim;
                        self.rope.fill_cos_sin_full(
                            positions[b],
                            &mut cos[range.clone()],
                            &mut sin[range],
                        );
                    }
                    if w == 1 {
                        lm.step_base(
                            &curr_embeds[..h],
                            positions[0],
                            &cos[..self.dims.head_dim],
                            &sin[..self.dims.head_dim],
                            active_perf_hint,
                            &mut next_lm_raw[..h],
                            cancel,
                        )?;
                    } else {
                        lm.decode_lanes(
                            &next_active,
                            &positions,
                            &curr_embeds[..n_next * h],
                            Some((&cos, &sin)),
                            active_perf_hint,
                            &mut next_lm_raw[..n_next * h],
                            cancel,
                        )?;
                    }
                } else {
                    let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                        TtsError::InvalidArgument(
                            "batched VoxCPM requires CPU base_lm (disable FullHtpVox2)".into(),
                        )
                    })?;
                    base_lm.decode_step_batch(
                        &cpu,
                        &self.rope,
                        &next_active,
                        &curr_embeds[..n_next * h],
                        &mut base_kvs,
                        &mut scratch,
                        &mut next_lm_raw[..n_next * h],
                        cancel,
                    )?;
                }
                self.fsq_layer.forward_batch(
                    &cpu,
                    n_next,
                    &next_lm_raw[..n_next * h],
                    &mut fsq_latent_batch,
                    &mut next_lm_hidden[..n_next * h],
                );
                if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                    for j in 0..n_next {
                        let dst = &mut res_cat_batch[j * 2 * h..(j + 1) * 2 * h];
                        dst[..h].copy_from_slice(&next_lm_hidden[j * h..(j + 1) * h]);
                        dst[h..2 * h].copy_from_slice(&curr_embeds[j * h..(j + 1) * h]);
                    }
                    fusion_proj.forward(
                        &cpu,
                        n_next,
                        &res_cat_batch[..n_next * 2 * h],
                        &mut res_in_batch[..n_next * h],
                    );
                } else {
                    for i in 0..n_next * h {
                        res_in_batch[i] = next_lm_hidden[i] + curr_embeds[i];
                    }
                }
                if let Some(lm) = lm_session.as_deref_mut() {
                    if w == 1 {
                        lm.step_res(
                            &res_in_batch[..h],
                            positions[0],
                            active_perf_hint,
                            &mut next_res_hidden[..h],
                            cancel,
                        )?;
                    } else {
                        lm.decode_lanes(
                            &next_active,
                            &positions,
                            &res_in_batch[..n_next * h],
                            None,
                            active_perf_hint,
                            &mut next_res_hidden[..n_next * h],
                            cancel,
                        )?;
                    }
                    for &b in &next_active {
                        positions[b] += 1;
                    }
                } else {
                    let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                        TtsError::InvalidArgument(
                            "batched VoxCPM requires CPU residual_lm (disable FullHtpVox2)".into(),
                        )
                    })?;
                    residual_lm.decode_step_batch(
                        &cpu,
                        &self.rope,
                        &next_active,
                        &res_in_batch[..n_next * h],
                        &mut res_kvs,
                        &mut scratch,
                        &mut next_res_hidden[..n_next * h],
                        cancel,
                    )?;
                }
                for (j, &b) in next_active.iter().enumerate() {
                    lane_lm_hidden[b].copy_from_slice(&next_lm_hidden[j * h..(j + 1) * h]);
                    lane_res_hidden[b].copy_from_slice(&next_res_hidden[j * h..(j + 1) * h]);
                }
                lm_ms += t_lm.elapsed().as_secs_f64() * 1000.0;

                active = next_active;
            }

            // Mark any remaining lanes finished (e.g. if wave_max_steps reached) & flush all
            for f in lane_finished.iter_mut() {
                *f = true;
            }
            flush_stream(
                &mut current_stream_lane,
                &lane_latents,
                &mut lane_patches_sent,
                &lane_finished,
            )?;

            for b in 0..w {
                per_sentence_patches[wave_start + b] = lane_latents[b].len() / pd;
            }
            let elapsed = wave_clock.elapsed().as_secs_f64();
            planner.observe(&sentences[wave_start..wave_end], elapsed);
            diagnostics::log(|| format!("wave queued end={wave_end} elapsed={elapsed:.3}"));
            wave_start = wave_end;
        }

        Ok((prefill_ms, lm_ms, locdit_ms, locenc_ms, per_sentence_patches))
    }
}

/// Minimum decode slots preserved when adding a delivery control tag on a static HTP LM KV window.
pub(crate) const MIN_HTP_CONTROL_DECODE_HEADROOM: usize = 64;

/// Encode `({control})` + spoken `sentence` tokens for a VoxCPM2 reference-isolated prefill,
/// dynamically shrinking or dropping `control_tokens` on static HTP LM windows (`ext_lm_max_seq`)
/// so manual, saved-clone, AutoProsody, and batch control prefixes can never overflow prefill or
/// starve decode headroom (`>= 64` slots).
pub(crate) fn resolve_ref_controlled_prompt_tokens(
    tokenizer: &VoxCpmTokenizer,
    ref_len: usize,
    sentence: &str,
    style_control: Option<&str>,
    rope_max_seq: usize,
    ext_lm_max_seq: Option<usize>,
) -> (Vec<u32>, Vec<u32>, usize) {
    let Some(raw) = style_control else {
        let (target_tokens, target_text_len) = tokenizer.encode_tts_prompt(sentence);
        return (Vec::new(), target_tokens, target_text_len);
    };
    let (after_tokens, after_text_len) = tokenizer.encode_tts_prompt_after_control(sentence);
    let base_budget = match ext_lm_max_seq {
        Some(m) if m <= 256 => crate::style::MAX_COMPACT_DELIVERY_PROMPT_TOKENS,
        _ => crate::style::MAX_CONTROL_PROMPT_TOKENS,
    };
    let effective_budget = match ext_lm_max_seq {
        Some(max_seq) => {
            let limit = max_seq.min(rope_max_seq);
            let reserved = ref_len
                .saturating_add(2)
                .saturating_add(after_tokens.len())
                .saturating_add(MIN_HTP_CONTROL_DECODE_HEADROOM);
            base_budget.min(limit.saturating_sub(reserved))
        }
        None => base_budget,
    };
    let control_tokens = tokenizer.encode_control_tag_with_budget(raw, effective_budget);
    if control_tokens.is_empty() {
        let (target_tokens, target_text_len) = tokenizer.encode_tts_prompt(sentence);
        (Vec::new(), target_tokens, target_text_len)
    } else {
        (control_tokens, after_tokens, after_text_len)
    }
}

/// Encode cold-start (no `active_prompt`) text tokens for VoxCPM.
///
/// On VoxCPM2 (`is_v2 == true`), when `style_control` sanitizes and tokenizes to non-empty
/// control tokens, formats VoxCPM2's native Voice Design sequence `[({control}), text..., 101]`
/// while returning only the spoken `target_text_len` so `effective_max_len` and badcase ratios
/// are never inflated by control tokens.
pub(crate) fn encode_cold_start_prompt_tokens(
    tokenizer: &VoxCpmTokenizer,
    is_v2: bool,
    sentence: &str,
    style_control: Option<&str>,
) -> (Vec<u32>, usize) {
    if is_v2 {
        if let Some(raw) = style_control {
            let control_tokens = tokenizer.encode_control_tag(raw);
            if !control_tokens.is_empty() {
                let (target_tokens, target_text_len) =
                    tokenizer.encode_tts_prompt_after_control(sentence);
                let mut prompt_tokens =
                    Vec::with_capacity(control_tokens.len() + target_tokens.len());
                prompt_tokens.extend_from_slice(&control_tokens);
                prompt_tokens.extend_from_slice(&target_tokens);
                return (prompt_tokens, target_text_len);
            }
        }
    }
    tokenizer.encode_tts_prompt(sentence)
}

/// Validate `prefill_len` against both CPU RoPE (`rope_max_seq`) and optional HTP static KV
/// (`ext_lm_max_seq`), guaranteeing `prefill_len + 1 < max_seq`, and compute `effective_max_len`
/// from `target_text_len` (excluding control/ref prefix tokens).
pub(crate) fn compute_prefill_effective_max_len(
    prefill_len: usize,
    target_text_len: usize,
    cfg: &VoxCpmGenerateConfig,
    rope_max_seq: usize,
    ext_lm_max_seq: Option<usize>,
) -> Result<usize, TtsError> {
    let cap =
        ((target_text_len.max(1) as f32) * cfg.retry_badcase_ratio_threshold + 10.0) as usize;
    let base = cap.min(cfg.max_len).max(cfg.min_len + 1);
    if let Some(max_seq) = ext_lm_max_seq {
        let limit = max_seq.min(rope_max_seq);
        if prefill_len + 1 >= limit {
            return Err(TtsError::InvalidArgument(format!(
                "VoxCPM HTP LM prefill_len={prefill_len} exceeds static KV max_seq={limit}"
            )));
        }
        return Ok(base.min(limit - prefill_len));
    }
    if prefill_len + 1 >= rope_max_seq {
        return Err(TtsError::InvalidArgument(format!(
            "VoxCPM prefill_len={prefill_len} exceeds RoPE max_seq={rope_max_seq}"
        )));
    }
    Ok(base.min(rope_max_seq - prefill_len))
}

/// Cold-start onset precision boost (`2b`): patches 0 and 1 start from zero `prefix_cond` and
/// carry sentence-initial voiceless fricatives / plosives. When running standard Euler CFM
/// (`!dit_mean_mode`) at fast steady-state step counts (e.g. `base_steps = 6`), elevate the first
/// 2 patches to the official 10-step diffusion precision; steady patches (`step >= 2`) keep
/// `base_steps`.
#[inline]
pub(crate) fn effective_patch_diffusion_steps(
    step: usize,
    base_steps: usize,
    dit_mean_mode: bool,
) -> usize {
    if !dit_mean_mode && step < 2 && base_steps >= 4 {
        base_steps.max(10)
    } else {
        base_steps
    }
}

/// Guard against empty target text where `encode_tts_prompt` still appends `VOXCPM15_AUDIO_START_TOKEN`.
#[inline]
pub(crate) fn is_empty_prompt_tokens(target_tokens: &[u32], target_text_len: usize) -> bool {
    target_text_len == 0 || target_tokens.is_empty()
}

pub(crate) enum BatchPatchEvent {
    Patch { sentence_idx: usize, patch: Vec<f32> },
    /// Reset AudioVAE/resampler between sub-segments of the same caller sentence without closing it.
    SegmentBreak { sentence_idx: usize },
    SentenceEnd { sentence_idx: usize },
}

#[cfg(test)]
mod onset_step_tests {
    use super::effective_patch_diffusion_steps;

    #[test]
    fn boosts_first_two_patches_in_standard_euler_mode() {
        assert_eq!(effective_patch_diffusion_steps(0, 6, false), 10);
        assert_eq!(effective_patch_diffusion_steps(1, 6, false), 10);
        assert_eq!(effective_patch_diffusion_steps(2, 6, false), 6);
        assert_eq!(effective_patch_diffusion_steps(10, 6, false), 6);
        assert_eq!(effective_patch_diffusion_steps(0, 12, false), 12);
    }

    #[test]
    fn does_not_boost_mean_mode_or_tiny_step_counts() {
        assert_eq!(effective_patch_diffusion_steps(0, 6, true), 6);
        assert_eq!(effective_patch_diffusion_steps(1, 6, true), 6);
        assert_eq!(effective_patch_diffusion_steps(0, 2, false), 2);
        assert_eq!(effective_patch_diffusion_steps(0, 3, false), 3);
    }
}

