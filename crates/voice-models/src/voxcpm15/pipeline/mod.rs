//! Vox streaming orchestration. AR and AudioVAE own independent thread pools.
//! The bounded patch channel preserves ordering across sentence boundaries.

mod anchor;
mod batch;
mod custom_voices;
mod pause_policy;
mod resident;
#[cfg(test)]
mod tests;

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use voice_contract::{
    CancelToken, ModelSource, ProsodyControlIntent, ProsodyRequest, ProsodyResolver,
    SynthesisRequest, ThermalLevel, TtsError, VoiceInfo, AUDIO_BYTES_PER_SAMPLE,
    AUDIO_SAMPLE_RATE,
};
use voice_hal::dsp::{
    f32_to_pcm16_le_with_gain_limit, scale_pause_ms, SonicStreamScaler, StreamingSilenceTrimmer,
};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile, RepackCache};

pub(crate) use anchor::{assess_anchor_waveform_health, VoiceAnchorMode};
use anchor::{
    canonical_anchor_text, prepare_design_anchor, synthesize_and_normalize_cold_anchor,
    ColdAnchorOutput, ColdAnchorPolicy, CANONICAL_BUILTIN_ANCHOR_SEED,
};
pub(crate) use batch::batch_alignment_segments;
use custom_voices::{compile_anchor_wav_to_v2_patches, resolve_custom_voice_prompt};
pub(crate) use pause_policy::{effective_pause_scale_rate, select_sentence_control_for_mode};
use resident::{
    ensure_prompt_embeds_cached, recover_prepared_resident, BuiltinAnchorGate, PreparedVox,
};
use super::accel::{resolve_voxcpm_accel_bundle, VoxCpmHtpBundle};
use super::audio_vae::AudioVaeStage;
use super::audio_vae_encoder::AudioVaeEncoder;
use super::voice_cache::save_vcache;
use super::{
    prompt_cache_key, StreamingResampler, VoxCpm15Dims, VoxCpm15Engine, VoxCpmGenerateConfig,
    VoxCpmSharedCache, VoxCpmVoicePrompt, VOCODER_JOB_QUEUE_CAPACITY,
};
use voice_runtime::accel::{
    parse_android_staged_manifest, AccelOffloadConfig, AccelPolicy, PerfHint,
};
use voice_runtime::decoder::{DecoderFactory, DecoderSession};
use voice_runtime::diagnostics;
use voice_runtime::observation::{self, enter, Phase};
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::profile::{Stage, StageTimer};
use voice_runtime::stream::{
    StreamItem, StreamSender, WorkerPcmStream, WorkerPermit, STREAM_CHANNEL_CAPACITY,
};
use voice_runtime::thermal;
use voice_runtime::{
    LoadedModel, MemoryFootprint, ModelFactory, ModelLoadConfig, ModelLoadRequest, NpuPolicy,
    ResidencyState, VocoderPrecision, INTER_SENTENCE_PAUSE_MS,
};
use crate::text_frontend::{split_with_ranges_budget, ChunkBudget};
use crate::voice_store::{
    is_valid_builtin_anchor_id, is_valid_custom_voice_id, load_builtin_anchor_wav, now_epoch_ms,
    sanitize_voice_display_name, save_builtin_anchor_wav_atomic, AnchorOrigin, AnchorTranscript,
    StoredVoiceMeta, VoiceAnchor, ANCHOR_SCHEMA_VERSION, ANCHOR_WAV_EXTENSION,
};
use crate::{
    BatchSynthesisPipeline, PcmStream, PipelineDiagnostics, StyleControlPipeline, VoiceAnchorStore,
    VoicePipeline,
};

/// Load-time telemetry for `VoxCpm15Pipeline`.
#[derive(Debug, Clone)]
pub struct VoxCpmLoadStats {
    pub open_ms: f64,
    pub repack_ms: f64,
    pub repack_cache_hit: bool,
    pub dims: VoxCpm15Dims,
}

/// VoxCPM 1.5 and 2 stream mono PCM16. The public C contract uses 24 kHz.
/// Consumers that query the final rate may select native output before synthesis.
pub struct VoxCpm15Pipeline {
    output_hz: u32,
    decoder_factory: Option<DecoderFactory<[f32]>>,
    container: Arc<QttsContainer>,
    repack: Arc<RepackCache>,
    repack_bytes: u64,
    prepared: Arc<std::sync::RwLock<Option<Arc<PreparedVox>>>>,
    residency: AtomicU8,
    residency_lock: std::sync::Mutex<()>,
    npu_only: bool,
    cache_dir: PathBuf,
    accel_cfg: AccelOffloadConfig,
    staged_backends: Option<Vec<(String, PathBuf)>>,
    npu_reinit_attempts: Arc<std::sync::atomic::AtomicUsize>,
    htp_perf_hint: PerfHint,
    vocoder_precision: VocoderPrecision,
    thermal_status: Option<Arc<AtomicU8>>,
    shared: Arc<VoxCpmSharedCache>,
    profile: DeviceProfile,
    voices: Vec<VoiceInfo>,
    has_audio_encoder: bool,
    voices_dir: Arc<std::sync::RwLock<Option<PathBuf>>>,
    custom_voices: std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_digests: Arc<std::sync::RwLock<HashMap<String, [u8; 16]>>>,
    custom_voice_lock: std::sync::Mutex<()>,
    builtin_anchor_lock: Arc<BuiltinAnchorGate>,
    encode_gate: Arc<BuiltinAnchorGate>,
    pub load_stats: VoxCpmLoadStats,
}

impl VoxCpm15Pipeline {
    /// Select decoder-rate PCM before sharing the pipeline with stream workers.
    #[must_use]
    pub fn with_native_output(mut self) -> Self {
        self.output_hz = self.load_stats.dims.sample_rate;
        self
    }

    /// Replace AudioVAE for new Rust streams. Input is time-major latent vectors.
    /// Return native-rate mono samples before resampling or time scaling.
    pub fn with_decoder_factory(mut self, factory: DecoderFactory<[f32]>) -> Self {
        self.decoder_factory = Some(factory);
        self
    }

    /// Subscribe service streams to thermal changes. Standalone callers retain their snapshot.
    pub fn with_thermal_status(mut self, status: Arc<AtomicU8>) -> Self {
        self.thermal_status = Some(status);
        self
    }

    pub fn load(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::load_with_config(source, cache_dir, profile, &ModelLoadConfig::default())
    }

    pub fn load_with_config(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        let t_open = Instant::now();
        let container = Arc::new(QttsContainer::open(source)?);
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        Self::from_container_with_open_ms(container, open_ms, cache_dir, profile, config)
    }

    pub fn from_container(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_config(container, cache_dir, profile, &ModelLoadConfig::default())
    }

    pub fn from_container_with_config(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_open_ms(container, 0.0, cache_dir, profile, config)
    }

    fn from_container_with_open_ms(
        container: Arc<QttsContainer>,
        open_ms: f64,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        let t_repack = Instant::now();
        let repack = Arc::new(container.open_or_build_repack_cache(cache_dir, profile.isa_tier)?);
        let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;
        let repack_cache_hit = repack.was_cache_hit();
        let repack_bytes = std::fs::metadata(repack.path())
            .map(|m| m.len())
            .unwrap_or(0);

        // Eagerly parse 73K-vocab tokenizer ONCE and validate all tensors so broken bundles fail fast.
        let shared = Arc::new(VoxCpmSharedCache::from_qtts(&container)?);

        // Opt-in accelerator plugin path:
        // - `AccelPolicy::CpuOnly` skips plugins and staged manifest inspection completely.
        // - Explicit `config.accel.plugin_dir` (CLI / host tests) uses `graph_dir` or `plugin_dir`.
        // - Android auto-discovery (`plugin_dir.is_none()`) is strictly gated on a committed
        //   `.accel_staged_manifest` inside `cache_dir`; if missing, incomplete, or in
        //   `cpu_fallback/`, zero `dlopen`/`probe` is executed (staying cleanly on `CpuOnly`).
        let dims_preview = VoxCpm15Dims::from_qtts(&container)?;
        let vocoder_precision = config.vocoder_precision.unwrap_or(VocoderPrecision::Auto);
        let mut accel_cfg = config.accel.clone();
        let mut staged_backends: Option<Vec<(String, std::path::PathBuf)>> = None;
        if accel_cfg.policy != AccelPolicy::CpuOnly && accel_cfg.plugin_dir.is_none() {
            if let Some(backends) = parse_android_staged_manifest(cache_dir) {
                accel_cfg.plugin_dir = voice_hal::plugin_abi::discover_sibling_plugin_dir();
                staged_backends = Some(backends);
            }
        }
        let htp_perf_hint = accel_cfg.initial_perf_hint;
        let htp_bundle = if dims_preview.is_v2 {
            resolve_voxcpm_accel_bundle(
                &profile,
                cache_dir,
                container.model_fingerprint,
                true,
                dims_preview.dit_mean_mode,
                &accel_cfg,
                staged_backends.as_deref(),
            )
        } else {
            VoxCpmHtpBundle::cpu_only()
        };
        let npu_only = container
            .metadata
            .model_config
            .get("npu_only")
            .and_then(|v| v.as_bool())
            == Some(true);
        let htp_health = Arc::clone(&htp_bundle.health);
        // Fail fast: verify full AudioVAE encoder weights before enabling persistent cloning/design.
        let has_audio_encoder =
            dims_preview.is_v2 && AudioVaeEncoder::load(&container, &dims_preview).is_ok();
        let mut voices = container.voices();
        let prepared = PreparedVox::try_new(
            (Arc::clone(&container), Arc::clone(&repack), htp_health),
            |(model, cache, _)| {
                VoxCpm15Engine::load_with_bundle_and_precision(
                    model,
                    cache,
                    profile.isa_tier,
                    &shared,
                    &htp_bundle,
                    vocoder_precision,
                )
            },
        )?;
        let dims = prepared.borrow_dependent().dims.clone();
        if voices.is_empty() {
            let display_name = if dims.is_v2 {
                "VoxCPM2 默认音色 (48kHz)"
            } else {
                "VoxCPM 1.5 默认音色 (44.1kHz)"
            };
            voices.push(VoiceInfo {
                voice_id: "voxcpm_default".into(),
                display_name: display_name.into(),
                language_tag: "zh-CN".into(),
                preview_text: "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。".into(),
            });
        }
        let load_stats = VoxCpmLoadStats {
            open_ms,
            repack_ms,
            repack_cache_hit,
            dims,
        };

        Ok(Self {
            output_hz: AUDIO_SAMPLE_RATE,
            decoder_factory: None,
            container,
            repack,
            repack_bytes,
            prepared: Arc::new(std::sync::RwLock::new(Some(Arc::new(prepared)))),
            residency: AtomicU8::new(ResidencyState::Active as u8),
            residency_lock: std::sync::Mutex::new(()),
            npu_only,
            cache_dir: cache_dir.to_path_buf(),
            accel_cfg,
            staged_backends,
            npu_reinit_attempts: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            htp_perf_hint,
            vocoder_precision,
            thermal_status: None,
            shared,
            profile,
            voices,
            has_audio_encoder,
            voices_dir: Arc::new(std::sync::RwLock::new(None)),
            custom_voices: std::sync::RwLock::new(Vec::new()),
            custom_digests: Arc::new(std::sync::RwLock::new(HashMap::new())),
            custom_voice_lock: std::sync::Mutex::new(()),
            builtin_anchor_lock: Arc::new(BuiltinAnchorGate::new()),
            encode_gate: Arc::new(BuiltinAnchorGate::new()),
            load_stats,
        })
    }

    /// Deterministically lock a built-in voice to a canonical neutral anchor prompt before
    /// sentence #0 (shared by BOTH single-stream and batched B=4 synthesis).
    ///
    /// - Fast path (0ms): returns any prompt already cached in `shared` (including disk-loaded
    ///   anchors from `set_voices_dir`), lazily pre-encoding `LocEnc` embeddings once if needed.
    /// - Slow path (first-ever run): serializes on `builtin_anchor_lock` with double-checked lookup,
    ///   synthesizes the voice's canonical neutral sentence (`control_prompt: None`, deterministic
    ///   seed, `prompt: None`), caps patches to the architecture's prefix ceiling, canonicalizes
    ///   to exact `f16` values, pre-encodes `LocEnc` embeddings, publishes to `shared` (first-writer
    ///   wins), and persists atomically to `<voices_dir>/anchors/<voice_id>.bbvoice` (best-effort).
    /// - Never accepts `custom_*` voice IDs, and never publishes/persists a partial anchor on cancel.
    #[allow(clippy::too_many_arguments)]
    fn ensure_builtin_prompt_locked(
        voice: &VoiceInfo,
        container: &QttsContainer,
        cache_dir: &Path,
        has_audio_encoder: bool,
        eng: &VoxCpm15Engine,
        ar_pool: &ClusterThreadPool,
        shared: &VoxCpmSharedCache,
        voices_dir: &std::sync::RwLock<Option<PathBuf>>,
        builtin_anchor_lock: &BuiltinAnchorGate,
        encode_gate: &BuiltinAnchorGate,
        perf_hint: PerfHint,
        thermal_status: Option<&AtomicU8>,
        cancel: &CancelToken,
    ) -> Result<(u64, VoxCpmVoicePrompt), TtsError> {
        if is_valid_custom_voice_id(&voice.voice_id) {
            return Err(TtsError::UnknownVoice(voice.voice_id.clone()));
        }
        if let Some((ver, mut prompt)) = shared.get_prompt_snapshot(&voice.voice_id) {
            ensure_prompt_embeds_cached(
                &voice.voice_id,
                ver,
                &mut prompt,
                eng,
                ar_pool,
                shared,
                perf_hint,
                cancel,
            )?;
            return Ok((ver, prompt));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let _anchor_guard = builtin_anchor_lock.lock_cancellable(cancel)?;
        // Double-checked lookup inside lock so concurrent cold starts never duplicate work.
        if let Some((ver, mut prompt)) = shared.get_prompt_snapshot(&voice.voice_id) {
            ensure_prompt_embeds_cached(
                &voice.voice_id,
                ver,
                &mut prompt,
                eng,
                ar_pool,
                shared,
                perf_hint,
                cancel,
            )?;
            return Ok((ver, prompt));
        }

        let dir_opt = voices_dir.read().unwrap_or_else(|e| e.into_inner()).clone();
        // If a canonical built-in WAV already exists on disk, compile/rebuild from it (L2 -> AudioVaeEncoder).
        if eng.dims.is_v2 && has_audio_encoder {
            if let Some(ref dir) = dir_opt {
                if let Ok(Some(anchor)) = load_builtin_anchor_wav(dir, &voice.voice_id) {
                    let ref_patches = compile_anchor_wav_to_v2_patches(
                        cache_dir,
                        container,
                        &eng.dims,
                        ar_pool,
                        encode_gate,
                        &anchor,
                        cancel,
                    )?;
                    let cached_embeds =
                        eng.preencode_prompt_patches(ar_pool, &ref_patches, perf_hint, cancel)?;
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let origin = match anchor.meta.origin {
                        AnchorOrigin::Unknown => AnchorOrigin::Bundled,
                        known => known,
                    };
                    let vp = VoxCpmVoicePrompt {
                        origin,
                        prompt_text: String::new(),
                        prompt_patches: ref_patches,
                        cached_feat_embeds: Some(cached_embeds),
                        encoder_normalized: true,
                    };
                    let Some((ver, mut winning, inserted)) =
                        shared.publish_prompt_inserted(&voice.voice_id, vp)
                    else {
                        return Err(TtsError::UnknownVoice(voice.voice_id.clone()));
                    };
                    if !inserted {
                        ensure_prompt_embeds_cached(
                            &voice.voice_id,
                            ver,
                            &mut winning,
                            eng,
                            ar_pool,
                            shared,
                            perf_hint,
                            cancel,
                        )?;
                    }
                    return Ok((ver, winning));
                }
            }
        }

        let ref_text = canonical_anchor_text(voice);
        let max_lock_patches = if eng.dims.is_v2 {
            super::VOXCPM2_REF_PREFIX_MAX_PATCHES
        } else if eng.execution_profile().offloads_lm() {
            36
        } else {
            64
        };
        let t_anchor = Instant::now();
        let ColdAnchorOutput {
            patches: ref_patches,
            pcm_i16: pcm_i16_opt,
            stopped,
            encoder_normalized,
        } = synthesize_and_normalize_cold_anchor(
            &ref_text,
            None,
            ColdAnchorPolicy::FailOpen,
            CANONICAL_BUILTIN_ANCHOR_SEED,
            max_lock_patches,
            container,
            has_audio_encoder,
            eng,
            ar_pool,
            encode_gate,
            perf_hint,
            thermal_status,
            cancel,
        )?;
        let cached_embeds =
            eng.preencode_prompt_patches(ar_pool, &ref_patches, perf_hint, cancel)?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let vp = VoxCpmVoicePrompt {
            origin: AnchorOrigin::ColdGen,
            prompt_text: if eng.dims.is_v2 {
                String::new()
            } else {
                ref_text.clone()
            },
            prompt_patches: ref_patches,
            cached_feat_embeds: Some(cached_embeds),
            encoder_normalized,
        };
        let Some((ver, mut winning_prompt, inserted)) =
            shared.publish_prompt_inserted(&voice.voice_id, vp)
        else {
            return Err(TtsError::UnknownVoice(voice.voice_id.clone()));
        };
        if !inserted {
            ensure_prompt_embeds_cached(
                &voice.voice_id,
                ver,
                &mut winning_prompt,
                eng,
                ar_pool,
                shared,
                perf_hint,
                cancel,
            )?;
            return Ok((ver, winning_prompt));
        }

        // Only persist a built-in anchor WAV when encoder-rebuildable on VoxCPM2 with healthy PCM.
        let mut persisted = false;
        if eng.dims.is_v2 && has_audio_encoder && encoder_normalized {
            if let (Some(dir), Some(pcm_i16)) = (dir_opt, pcm_i16_opt) {
                if is_valid_builtin_anchor_id(&voice.voice_id)
                    && !crate::voice_store::builtin_anchors_dir(&dir)
                        .join(format!("{}.{ANCHOR_WAV_EXTENSION}", voice.voice_id))
                        .exists()
                {
                    let display_name = sanitize_voice_display_name(&voice.display_name)
                        .unwrap_or_else(|| voice.voice_id.clone());
                    let language_tag = if voice.language_tag.trim().is_empty() {
                        "zh-CN".to_owned()
                    } else {
                        voice.language_tag.clone()
                    };
                    let transcript = stopped.then(|| AnchorTranscript {
                        text: ref_text.clone(),
                        language_tag: language_tag.clone(),
                        confirmed: true,
                    });
                    let anchor = VoiceAnchor {
                        meta: StoredVoiceMeta {
                            schema_version: ANCHOR_SCHEMA_VERSION,
                            origin: AnchorOrigin::ColdGen,
                            voice_id: voice.voice_id.clone(),
                            display_name,
                            language_tag,
                            preview_text: ref_text,
                            created_at_ms: now_epoch_ms(),
                            transcript,
                        },
                        sample_rate: eng.dims.sample_rate,
                        pcm_i16,
                    };
                    if save_builtin_anchor_wav_atomic(&dir, &anchor).is_ok() {
                        save_vcache(
                            cache_dir,
                            &container.model_fingerprint,
                            &anchor.content_digest(),
                            eng.dims.patch_size,
                            eng.dims.feat_dim,
                            &winning_prompt.prompt_patches,
                        );
                        persisted = true;
                    }
                }
            }
        }
        let anchor_ms = t_anchor.elapsed().as_secs_f64() * 1000.0;
        diagnostics::log(|| {
            format!(
                "stage=builtin_anchor_locked voice={} patches={} stopped={stopped} persisted={persisted} ms={anchor_ms:.1}",
                voice.voice_id,
                winning_prompt.prompt_patches.len(),
            )
        });
        Ok((ver, winning_prompt))
    }
}

fn send_item_cancellable(tx: &StreamSender, item: StreamItem, cancel: &CancelToken) -> bool {
    tx.send(item, cancel).is_ok()
}

/// Synchronously validate `voice_id` and snapshot its current `VoxCpmVoicePrompt` while holding
/// `custom_voices` (preserving the `custom_voices -> shared.prompts` lock order).
///
/// - Under [`VoiceAnchorMode::LockedVoice`] (normal synthesis & batch4), ALWAYS keys directly by
///   `voice_id` so built-in voices keep their locked base anchor even when modulated by a style
///   delivery prompt (`brisk`, `calm_low`, etc.).
/// - Under [`VoiceAnchorMode::VoiceDesignPreview`], non-custom voices use an isolated style-scoped
///   key via [`prompt_cache_key`]; custom voice IDs still key directly by `voice_id`.
/// - If `voice_id` is a custom voice ID whose prompt is missing (e.g. concurrently deleted or
///   unloaded), returns `Err(TtsError::UnknownVoice)` instead of synthesizing a random speaker.
pub(crate) fn snapshot_voice_prompt(
    builtin_voices: &[VoiceInfo],
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    shared: &VoxCpmSharedCache,
    voice_id: &str,
    anchor_mode: VoiceAnchorMode,
    design_control: Option<&str>,
) -> Result<(String, Option<(u64, VoxCpmVoicePrompt)>), TtsError> {
    let is_custom = is_valid_custom_voice_id(voice_id);
    let cache_key = match anchor_mode {
        VoiceAnchorMode::LockedVoice | VoiceAnchorMode::PublicCheck => voice_id.to_owned(),
        VoiceAnchorMode::VoiceDesignPreview => {
            prompt_cache_key(voice_id, is_custom, design_control)
        }
    };
    if !is_custom && builtin_voices.iter().any(|voice| voice.voice_id == voice_id) {
        let prompt = shared.get_prompt_snapshot(&cache_key);
        return Ok((cache_key, prompt));
    }
    let customs = custom_voices.read().unwrap_or_else(|e| e.into_inner());
    let exists = customs.iter().any(|voice| voice.voice_id == voice_id)
        || builtin_voices.iter().any(|voice| voice.voice_id == voice_id);
    if !exists {
        return Err(TtsError::UnknownVoice(voice_id.to_owned()));
    }
    let prompt = shared.get_prompt_snapshot(&cache_key);
    if is_custom && prompt.is_none() {
        return Err(TtsError::UnknownVoice(voice_id.to_owned()));
    }
    Ok((cache_key, prompt))
}

impl VoxCpm15Pipeline {
    /// Shared pull-mode streaming synthesis worker used by both normal locked-voice synthesis
    /// ([`VoiceAnchorMode::LockedVoice`]) and explicit unsaved Voice Design previews
    /// ([`VoiceAnchorMode::VoiceDesignPreview`]).
    #[allow(clippy::too_many_arguments)]
    fn synthesize_stream_inner(
        &self,
        req: SynthesisRequest,
        intent: ProsodyControlIntent,
        prosody: Option<Arc<dyn ProsodyResolver>>,
        anchor_mode: VoiceAnchorMode,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let started = Instant::now();
        let checking = anchor_mode == VoiceAnchorMode::PublicCheck;
        let text = req.text.trim().to_owned();
        if text.is_empty() {
            return Err(TtsError::InvalidArgument("text must not be empty".into()));
        }

        let (fallback_control, active_prosody) = match intent {
            ProsodyControlIntent::ManualOverride(c) => (
                if self.load_stats.dims.is_v2 {
                    c.as_deref().and_then(crate::style::sanitize_control_prompt)
                } else {
                    None
                },
                None,
            ),
            ProsodyControlIntent::FollowSettings { fallback_control } => (
                if self.load_stats.dims.is_v2 {
                    fallback_control
                        .as_deref()
                        .and_then(crate::style::sanitize_control_prompt)
                } else {
                    None
                },
                if self.load_stats.dims.is_v2 {
                    prosody
                } else {
                    None
                },
            ),
        };
        static STREAM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let stream_id = STREAM_SEQ.fetch_add(1, Ordering::Relaxed);
        let speech_rate = req.clamped_rate();
        let voice_id = req.voice_id;
        let is_custom_voice = is_valid_custom_voice_id(&voice_id);
        let anchor_mode = if is_custom_voice {
            VoiceAnchorMode::LockedVoice
        } else {
            anchor_mode
        };
        // Never allow AutoProsody to inject per-sentence tags on top of a baked Voice Design preview.
        let active_prosody = if anchor_mode == VoiceAnchorMode::VoiceDesignPreview {
            None
        } else {
            active_prosody
        };
        let builtin_voice_info = if !is_custom_voice {
            self.voices.iter().find(|v| v.voice_id == voice_id).cloned()
        } else {
            None
        };
        let (prompt_key, initial_prompt) = match snapshot_voice_prompt(
            &self.voices,
            &self.custom_voices,
            &self.shared,
            &voice_id,
            anchor_mode,
            fallback_control.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(TtsError::UnknownVoice(_))
                if is_custom_voice
                    && self
                        .custom_digests
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains_key(&voice_id) =>
            {
                (voice_id.clone(), None)
            }
            Err(e) => return Err(e),
        };
        let decoder_factory = self.decoder_factory.clone();
        let prepared = Arc::clone(&self.prepared);
        let npu_only = self.npu_only;
        let cache_dir = self.cache_dir.clone();
        let accel_cfg = self.accel_cfg.clone();
        let staged_backends = self.staged_backends.clone();
        let npu_reinit_attempts = Arc::clone(&self.npu_reinit_attempts);
        let htp_perf_hint = self.htp_perf_hint;
        let vocoder_precision = self.vocoder_precision;
        let shared = Arc::clone(&self.shared);
        let voices_dir = Arc::clone(&self.voices_dir);
        let custom_digests = Arc::clone(&self.custom_digests);
        let builtin_anchor_lock = Arc::clone(&self.builtin_anchor_lock);
        let encode_gate = Arc::clone(&self.encode_gate);
        let has_audio_encoder = self.has_audio_encoder;
        let profile = self.profile.clone();
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let cancel_worker = cancel.clone();

        // Full-NPU LM handles own a single stateful KV cache; enforce exclusive admission
        // synchronously before spawning workers so contending streams fail fast instead of
        // blocking behind a slow consumer.
        let max_concurrent = {
            let guard = self.current_prepared()?;
            let (_, _, health) = guard.borrow_owner();
            if guard.borrow_dependent().execution_profile().offloads_lm()
                && (!health.is_poisoned() || npu_only)
            {
                1
            } else {
                2
            }
        };
        let permit = WorkerPermit::acquire_with_cap(&status, max_concurrent)?;
        let (tx, rx) = mpsc::sync_channel::<StreamItem>(STREAM_CHANNEL_CAPACITY);
        let output_hz = self.output_hz;
        let tx = StreamSender::new(tx, output_hz)?;
        let budget = tx.budget();

        let observation = observation::Observation::default();
        let trace = observation.clone();
        let worker = std::thread::Builder::new()
            .name("voxcpm15-synth".into())
            .spawn(move || {
                let _permit = permit;
                if cancel_worker.is_cancelled() {
                    return;
                }
                let bind_start = Instant::now();
                let (resident, reused) = match recover_prepared_resident(
                    &prepared,
                    npu_only,
                    &cache_dir,
                    &accel_cfg,
                    staged_backends.as_deref(),
                    &npu_reinit_attempts,
                    &profile,
                    &shared,
                    vocoder_precision,
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = send_item_cancellable(
                            &tx,
                            StreamItem::Error(e),
                            &cancel_worker,
                        );
                        return;
                    }
                };
                let bind_us = bind_start.elapsed().as_micros();
                let container = &resident.borrow_owner().0;
                let eng = resident.borrow_dependent();
                let exec_profile = eng.execution_profile();
                let htp_offloaded = exec_profile.offloads_loc_dit();
                let lm_offloaded = exec_profile.offloads_lm();
                let level = || ThermalLevel::from(status.load(Ordering::Acquire));
                let select_ar = |lvl: ThermalLevel| {
                    if lm_offloaded {
                        // Full-NPU mode: base_lm + res_lm + LocDiT + LocEnc all execute on HTP;
                        // CPU only runs tiny scalar glue (FSQ/fusion/stop_head) -> 1 Perf thread,
                        // 0 worker threads, 0 spin barriers!
                        1
                    } else if htp_offloaded {
                        // With LocDiT/LocEnc offloaded to HTP NPU, CPU only runs memory-bound LM
                        // layers; cap to the HAL bandwidth sweet spot (<=4 Perf cores) for cool
                        // sustained audiobook playback.
                        thermal::select_ar_threads_for_batch(&profile, lvl, 2)
                    } else {
                        thermal::select_thermal_threads(&profile, lvl).0
                    }
                };
                let ar_threads = select_ar(level());
                let mut ar_pool = ClusterThreadPool::for_role(
                    &profile,
                    ClusterRole::PerfSteady,
                    Some(ar_threads),
                );
                // Pin caller thread (worker 0) to its exclusive slot `mask[0]` symmetrically with
                // workers `1..N-1` on `mask[1..N-1]`, preventing EAS from colliding worker 0 onto
                // a spinning worker core or migrating it onto high-watt Prime cores.
                let _ = ar_pool.pin_caller_slot();

                let mut voc_pool = if htp_offloaded {
                    // Keep AudioVAE on dedicated sustained Perf cores (up to 2 free cores after
                    // `ar_pool`, shrinking to 1 on Severe/Critical thermal levels -> 0 Prime heat).
                    let voc_cores =
                        select_htp_vocoder_cores(&profile, ar_pool.core_ids().len(), level());
                    ClusterThreadPool::with_cores(ClusterRole::PerfSteady, voc_cores)
                } else {
                    let (_, voc_threads) =
                        thermal::select_thermal_threads(&profile, level());
                    ClusterThreadPool::for_role(
                        &profile,
                        ClusterRole::VocoderAsync,
                        Some(voc_threads),
                    )
                };

                let chunk_budget = ChunkBudget::for_lm_max_seq(eng.external_lm_max_seq());
                let sentences = StageTimer::new(Stage::Frontend, "cpu")
                    .measure(|| split_with_ranges_budget(&text, chunk_budget));
                diagnostics::log(|| {
                    format!(
                        "stage=vox sentences={} budget={chunk_budget:?} reused={reused} bind_us={bind_us}",
                        sentences.len()
                    )
                });
                if sentences.is_empty() {
                    let _ = send_item_cancellable(&tx, StreamItem::Done, &cancel_worker);
                    return;
                }

                let is_styled_voice_design = anchor_mode == VoiceAnchorMode::VoiceDesignPreview
                    && !is_custom_voice
                    && super::is_style_prompt_cache_key(&prompt_key);
                let anchor = enter(Phase::AnchorInit);
                let anchor_start = Instant::now();
                let setup_ms = started.elapsed().as_secs_f64() * 1000.;
                let _check = checking.then(observation::public_check);
                let _scope = trace.attach();
                trace.update(|s| {
                    s.catalog = eng.catalog;
                    s.speed = (speech_rate * 100.0).round() as u32;
                    s.scaler = (speech_rate - 1.0).abs() >= 1e-3;
                });
                let mut active_prompt = initial_prompt;
                if active_prompt.is_none() && is_custom_voice {
                    let anchor_perf_hint = if htp_offloaded && level() < ThermalLevel::Moderate {
                        htp_perf_hint
                    } else {
                        PerfHint::from_thermal(level())
                    };
                    match resolve_custom_voice_prompt(
                        &voice_id,
                        &cache_dir,
                        container,
                        has_audio_encoder,
                        eng,
                        &ar_pool,
                        &shared,
                        &voices_dir,
                        &custom_digests,
                        &encode_gate,
                        anchor_perf_hint,
                        &cancel_worker,
                    ) {
                        Ok(resolved) => active_prompt = Some(resolved),
                        Err(e) => {
                            let _ =
                                send_item_cancellable(&tx, StreamItem::Error(e), &cancel_worker);
                            return;
                        }
                    }
                } else if active_prompt.is_none() {
                    let Some(ref b_voice) = builtin_voice_info else {
                        let _ = send_item_cancellable(
                            &tx,
                            StreamItem::Error(TtsError::UnknownVoice(voice_id)),
                            &cancel_worker,
                        );
                        return;
                    };
                    let anchor_perf_hint = if htp_offloaded && level() < ThermalLevel::Moderate {
                        htp_perf_hint
                    } else {
                        PerfHint::from_thermal(level())
                    };
                    // The anchor has its own AR loop. Never attribute its EOS, tensors,
                    // or patches to the caller, even if it fails before publication.
                    let cold = observation::Observation::default();
                    let nested = cold.attach();
                    let result = if is_styled_voice_design {
                        (|| -> Result<(u64, VoxCpmVoicePrompt), TtsError> {
                            let _anchor_guard =
                                builtin_anchor_lock.lock_cancellable(&cancel_worker)?;
                            if let Some(existing) = shared.get_prompt_snapshot(&prompt_key) {
                                return Ok(existing);
                            }
                            let (prompt, audio) = prepare_design_anchor(
                                b_voice,
                                fallback_control
                                    .as_deref()
                                    .expect("style key requires control"),
                                container,
                                has_audio_encoder,
                                eng,
                                &ar_pool,
                                &encode_gate,
                                anchor_perf_hint,
                                &status,
                                &cancel_worker,
                            )?;
                            shared
                                .publish_anchor(&prompt_key, prompt, audio)
                                .map(|(version, prompt, _)| (version, prompt))
                                .ok_or_else(|| {
                                    TtsError::InvalidArgument("invalid design key".into())
                                })
                        })()
                    } else {
                        VoxCpm15Pipeline::ensure_builtin_prompt_locked(
                            b_voice,
                            container,
                            &cache_dir,
                            has_audio_encoder,
                            eng,
                            &ar_pool,
                            &shared,
                            &voices_dir,
                            &builtin_anchor_lock,
                            &encode_gate,
                            anchor_perf_hint,
                            Some(&status),
                            &cancel_worker,
                        )
                    };
                    drop(nested);
                    trace.update(|s| {
                        s.anchor_health = cold.update(|a| a.anchor_health);
                        s.anchor_ms = anchor_start.elapsed().as_secs_f64() * 1000.;
                        s.anchor_failed = result.is_err();
                        s.setup_ms = Some(setup_ms);
                        s.kind = if is_styled_voice_design {
                            AnchorOrigin::Designed
                        } else {
                            AnchorOrigin::ColdGen
                        } as u8;
                    });
                    match result {
                        Ok(locked) => active_prompt = Some(locked),
                        Err(e) => {
                            let _ =
                                send_item_cancellable(&tx, StreamItem::Error(e), &cancel_worker);
                            return;
                        }
                    }
                }

                trace.update(|s| {
                    s.setup_ms = Some(setup_ms);
                    s.anchor_ms = anchor_start.elapsed().as_secs_f64() * 1000.;
                    if let Some((version, prompt)) = &mut active_prompt {
                        if let Some(health) = s.anchor_health {
                            shared.store_health(&prompt_key, *version, health);
                        } else {
                            s.anchor_health = shared.health(&prompt_key, *version);
                        }
                        s.anchor_patches = prompt.prompt_patches.len();
                        s.kind = prompt.origin as u8;
                        if checking { prompt.cached_feat_embeds = None; }
                    }
                });
                drop(anchor);
                if checking && !matches!(active_prompt.as_ref().map(|(_, p)| p.origin),
                    Some(AnchorOrigin::Bundled | AnchorOrigin::ColdGen)) {
                    let _ = send_item_cancellable(&tx, StreamItem::Error(TtsError::InvalidModel(
                        "public anchor unavailable".into())), &cancel_worker);
                    return;
                }
                let audit = if checking {
                    active_prompt.as_ref().map(|(version, prompt)| (*version, prompt.prompt_patches.clone()))
                } else { None };
                enum VocMsg {
                    SentenceStart { gain_db: f32 },
                    Patch(Vec<f32>),
                    SentenceBreak { pause_ms: u32, scale_rate: f32 },
                }

                let (patch_tx, patch_rx) =
                    mpsc::sync_channel::<VocMsg>(VOCODER_JOB_QUEUE_CAPACITY);
                let p_frames = eng.dims.patch_size;
                let native_sr = eng.dims.sample_rate;
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);
                let ar_done_flag = AtomicBool::new(false);

                let res = std::thread::scope(|s| {
                    let tx_voc = tx.clone();
                    let cancel_voc = cancel_worker.clone();
                    let audio_vae = &eng.audio_vae;
                    let factory = decoder_factory.as_ref();

                    let profile_ref = &profile;
                    let ar_done_ref = &ar_done_flag;
                    let voc_trace = &trace;
                    let anchor_cache = &shared;
                    let anchor_key = &prompt_key;
                    let voc_handle = s.spawn(move || -> Result<(), TtsError> {
                        let _ = voc_pool.pin_caller_slot();
                        let mut decoder = DecoderSession::new(
                            factory,
                            || Box::new(AudioVaeStage::new(audio_vae)),
                            audio_vae.hop_length,
                            Stage::AudioVae,
                        )?;
                        let mut resample = StageTimer::new(Stage::Resample, "cpu");
                        let mut sonic = StageTimer::new(Stage::Sonic, "cpu");
                        let mut send = StageTimer::new(Stage::PcmSend, "cpu");
                        let mut resampler =
                            StreamingResampler::new(native_sr, output_hz);
                        let mut trimmer = StreamingSilenceTrimmer::new(output_hz as usize);
                        let mut scaler = SonicStreamScaler::new(output_hz as usize);
                        let use_rate = (speech_rate - 1.0).abs() >= 1e-3;
                        let mut active_gain_db = 0.0f32;
                        let mut emitted_first = false;

                        let mut batch_buf: Vec<f32> = Vec::new();

                        let mut first_send = true;
                        let mut emit_pcm = |samples: &[f32], gain_db: f32| -> bool {
                            if samples.is_empty() {
                                return true;
                            }
                            let mut bytes =
                                vec![0u8; samples.len() * AUDIO_BYTES_PER_SAMPLE];
                            let n = f32_to_pcm16_le_with_gain_limit(samples, gain_db, &mut bytes);
                            bytes.truncate(n);
                            if first_send {
                                first_send = false;
                                voc_trace.update(|s| s.first_emit_ms = Some(started.elapsed().as_secs_f64() * 1000.));
                            }
                            send.measure(|| {
                                send_item_cancellable(
                                    &tx_voc,
                                    StreamItem::PcmBytes(bytes),
                                    &cancel_voc,
                                )
                            })
                        };

                        let flush_tail =
                            |resampler: &mut StreamingResampler,
                             resample: &mut StageTimer,
                             trimmer: &mut StreamingSilenceTrimmer,
                             scaler: &mut SonicStreamScaler,
                             sonic: &mut StageTimer,
                             gain_db: f32,
                             emit_pcm: &mut dyn FnMut(&[f32], f32) -> bool|
                             -> bool {
                                let tail = resample.measure(|| resampler.convert(&[], true));
                                let mut trimmed_tail = trimmer.push(&tail);
                                trimmed_tail.extend_from_slice(&trimmer.flush());
                                let out_tail = if use_rate {
                                    let mut s = sonic.measure(|| scaler.push(&trimmed_tail, speech_rate));
                                    s.extend_from_slice(&sonic.measure(|| scaler.flush(speech_rate)));
                                    s
                                } else {
                                    trimmed_tail
                                };
                                emit_pcm(&out_tail, gain_db)
                            };

                        while let Ok(msg) = patch_rx.recv() {
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            let mut break_pause: Option<(u32, f32)> = None;
                            let mut next_gain_db: Option<f32> = None;
                            match msg {
                                VocMsg::SentenceStart { gain_db } => {
                                    active_gain_db = gain_db;
                                    continue;
                                }
                                VocMsg::SentenceBreak {
                                    pause_ms,
                                    scale_rate,
                                } => {
                                    break_pause = Some((pause_ms, scale_rate));
                                }
                                VocMsg::Patch(patch) => {
                                    batch_buf.clear();
                                    batch_buf.extend_from_slice(&patch);
                                    let mut batched_patches = 1usize;
                                    if emitted_first {
                                        while batched_patches < 4 {
                                            match patch_rx.try_recv() {
                                                Ok(VocMsg::Patch(next_p)) => {
                                                    batch_buf.extend_from_slice(&next_p);
                                                    batched_patches += 1;
                                                }
                                                Ok(VocMsg::SentenceBreak {
                                                    pause_ms,
                                                    scale_rate,
                                                }) => {
                                                    break_pause = Some((pause_ms, scale_rate));
                                                    break;
                                                }
                                                Ok(VocMsg::SentenceStart { gain_db }) => {
                                                    next_gain_db = Some(gain_db);
                                                    break;
                                                }
                                                Err(_) => break,
                                            }
                                        }
                                    }
                                    if !htp_offloaded {
                                        thermal::refresh_vocoder_pool(
                                            &mut voc_pool,
                                            profile_ref,
                                            level(),
                                            ar_done_ref.load(Ordering::Acquire),
                                            true,
                                            None,
                                        );
                                    }
                                    let phase = enter(Phase::RunVae);
                                    let begin = Instant::now();
                                    let decoded = decoder.decode(
                                        &batch_buf,
                                        batched_patches * p_frames,
                                        &voc_pool,
                                        &cancel_voc,
                                    );
                                    let ms = begin.elapsed().as_secs_f64() * 1000.;
                                    voc_trace.update(|s| s.vae += ms);
                                    drop(phase);
                                    let pcm_native = decoded?;
                                    let pcm = resample.measure(|| resampler.convert(&pcm_native, false));
                                    let trimmed = trimmer.push(&pcm);
                                    let scaled = if use_rate {
                                        sonic.measure(|| scaler.push(&trimmed, speech_rate))
                                    } else {
                                        trimmed
                                    };
                                    if !emit_pcm(&scaled, active_gain_db) {
                                        return Err(TtsError::Cancelled);
                                    }
                                    emitted_first = true;
                                }
                            }
                            if let Some((pause_ms, scale_rate)) = break_pause {
                                let clamped_ms = (pause_ms as usize).min(1500);
                                let scaled_ms = scale_pause_ms(clamped_ms, scale_rate);
                                let pause_samples = (output_hz as usize * scaled_ms) / 1000;
                                let silence = vec![0u8; pause_samples * AUDIO_BYTES_PER_SAMPLE];
                                if !flush_tail(
                                    &mut resampler,
                                    &mut resample,
                                    &mut trimmer,
                                    &mut scaler,
                                    &mut sonic,
                                    active_gain_db,
                                    &mut emit_pcm,
                                ) || (!silence.is_empty()
                                    && !send_item_cancellable(
                                        &tx_voc,
                                        StreamItem::PcmBytes(silence),
                                        &cancel_voc,
                                    ))
                                {
                                    return Err(TtsError::Cancelled);
                                }
                                decoder.reset();
                                resampler.reset();
                                trimmer.reset();
                                scaler.reset();
                                active_gain_db = 0.0;
                            }
                            if let Some(g) = next_gain_db {
                                active_gain_db = g;
                            }
                        }

                        let _ = flush_tail(
                            &mut resampler,
                            &mut resample,
                            &mut trimmer,
                            &mut scaler,
                            &mut sonic,
                            active_gain_db,
                            &mut emit_pcm,
                        );
                        voc_trace.update(|s| s.total = Some(started.elapsed().as_secs_f64() * 1000.));
                        // Extra decode is confined to explicit public checks, after the last
                        // output. Never forward the anchor waveform to the PCM channel.
                        if let Some((version, patches)) = audit {
                            let _phase = enter(Phase::AnchorInit);
                            let begin = Instant::now();
                            let frames = patches.len() * p_frames;
                            let flat = patches.concat();
                            let health = audio_vae.decode_full(&voc_pool, &flat, frames, &cancel_voc)
                                .ok().map(|pcm| assess_anchor_waveform_health(&pcm).summary());
                            if let Some(summary) = health {
                                anchor_cache.store_health(anchor_key, version, summary);
                            }
                            voc_trace.update(|s| {
                                s.anchor_health = health;
                                s.audit_ms = begin.elapsed().as_secs_f64() * 1000.;
                            });
                        }
                        Ok(())
                    });

                    // Stream every sentence with persistent voice-locking prompt!
                    let mut ar_res: Result<(), TtsError> = Ok(());
                    let mut prev_pause_ms = INTER_SENTENCE_PAUSE_MS as u32;
                    let mut prev_pause_scale_rate = speech_rate;

                    for (s_idx, sentence_obj) in sentences.iter().enumerate() {
                        if cancel_worker.is_cancelled() {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        if s_idx > 0
                            && patch_tx
                                .send(VocMsg::SentenceBreak {
                                    pause_ms: prev_pause_ms,
                                    scale_rate: prev_pause_scale_rate,
                                })
                                .is_err()
                        {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        let sentence = &sentence_obj.spoken;
                        let raw_slice = text.get(sentence_obj.source.clone()).unwrap_or(sentence);
                        let threads = select_ar(level());
                        if ar_pool.num_threads() != threads {
                            ar_pool = ClusterThreadPool::for_role(
                                &profile,
                                ClusterRole::PerfSteady,
                                Some(threads),
                            );
                            let _ = ar_pool.pin_caller_slot();
                        }
                        if active_prompt.is_none() && !is_custom_voice {
                            active_prompt = shared.get_prompt_snapshot(&prompt_key);
                        }
                        let perf_hint = select_stream_perf_hint(
                            htp_offloaded,
                            htp_perf_hint,
                            speech_rate,
                            level(),
                        );
                        // Lazily pre-encode `LocEnc` embeddings once for disk-loaded `.bbvoice`
                        // anchors/characters so all subsequent sentences skip `LocEnc` and hit KV cache.
                        if let Some((prompt_version, ref mut pr)) = active_prompt {
                            if let Err(err) = ensure_prompt_embeds_cached(
                                &prompt_key,
                                prompt_version,
                                pr,
                                eng,
                                &ar_pool,
                                &shared,
                                perf_hint,
                                &cancel_worker,
                            ) {
                                ar_res = Err(err);
                                break;
                            }
                        }

                        let break_pause_ms = sentence_obj.break_after.default_pause_ms();
                        let delivery = select_sentence_control_for_mode(
                            anchor_mode, is_custom_voice, fallback_control.as_deref(),
                        );
                        let (mut sent_control, sent_pause_ms, sent_gain_db, from_auto_prosody) =
                            if let Some(resolver) = active_prosody.as_ref() {
                                let req = ProsodyRequest {
                                    raw_text: raw_slice,
                                    spoken_text: sentence,
                                    stream_id,
                                    sentence_index: s_idx,
                                    thermal: level(),
                                    cancel: &cancel_worker,
                                    timeout_ms: 450,
                                };
                                if let Some(dec) = resolver.resolve(&req) {
                                    let effective_pause = match sentence_obj.break_after {
                                        crate::text_frontend::BreakKind::Clause => {
                                            dec.pause_after_ms.min(break_pause_ms)
                                        }
                                        crate::text_frontend::BreakKind::Paragraph => {
                                            dec.pause_after_ms.max(break_pause_ms)
                                        }
                                        crate::text_frontend::BreakKind::End => 0,
                                        _ => dec.pause_after_ms,
                                    };
                                    (
                                        dec.control_prompt
                                            .as_deref()
                                            .and_then(crate::style::sanitize_control_prompt),
                                        effective_pause,
                                        dec.gain_db,
                                        true,
                                    )
                                } else {
                                    (delivery, break_pause_ms, 0.0, false)
                                }
                            } else {
                                (delivery, break_pause_ms, 0.0, false)
                            };

                        // Drop optional auto-prosody control tag when adding it would leave fewer
                        // than 64 HTP decode slots (never altering OFF or ManualOverride paths).
                        if from_auto_prosody && lm_offloaded {
                            let htp_max_seq = eng.external_lm_max_seq().unwrap_or(256);
                            const MIN_HTP_DECODE_HEADROOM: usize = 64;
                            if let Some(ref ctrl) = sent_control {
                                let ref_patches = active_prompt
                                    .as_ref()
                                    .map_or(0, |(_, p)| p.prompt_patches.len());
                                let exact_prefill = eng.exact_controlled_prefill_len(
                                    ref_patches,
                                    sentence,
                                    ctrl,
                                );
                                if exact_prefill + MIN_HTP_DECODE_HEADROOM > htp_max_seq {
                                    sent_control = None;
                                }
                            }
                        }
                        trace.update(|s| s.style |= sent_control.is_some());
                        prev_pause_ms = sent_pause_ms;
                        prev_pause_scale_rate = effective_pause_scale_rate(
                            speech_rate,
                            eng.dims.is_v2,
                            sent_control.as_deref(),
                        );

                        // Intra-paragraph 1-sentence async lookahead while Full-NPU HTP synthesizes
                        // sentence `i`. Only prefetch when BOTH LocDiT and LM run on HTP so
                        // hybrid/CPU-fallback devices never contend with System 1 CPU threads.
                        if htp_offloaded && lm_offloaded {
                            if let (Some(resolver), Some(next_sent)) =
                                (active_prosody.as_ref(), sentences.get(s_idx + 1))
                            {
                                let next_raw = text
                                    .get(next_sent.source.clone())
                                    .unwrap_or(&next_sent.spoken);
                                let next_req = ProsodyRequest {
                                    raw_text: next_raw,
                                    spoken_text: &next_sent.spoken,
                                    stream_id,
                                    sentence_index: s_idx + 1,
                                    thermal: level(),
                                    cancel: &cancel_worker,
                                    timeout_ms: 450,
                                };
                                resolver.prefetch(&next_req);
                            }
                        }

                        if sent_gain_db.abs() >= 1e-3
                            && patch_tx
                                .send(VocMsg::SentenceStart {
                                    gain_db: sent_gain_db,
                                })
                                .is_err()
                        {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        let prefill_perf_hint = (htp_offloaded
                            && level() == ThermalLevel::None
                            && perf_hint == PerfHint::Balanced)
                            .then_some(PerfHint::Sustained);
                        let cfg = VoxCpmGenerateConfig {
                            text: sentence.clone(),
                            retry_badcase: false, // Streaming mode yields immediately
                            seed: 42u64.wrapping_add(s_idx as u64),
                            prompt: active_prompt.as_ref().map(|(_, p)| p.clone()),
                            perf_hint,
                            prefill_perf_hint,
                            style_control: sent_control,
                            ..Default::default()
                        };
                        let mut emitted_patches = 0usize;
                        let step_res = eng.generate_latents_with_thermal(
                            &ar_pool,
                            &cfg,
                            &cancel_worker,
                            Some(&status),
                            |_idx, patch| {
                                if s_idx == 0 && emitted_patches == 0 {
                                    trace.update(|s| s.first_patch_ms = Some(started.elapsed().as_secs_f64() * 1000.));
                                }
                                emitted_patches += 1;
                                if patch_tx.send(VocMsg::Patch(patch.to_vec())).is_err() {
                                    return Err(TtsError::Cancelled);
                                }
                                Ok(())
                            },
                        );
                        if let Err(err) = step_res {
                            ar_res = Err(err);
                            break;
                        }
                    }
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(ar_pool);
                    ar_done_ref.store(true, Ordering::Release);
                    drop(patch_tx);

                    let voc_res = voc_handle.join().unwrap_or_else(|_| {
                        Err(TtsError::Internal("AudioVAE thread panicked".into()))
                    });
                    match (ar_res, voc_res) {
                        (Err(TtsError::Cancelled), Err(err)) => Err(err),
                        (ar, voc) => ar.and(voc),
                    }
                });

                match res {
                    Ok(()) => {
                        let _ = send_item_cancellable(&tx, StreamItem::Done, &cancel_worker);
                    }
                    Err(e) => {
                        let _ = send_item_cancellable(&tx, StreamItem::Error(e), &cancel_worker);
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn voxcpm15 worker failed: {e}")))?;

        Ok(Box::new(
            WorkerPcmStream::new(rx, cancel, worker, budget).observed(observation),
        ))
    }
}

impl VoicePipeline for VoxCpm15Pipeline {
    fn output_sample_rate(&self) -> u32 {
        self.output_hz
    }

    fn pipeline_name(&self) -> &'static str {
        if self.load_stats.dims.is_v2 {
            "voxcpm2-48khz-kleidiai"
        } else {
            "voxcpm-1.5-44khz-kleidiai"
        }
    }

    fn list_voices(&self) -> Vec<VoiceInfo> {
        let mut out = self.voices.clone();
        if self.load_stats.dims.is_v2 && self.has_audio_encoder {
            let customs = self.custom_voices.read().unwrap_or_else(|e| e.into_inner());
            for meta in customs.iter() {
                out.push(VoiceInfo {
                    voice_id: meta.voice_id.clone(),
                    display_name: meta.display_name.clone(),
                    language_tag: meta.language_tag.clone(),
                    preview_text: meta.preview_text.clone(),
                });
            }
        }
        out
    }

    fn stream_chunk_budget(&self) -> ChunkBudget {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        let Some(resident) = guard.as_ref() else {
            return ChunkBudget::Standard;
        };
        if resident.borrow_owner().2.is_poisoned() {
            return ChunkBudget::Standard;
        }
        ChunkBudget::for_lm_max_seq(resident.borrow_dependent().external_lm_max_seq())
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::ManualOverride(None),
            None,
            cancel,
            thermal,
        )
    }

    fn synthesize_stream_with_intent(
        &self,
        req: SynthesisRequest,
        intent: ProsodyControlIntent,
        prosody: Option<Arc<dyn ProsodyResolver>>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_inner(
            req,
            intent,
            prosody,
            VoiceAnchorMode::LockedVoice,
            cancel,
            thermal,
        )
    }

    fn voice_store(&self) -> Option<&dyn VoiceAnchorStore> {
        Some(self)
    }

    fn style_control(&self) -> Option<&dyn StyleControlPipeline> {
        self.load_stats
            .dims
            .is_v2
            .then_some(self as &dyn StyleControlPipeline)
    }

    fn batch_synthesis(&self) -> Option<&dyn BatchSynthesisPipeline> {
        Some(self)
    }

    fn diagnostics(&self) -> Option<&dyn PipelineDiagnostics> {
        Some(self)
    }
}

impl VoiceAnchorStore for VoxCpm15Pipeline {
    fn supports_voice_cloning(&self) -> bool {
        self.has_audio_encoder
    }

    fn set_voices_dir(&self, dir: &Path) -> Result<(), TtsError> {
        self.set_voices_dir_impl(dir)
    }

    fn list_custom_voices(&self) -> Vec<StoredVoiceMeta> {
        self.custom_voices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn create_voice_from_pcm(
        &self,
        display_name: &str,
        pcm_i16: &[i16],
        sample_rate: u32,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.enroll_pcm_anchor(
            display_name,
            pcm_i16,
            sample_rate,
            language_tag,
            AnchorOrigin::Cloned,
            None,
            cancel,
        )
    }

    fn create_voice_from_style(
        &self,
        display_name: &str,
        control_prompt: &str,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.create_voice_from_style_entry(display_name, control_prompt, language_tag, cancel)
    }

    fn delete_custom_voice(&self, voice_id: &str) -> Result<bool, TtsError> {
        self.delete_custom_voice_impl(voice_id)
    }

    fn rename_custom_voice(
        &self,
        voice_id: &str,
        display_name: &str,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.rename_custom_voice_impl(voice_id, display_name)
    }

    fn import_anchor_wav(
        &self,
        wav_bytes: &[u8],
        display_name_override: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.import_anchor_wav_impl(wav_bytes, display_name_override, cancel)
    }

    fn export_anchor_wav(
        &self,
        voice_id: &str,
        include_transcript: bool,
    ) -> Result<Vec<u8>, TtsError> {
        self.export_anchor_wav_impl(voice_id, include_transcript)
    }
}

impl StyleControlPipeline for VoxCpm15Pipeline {
    fn synthesize_stream_with_control(
        &self,
        req: SynthesisRequest,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::ManualOverride(control_prompt),
            None,
            cancel,
            thermal,
        )
    }

    fn synthesize_voice_design_preview(
        &self,
        req: SynthesisRequest,
        control_prompt: String,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        let clean_ctrl = if self.load_stats.dims.is_v2 {
            crate::style::sanitize_control_prompt(&control_prompt)
        } else {
            None
        };
        let is_custom = is_valid_custom_voice_id(&req.voice_id);
        let anchor_mode = if clean_ctrl.is_some() && !is_custom {
            VoiceAnchorMode::VoiceDesignPreview
        } else {
            VoiceAnchorMode::LockedVoice
        };
        self.synthesize_stream_inner(
            req,
            ProsodyControlIntent::ManualOverride(clean_ctrl),
            None,
            anchor_mode,
            cancel,
            thermal,
        )
    }
}

impl BatchSynthesisPipeline for VoxCpm15Pipeline {
    fn supports_batch4(&self) -> bool {
        if !self.load_stats.dims.is_v2 {
            return false;
        }
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        let Some(resident) = guard.as_ref() else {
            return false;
        };
        if resident.borrow_owner().2.is_poisoned() {
            return false;
        }
        let eng = resident.borrow_dependent();
        eng.has_loc_dit_b4() && (!eng.execution_profile().offloads_lm() || eng.has_loc_enc_b4())
    }

    fn synthesize_batch_stream(
        &self,
        sentences: Vec<String>,
        voice_id: String,
        speech_rate: f32,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn crate::BatchPcmStream>, TtsError> {
        self.synthesize_batch_stream_impl(
            sentences,
            voice_id,
            speech_rate,
            control_prompt,
            cancel,
            thermal,
        )
    }
}

impl PipelineDiagnostics for VoxCpm15Pipeline {
    fn is_htp_active(&self) -> bool {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        let Some(resident) = guard.as_ref() else {
            return false;
        };
        if resident.borrow_owner().2.is_poisoned() {
            return false;
        }
        resident
            .borrow_dependent()
            .execution_profile()
            .offloads_loc_dit()
    }

    fn public_self_check(&self, thermal: ThermalLevel) -> Result<Box<dyn PcmStream>, TtsError> {
        if !self.load_stats.dims.is_v2 {
            return Err(TtsError::InvalidModel("self-check requires VoxCPM2".into()));
        }
        self.synthesize_stream_inner(
            SynthesisRequest {
                text: "清晨的阳光照进窗台，小鸟在树上轻轻歌唱。".into(),
                voice_id: "voxcpm_default".into(),
                speech_rate: 1.0,
            },
            ProsodyControlIntent::ManualOverride(None),
            None,
            VoiceAnchorMode::PublicCheck,
            CancelToken::new(),
            thermal,
        )
    }
}

impl VoxCpm15Pipeline {
    pub(super) fn parked_error() -> TtsError {
        TtsError::Internal("VoxCPM model is parked; activate before synthesis".into())
    }

    fn current_prepared(&self) -> Result<Arc<PreparedVox>, TtsError> {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(Self::parked_error)
    }
}

/// Atomically transition a resident slot to [`ResidencyState::Parked`] only when no worker
/// holds an extra `Arc` clone. Fails fast without modifying `slot` or `residency` if a worker
/// is still active or unwinding.
/// Select dedicated sustained Perf cores for AudioVAE when HTP offload is active.
/// Leaves `ar_cores` untouched at the front of `profile.cooperative_mask(true)`,
/// caps at 2 cores in cool/moderate states, and shrinks to 1 core on Severe/Critical.
/// Select per-sentence HTP performance hint for streaming synthesis.
/// Keeps normal-rate (`<= 1.15x`) playback at `htp_perf_hint` (`Balanced`) for low power;
/// steps `Balanced -> Sustained` for fast playback (`> 1.15x`) only while thermally cool
/// (`ThermalLevel < Moderate`), falling back to `PerfHint::from_thermal(level)` under heat.
pub(super) fn select_stream_perf_hint(
    htp_offloaded: bool,
    htp_perf_hint: PerfHint,
    speech_rate: f32,
    level: ThermalLevel,
) -> PerfHint {
    if !htp_offloaded || level >= ThermalLevel::Moderate {
        return PerfHint::from_thermal(level);
    }
    if htp_perf_hint == PerfHint::Balanced && speech_rate > 1.15 {
        PerfHint::Sustained
    } else {
        htp_perf_hint
    }
}

pub(super) fn select_htp_vocoder_cores(
    profile: &DeviceProfile,
    ar_cores: usize,
    level: ThermalLevel,
) -> Vec<usize> {
    let perf_mask = profile.cooperative_mask(true);
    let target = if level >= ThermalLevel::Severe {
        1
    } else {
        thermal::select_thermal_threads(profile, level).1.clamp(1, 2)
    };
    if perf_mask.len() > ar_cores {
        perf_mask[ar_cores..].iter().copied().take(target).collect()
    } else {
        perf_mask.into_iter().take(1).collect()
    }
}

pub(super) fn take_resident_if_idle<T>(
    prepared: &std::sync::RwLock<Option<Arc<T>>>,
    residency: &AtomicU8,
) -> Result<Option<Arc<T>>, TtsError> {
    let mut slot = prepared.write().unwrap_or_else(|e| e.into_inner());
    if let Some(active) = slot.as_ref() {
        if Arc::strong_count(active) > 1 {
            return Err(TtsError::Internal(
                "VoxCPM worker still active; cannot park NPU".into(),
            ));
        }
    }
    residency.store(ResidencyState::Parked as u8, Ordering::Release);
    Ok(slot.take())
}

impl LoadedModel for VoxCpm15Pipeline {
    fn model_id(&self) -> &str {
        self.container.metadata.model_id.as_str()
    }

    fn arch(&self) -> &str {
        "voxcpm15"
    }

    fn npu_policy(&self) -> NpuPolicy {
        if self.accel_cfg.policy == AccelPolicy::CpuOnly {
            NpuPolicy::CoResident
        } else {
            NpuPolicy::ExclusiveNpu
        }
    }

    fn residency(&self) -> ResidencyState {
        match self.residency.load(Ordering::Acquire) {
            0 => ResidencyState::Active,
            1 => ResidencyState::Parked,
            _ => ResidencyState::Unloaded,
        }
    }

    fn memory_footprint(&self) -> MemoryFootprint {
        MemoryFootprint {
            mmap_bytes: self.container.file_size_bytes() as u64,
            cpu_ram_bytes: self.repack_bytes,
            npu_bytes: 0,
        }
    }

    fn park_npu(&self) -> Result<(), TtsError> {
        let _guard = self.residency_lock.lock().unwrap_or_else(|e| e.into_inner());
        let old = take_resident_if_idle(&self.prepared, &self.residency)?;
        // Drop `PreparedVox` strictly outside the `prepared` write lock so all ABI v3
        // `AccelSubgraphHandle`s close (`voice_accel_close_v3`) and release HTP VTCM/ION/KV
        // while keeping `WeightPackage` mmap, `RepackCache`, and `VoxCpmSharedCache` warm.
        drop(old);
        Ok(())
    }

    fn activate_npu(&self) -> Result<(), TtsError> {
        let _guard = self.residency_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let slot = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            if slot.is_some() {
                self.residency
                    .store(ResidencyState::Active as u8, Ordering::Release);
                return Ok(());
            }
        }
        let fresh_bundle = if self.load_stats.dims.is_v2 {
            resolve_voxcpm_accel_bundle(
                &self.profile,
                &self.cache_dir,
                self.container.model_fingerprint,
                true,
                self.load_stats.dims.dit_mean_mode,
                &self.accel_cfg,
                self.staged_backends.as_deref(),
            )
        } else {
            VoxCpmHtpBundle::cpu_only()
        };
        let fresh_health = Arc::clone(&fresh_bundle.health);
        let fresh = PreparedVox::try_new(
            (Arc::clone(&self.container), Arc::clone(&self.repack), fresh_health),
            |(model, cache, _)| {
                VoxCpm15Engine::load_with_bundle_and_precision(
                    model,
                    cache,
                    self.profile.isa_tier,
                    &self.shared,
                    &fresh_bundle,
                    self.vocoder_precision,
                )
            },
        )?;
        let mut slot = self.prepared.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(Arc::new(fresh));
        self.residency
            .store(ResidencyState::Active as u8, Ordering::Release);
        Ok(())
    }

    fn is_healthy(&self) -> bool {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            None => true, // Parked cleanly
            Some(resident) => !resident.borrow_owner().2.is_poisoned(),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

/// [`ModelFactory`] loading `voxcpm15` / `voxcpm2` `.qtts` containers into [`VoxCpm15Pipeline`].
#[derive(Debug, Default, Clone, Copy)]
pub struct VoxCpmModelFactory {
    pub native_output: bool,
}

impl VoxCpmModelFactory {
    pub const fn contract() -> Self {
        Self {
            native_output: false,
        }
    }

    pub const fn native() -> Self {
        Self {
            native_output: true,
        }
    }
}

impl crate::factory::TtsFactory for VoxCpmModelFactory {
    type Pipeline = VoxCpm15Pipeline;
}

impl ModelFactory for VoxCpmModelFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        matches!(ModelArch::from_arch_str(arch), ModelArch::VoxCpm15)
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }

    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let container = match req.package.as_ref() {
            Some(pkg) => Arc::clone(pkg),
            None => Arc::new(QttsContainer::open(req.source)?),
        };
        let vox = VoxCpm15Pipeline::from_container_with_config(
            container,
            req.cache_dir,
            req.device.clone(),
            &req.config,
        )?
        .with_thermal_status(Arc::clone(&req.thermal));
        let vox = if self.native_output {
            vox.with_native_output()
        } else {
            vox
        };
        Ok(Arc::new(vox))
    }
}
