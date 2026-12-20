//! Developer CLI & Benchmark Harness (`voice-cli`).
//!
//! Subcommands:
//! - `voice-cli` / `voice-cli smoke`                      : Run 6-API Mock end-to-end streaming smoke check
//! - `voice-cli inspect-qtts <path> [--repack-dir <dir>]` : Validate `.qtts` container & test online ISA Repack
//! - `voice-cli synth --qtts <path> --repack-dir <dir> --text <txt> [--rate 1.0] --out <file.wav>`
//! - `voice-cli bench-vox2-batch --qtts <voxcpm2.qtts> --repack-dir <dir> ...`

mod bench_stage;
mod render_demo;
mod verify_plugin;

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use voice_contract::{
    CancelToken, ModelSource, SynthesisRequest, ThermalLevel, AUDIO_BYTES_PER_SAMPLE,
    AUDIO_SAMPLE_RATE,
};
use voice_engine::{device_profile, init_engine, list_voices, read_pcm_into, synthesize_stream};
use voice_hal::dsp::SonicTimeScaler;
use voice_hal::{has_arm_kleidiai_kernels, ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::text_frontend::split_sentences;
use voice_models::voxcpm15::accel::resolve_voxcpm_htp_bundle;
use voice_models::voxcpm15::{
    VoxCpm15Dims, VoxCpm15Engine, VoxCpm15Pipeline, VoxCpmGenerateConfig, VoxCpmSharedCache,
};
use voice_models::VoicePipeline;
use voice_runtime::accel::{AccelOffloadConfig, AccelPolicy, PerfHint};
use voice_runtime::buffering::{Buffering, FixedBudget};
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::{ModelLoadConfig, VocoderPrecision};

const DEFAULT_AUDIOBOOK_PARAGRAPH: &str = "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。他停下脚步，抬头望向黑沉沉的屋檐，心里忽然升起一丝不安。片刻后，一阵急促的马蹄声从巷口传来，打破了整条街的寂静。门扉吱呀一声被推开，微弱的烛光映出一张苍白而沉静的脸。两人对视片刻，谁也没有先开口，只有檐角的雨水滴答作响。";

const DEFAULT_VOX2_BATCH_SENTENCES: &[&str] = &[
    "夜色如墨，晚风穿过青石长街，檐下的灯笼在细雨里轻轻摇晃。",
    "他停下脚步，抬头望向黑沉沉的飞檐，心里忽然升起一丝淡淡的不安。",
    "片刻之后，一阵急促的马蹄声从巷口传来，瞬间打破了整条古街的寂静。",
    "木门吱呀一声被推开，微弱的烛光映出一张苍白却格外沉静的脸庞。",
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("smoke");

    match cmd {
        "smoke" => run_smoke(),
        "bench-stage" => match bench_stage::run(&args[2..]) {
            Ok(report) => println!("{report}"),
            Err(error) => {
                eprintln!("bench-stage: {error}\n{}", bench_stage::USAGE);
                std::process::exit(2);
            }
        },
        "inspect-qtts" => run_inspect_qtts(&args[2..]),
        "synth" => run_synth(&args[2..]),
        "bench-vox2-batch" => run_bench_vox2_batch(&args[2..]),
        "stress" => run_stress(&args[2..]),
        "stream-sim" => run_stream_sim(&args[2..]),
        "profile" => print_profile(&DeviceProfile::probe()),
        "probe-device" => run_probe_device(&args[2..]),
        "render-demo" => render_demo::run(&args[2..]),
        "verify-plugin" => std::process::exit(verify_plugin::run(&args[2..])),
        other => {
            eprintln!("Unknown subcommand: {other}");
            eprintln!("Usage:");
            eprintln!("  voice-cli smoke");
            eprintln!("  voice-cli profile");
            eprintln!("  voice-cli probe-device [--json] [--markdown] [--skip-bench] [--bench-ms <ms>] [--out-json <file>] [--out-md <file>]");
            eprintln!("  {}", verify_plugin::USAGE);
            eprintln!("  {}", bench_stage::USAGE);
            eprintln!("  voice-cli inspect-qtts <file.qtts> [--repack-dir <dir>]");
            eprintln!("  voice-cli synth --qtts <file.qtts> --repack-dir <dir> --text <text> [--rate 1.0] [--timesteps 6] [--cfg 2.0] [--threads N] [--vocoder-threads N] [--vocoder-precision fp16|auto] [--plugin-dir <dir>] [--graph-dir <dir>] [--accel-policy auto|cpu|hybrid|hybrid-b4|full] [--accel-perf burst|sustained|balanced|eco] --out <file.wav>");
            eprintln!("  voice-cli bench-vox2-batch --qtts <voxcpm2.qtts> --repack-dir <dir> [--plugin-dir <dir>] [--graph-dir <dir>] [--accel-policy auto|cpu|hybrid|hybrid-b4|full] [--accel-perf sustained|balanced|burst|eco] [--vocoder-precision fp16|auto] [--batch-size 1|2|4] [--lock-voice] [--no-kv-prefix-cache] [--legado] [--rounds 1] [--pace-rate 0.0] [--timesteps 6] [--threads 4] [--vocoder-threads 1] [--seed 42] [--text <paragraph>] [--out <file.wav>]");
            eprintln!("  voice-cli stream-sim [--native-rate] --qtts <file.qtts> --repack-dir <dir> [--text <text>] [--speaker <id>] [--rate 1.0] [--rounds 1] [--pace-ms 0] [--pcm-budget-secs 3..60] [--vocoder-precision fp16|auto] [--plugin-dir <dir>] [--graph-dir <dir>] [--accel-policy auto|cpu|hybrid|hybrid-b4|full] [--accel-perf balanced|sustained|burst|eco] [--out <file.wav>]");
            std::process::exit(2);
        }
    }
}

fn print_profile(profile: &DeviceProfile) {
    println!(
        "DeviceProfile: arch={} isa={:?} arm_kleidiai={} cores={} clusters={} rec_batch={} npu={:?} fast_rpc={}",
        profile.arch,
        profile.isa_tier,
        has_arm_kleidiai_kernels(),
        profile.logical_cores,
        profile.clusters.len(),
        profile.recommended_batch_size,
        profile.npu.vendor,
        profile.npu.fast_rpc_accessible,
    );
    for (i, c) in profile.clusters.iter().enumerate() {
        println!(
            "  cluster[{i}]: kind={:?} max_freq={}kHz l2={}KB cores={:?}",
            c.kind, c.max_freq_khz, c.l2_cache_kb, c.core_ids
        );
    }
    println!(
        "  affinity_plan: prime={:?} ar_b1={:?} ar_batch4={:?} vocoder={:?}",
        profile.prime_cores(),
        profile.ar_worker_cores_for_batch(1),
        profile.ar_worker_cores_for_batch(4),
        profile.vocoder_worker_cores(),
    );
}

fn run_smoke() {
    init_engine(
        ModelSource::FilePath("mock.qtts".into()),
        "/tmp/voice_cache".into(),
    )
    .expect("engine init");

    let profile = device_profile().expect("device profile");
    print_profile(&profile);

    let voices = list_voices();
    println!("Available voices ({}):", voices.len());
    for v in &voices {
        println!("  - {} [{}] {}", v.voice_id, v.language_tag, v.display_name);
    }

    let sample_text = &voices[0].preview_text;
    let t0 = Instant::now();
    let mut stream = synthesize_stream(
        SynthesisRequest {
            text: sample_text.clone(),
            voice_id: voices[0].voice_id.clone(),
            speech_rate: 1.0,
        },
        CancelToken::new(),
    )
    .expect("open stream");

    let mut buf = vec![0u8; 9600];
    let mut total_bytes = 0usize;
    let mut ttfa_ms = None;
    while let Some(meta) = read_pcm_into(&mut stream, &mut buf).expect("read pcm") {
        if ttfa_ms.is_none() {
            ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        total_bytes += meta.bytes_written as usize;
        if meta.is_final {
            break;
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let audio_s = (total_bytes / AUDIO_BYTES_PER_SAMPLE) as f64 / AUDIO_SAMPLE_RATE as f64;
    println!(
        "Synthesized {:.2}s audio ({} bytes) in {:.2}ms | TTFA={:.2}ms | RTF={:.4}",
        audio_s,
        total_bytes,
        elapsed_s * 1000.0,
        ttfa_ms.unwrap_or(0.0),
        elapsed_s / audio_s.max(1e-6)
    );
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> usize {
    for i in 0..args.len() {
        if args[i] == flag {
            if let Some(val) = args.get(i + 1) {
                return val.parse::<usize>().unwrap_or(default);
            }
        }
    }
    default
}

fn parse_vocoder_precision_flag(args: &[String]) -> Option<VocoderPrecision> {
    parse_string_flag(args, "--vocoder-precision").map(|raw| {
        VocoderPrecision::parse(&raw).unwrap_or_else(|err| {
            eprintln!("Invalid --vocoder-precision: {err}");
            std::process::exit(2);
        })
    })
}

fn parse_checked_value_flag(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut found: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            if found.is_some() {
                return Err(format!("Duplicate {flag} flag"));
            }
            match args.get(i + 1) {
                Some(v) if !v.trim().is_empty() && !v.starts_with("--") => {
                    found = Some(v.clone());
                    i += 2;
                    continue;
                }
                _ => {
                    return Err(format!("Invalid {flag}: requires a non-empty value"));
                }
            }
        }
        i += 1;
    }
    Ok(found)
}

/// Unified accelerator CLI parser shared across `synth`, `stream-sim`, `bench-stage`, and
/// `bench-vox2-batch`. Supports `--accel-policy` + `--accel-perf` alongside backward-compatible
/// legacy flags (`--htp-perf`, `--no-htp-lm`, `--htp-lm`, `--no-locenc-htp`), rejecting
/// contradictory combinations with an explicit error.
pub(crate) fn parse_accel_offload_config(
    args: &[String],
    default_policy: AccelPolicy,
    default_perf: PerfHint,
    legacy_prefer_batch4: Option<bool>,
) -> Result<AccelOffloadConfig, String> {
    let policy_raw = parse_checked_value_flag(args, "--accel-policy")?;
    let no_htp_lm = has_flag(args, "--no-htp-lm");
    let htp_lm = has_flag(args, "--htp-lm");
    let no_locenc = has_flag(args, "--no-locenc-htp");
    let has_legacy_policy = no_htp_lm || htp_lm || no_locenc;

    if policy_raw.is_some() && has_legacy_policy {
        return Err(
            "Cannot combine --accel-policy with legacy flag(s) (--no-htp-lm / --htp-lm / --no-locenc-htp)"
                .into(),
        );
    }
    if htp_lm && no_htp_lm {
        return Err("Cannot combine --htp-lm and --no-htp-lm".into());
    }
    if htp_lm && no_locenc {
        return Err(
            "Cannot combine --htp-lm with --no-locenc-htp (Full-Accel LM requires LocEnc)".into(),
        );
    }

    let policy = if let Some(raw) = policy_raw {
        AccelPolicy::parse(&raw).map_err(|e| format!("Invalid --accel-policy: {e}"))?
    } else if has_legacy_policy {
        if htp_lm {
            AccelPolicy::FullAccel
        } else {
            AccelPolicy::Hybrid {
                prefer_batch4: legacy_prefer_batch4.unwrap_or(false),
                offload_locenc: !no_locenc,
            }
        }
    } else {
        default_policy
    };

    let accel_perf_raw = parse_checked_value_flag(args, "--accel-perf")?;
    let htp_perf_raw = parse_checked_value_flag(args, "--htp-perf")?;
    if accel_perf_raw.is_some() && htp_perf_raw.is_some() {
        return Err("Cannot combine --accel-perf with legacy --htp-perf".into());
    }
    let initial_perf_hint = match accel_perf_raw.or(htp_perf_raw) {
        Some(raw) => PerfHint::from_str_name(&raw).ok_or_else(|| {
            format!(
                "Invalid --accel-perf / --htp-perf `{raw}` (expected burst|sustained|balanced|eco)"
            )
        })?,
        None => default_perf,
    };

    let plugin_dir = parse_checked_value_flag(args, "--plugin-dir")?.map(PathBuf::from);
    let graph_dir = parse_checked_value_flag(args, "--graph-dir")?.map(PathBuf::from);

    Ok(AccelOffloadConfig {
        policy,
        plugin_dir,
        graph_dir,
        initial_perf_hint,
    })
}

fn reject_prosody_lm_for_tts_cli(container: &QttsContainer, cmd: &str) {
    if container.arch() == ModelArch::ProsodyLm {
        eprintln!(
            "ERROR: `{cmd}` expects a TTS model (.qtts), but got model_arch=prosody_lm ({})",
            container.metadata.model_id
        );
        std::process::exit(2);
    }
}

fn run_inspect_qtts(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("Usage: voice-cli inspect-qtts <file.qtts> [--repack-dir <dir>]");
        std::process::exit(2);
    };
    let mut repack_dir: Option<PathBuf> = None;
    for i in 1..args.len() {
        if args[i] == "--repack-dir" {
            if let Some(d) = args.get(i + 1) {
                repack_dir = Some(PathBuf::from(d));
            }
        }
    }

    let t0 = Instant::now();
    let container = QttsContainer::open(&ModelSource::FilePath(path.clone())).expect("open qtts");
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let size_mib = container.file_size_bytes() as f64 / (1024.0 * 1024.0);
    let mut q4_cnt = 0usize;
    let mut q8_cnt = 0usize;
    let mut f16_cnt = 0usize;
    let mut f32_cnt = 0usize;
    for t in &container.tensors {
        match t.dtype {
            voice_hal::QuantDType::Q4_0G32 => q4_cnt += 1,
            voice_hal::QuantDType::Q8_0G32 => q8_cnt += 1,
            voice_hal::QuantDType::F16 => f16_cnt += 1,
            voice_hal::QuantDType::F32 => f32_cnt += 1,
            _ => {}
        }
    }
    println!(
        "Opened .qtts in {:.2}ms | arch={} model={} preset={} size={:.2} MiB sr={}Hz rate={:.2}Hz flags=0x{:x} tensors={} (Q4={} Q8={} F16={} F32={}) voices={} prefix_kv={}",
        open_ms,
        container.arch(),
        container.metadata.model_id,
        container.metadata.preset,
        size_mib,
        container.metadata.sample_rate,
        container.metadata.frame_rate_hz,
        container.flags,
        container.tensors.len(),
        q4_cnt,
        q8_cnt,
        f16_cnt,
        f32_cnt,
        container.metadata.voices.len(),
        container.prefix_kv.len(),
    );
    if !container.metadata.model_config.is_null() {
        println!(
            "  Embedded config.json: present ({} top-level keys)",
            container
                .metadata
                .model_config
                .as_object()
                .map(|m| m.len())
                .unwrap_or(0)
        );
    }
    if let Some(v) = &container.vocab {
        let pruned = (container.flags & voice_runtime::package::QTTS_FLAG_VOCAB_PRUNED) != 0;
        println!(
            "  {} Vocab: {} / {} tokens ({:.1}% kept), tokenizer_json={} bytes",
            if pruned { "Pruned" } else { "Full" },
            v.vocab_count,
            v.orig_vocab_size,
            (v.vocab_count as f64 / v.orig_vocab_size.max(1) as f64) * 100.0,
            v.tokenizer_json_len
        );
    }
    if let Some(dir) = repack_dir {
        let profile = DeviceProfile::probe();
        let t1 = Instant::now();
        let cache = container
            .open_or_build_repack_cache(&dir, profile.isa_tier)
            .expect("repack cache");
        println!(
            "  RepackCache [isa={:?} hit={} tensors={}]: {:.2}ms -> {}",
            cache.isa(),
            cache.was_cache_hit(),
            cache.tensor_count(),
            t1.elapsed().as_secs_f64() * 1000.0,
            cache.path().display()
        );
    }
}

fn parse_string_flag(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn read_peak_rss_mb() -> f64 {
    #[cfg(target_os = "linux")]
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
    #[cfg(target_os = "android")]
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

/// Write mono 16-bit PCM standard RIFF WAV file.
fn write_wav_pcm16_mono(path: &Path, sample_rate: u32, samples: &[f32]) -> std::io::Result<()> {
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * num_channels as u32 * (bits_per_sample as u32 / 8);
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let data_bytes: u32 = (samples.len() * 2) as u32;
    let riff_size: u32 = 36 + data_bytes;

    let mut f = File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    f.write_all(&1u16.to_le_bytes())?; // AudioFormat = 1 (PCM)
    f.write_all(&num_channels.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&bits_per_sample.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;

    let mut pcm_bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let q = (clamped * i16::MAX as f32).round() as i16;
        pcm_bytes.extend_from_slice(&q.to_le_bytes());
    }
    f.write_all(&pcm_bytes)?;
    f.flush()
}

fn compute_pcm_quality(pcm: &[f32]) -> (f64, f32, usize) {
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    let mut non_finite = 0usize;
    for &s in pcm {
        if !s.is_finite() {
            non_finite += 1;
        } else {
            sum_sq += (s as f64) * (s as f64);
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
    }
    let rms = if !pcm.is_empty() {
        (sum_sq / pcm.len() as f64).sqrt()
    } else {
        0.0
    };
    let rms_db = 20.0 * rms.max(1e-12).log10();
    (rms_db, peak, non_finite)
}

fn parse_optional_usize_flag(args: &[String], flag: &str) -> Option<usize> {
    parse_string_flag(args, flag).and_then(|s| s.parse::<usize>().ok())
}

fn run_synth(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <path>");
        std::process::exit(2);
    });
    let repack_dir = parse_string_flag(args, "--repack-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qtts_repack"));
    let text = parse_string_flag(args, "--text")
        .unwrap_or_else(|| "你好，欢迎收听有声书。".to_string());
    let rate = parse_string_flag(args, "--rate")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0)
        .clamp(0.5, 2.5);
    let out_wav = parse_string_flag(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/voxcpm_synth.wav"));
    let seed = parse_string_flag(args, "--seed")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(42);
    let ar_b1_threads_override = parse_optional_usize_flag(args, "--threads");
    let voc_threads_override = parse_optional_usize_flag(args, "--vocoder-threads");
    let accel_cfg = parse_accel_offload_config(args, AccelPolicy::Auto, PerfHint::Sustained, None)
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });
    let htp_perf = accel_cfg.initial_perf_hint;
    let vocoder_precision = parse_vocoder_precision_flag(args);

    let profile = DeviceProfile::probe();
    print_profile(&profile);

    let t_open = Instant::now();
    let container =
        QttsContainer::open(&ModelSource::FilePath(qtts_path.clone())).expect("open .qtts");
    reject_prosody_lm_for_tts_cli(&container, "synth");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    if container.arch() != ModelArch::VoxCpm15 {
        eprintln!(
            "Unsupported .qtts model architecture for synth: {}",
            container.arch()
        );
        std::process::exit(2);
    }

    let t_repack = Instant::now();
    let repack = container
        .open_or_build_repack_cache(&repack_dir, profile.isa_tier)
        .expect("open/build repack cache");
    let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;

    let timesteps = parse_usize_flag(args, "--timesteps", 6);
    let cfg_value = parse_string_flag(args, "--cfg")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(2.0);
    let vox_temp = parse_string_flag(args, "--temperature")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0);
    let max_patches = parse_usize_flag(args, "--max-patches", 2000);
    let no_retry = has_flag(args, "--no-retry");

    let t_bind = Instant::now();
    let dims_preview = VoxCpm15Dims::from_qtts(&container).expect("parse VoxCPM dims");
    let htp_bundle = resolve_voxcpm_htp_bundle(
        &profile,
        &repack_dir,
        container.model_fingerprint,
        dims_preview.is_v2,
        dims_preview.dit_mean_mode,
        &accel_cfg,
    );
    let exec_profile = htp_bundle.profile;
    let shared = VoxCpmSharedCache::from_qtts(&container).expect("load VoxCpmSharedCache");
    let vox = VoxCpm15Engine::load_with_bundle_and_precision(
        &container,
        &repack,
        profile.isa_tier,
        &shared,
        &htp_bundle,
        vocoder_precision.unwrap_or(VocoderPrecision::Auto),
    )
    .expect("load VoxCpm15Engine");
    let bind_ms = t_bind.elapsed().as_secs_f64() * 1000.0;

    let vox_cfg = VoxCpmGenerateConfig {
        text: text.clone(),
        max_len: max_patches,
        inference_timesteps: timesteps,
        cfg_value,
        temperature: vox_temp,
        retry_badcase: !no_retry,
        seed,
        perf_hint: htp_perf,
        ..Default::default()
    };

    let (mut pcm_f32, stats) = vox
        .synthesize_native_44k(
            &profile,
            &vox_cfg,
            ar_b1_threads_override,
            voc_threads_override,
            &CancelToken::new(),
        )
        .expect("VoxCPM synthesis failed");

    let native_sr = vox.dims.sample_rate;
    if (rate - 1.0).abs() >= 1e-3 && !pcm_f32.is_empty() {
        let scaler = SonicTimeScaler::new(native_sr as usize);
        pcm_f32 = scaler.process(&pcm_f32, rate);
    }

    let (rms_db, peak, non_finite) = compute_pcm_quality(&pcm_f32);
    let peak_rss_mb = read_peak_rss_mb();
    write_wav_pcm16_mono(&out_wav, native_sr, &pcm_f32).expect("write WAV file");

    let model_label = if vox.dims.is_v2 {
        "VoxCPM2"
    } else {
        "VoxCPM 1.5"
    };
    println!(
        "\n{} E2E Synthesis Complete [backend={} isa={:?} execution_profile={} loc_dit_backend={} loc_enc_backend={} htp_perf={}] -> {}\n  \
         text_tokens={} | patches={} (6.25Hz) | stopped_by_head={} | timesteps={} | cfg={:.2} | rate={:.2}x\n  \
         cpu_loc_dit_loaded={} | cpu_loc_enc_loaded={} | threads(ar={}, voc={}) | samples={} ({}Hz PCM16 mono) | non_finite={} | peak={:.4}\n  \
         open_ms={:.2} | repack_ms={:.2} (hit={}) | bind_ms={:.2} | ttfa_ms={:.2}\n  \
         prefill_ms={:.2} | lm_ms={:.2} | locdit_ms={:.2} | locenc_ms={:.2} | ar_dit_ms={:.2} | vae_ms={:.2}\n  \
         wall_ms={:.2} | audio_sec={:.3} | rtf={:.4} | peak_rss_mb={:.1} | rms_db={:.2}",
        model_label,
        vox.backend_name(),
        profile.isa_tier,
        exec_profile,
        vox.loc_dit_backend_name(),
        stats.loc_enc_backend,
        htp_perf,
        out_wav.display(),
        stats.text_tokens,
        stats.patches_generated,
        stats.stopped_by_head,
        timesteps,
        cfg_value,
        rate,
        vox.has_cpu_loc_dit(),
        stats.cpu_loc_enc_loaded,
        stats.ar_threads,
        stats.vocoder_threads,
        pcm_f32.len(),
        native_sr,
        non_finite,
        peak,
        open_ms,
        repack_ms,
        repack.was_cache_hit(),
        bind_ms,
        stats.ttfa_ms,
        stats.prefill_ms,
        stats.lm_ms,
        stats.locdit_ms,
        stats.locenc_ms,
        stats.ar_dit_ms,
        stats.vae_ms,
        stats.wall_ms,
        stats.audio_sec,
        stats.rtf,
        peak_rss_mb,
        rms_db,
    );
}

const STRESS_NOVEL_PARAGRAPHS: &[&str] = &[
    "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。他停下脚步，抬头望向黑沉沉的屋檐，听见瓦片上细密的雨声。片刻后，一阵急促的马蹄声从巷口由远及近传来，打破了整条街的死寂。来人勒住缰绳，翻身下马，手中紧握着一封沾满泥水的密信。灯火映照在他疲惫却坚定的脸上，仿佛一场席卷全城的风暴即将拉开序幕。",
    "茶楼二层的木窗微微颤动，窗外雨丝斜织成一片灰白的幕布。老掌柜端起粗瓷茶碗，轻轻吹散浮在水面的热气，目光却始终没有离开楼下的石板路。三个身披蓑衣的身影在牌坊下短暂停留，低声交谈了几句，便各自隐入不同的暗巷。屋内的铜漏滴答作响，每一声都像是敲在众人心头的警钟。谁都明白，天亮之前，这座古城恐怕再难恢复往日的宁静。",
    "书房里只点着一盏油灯，跳动的火苗将书架的影子拉得很长。少年展开泛黄的舆图，指尖沿着江岸的虚线缓缓移动，最终停在渡口旁的一处标记上。那里的水势一向湍急，寻常商船夜里绝不敢靠岸，却恰恰是最容易避开耳目的通道。窗外忽然传来三声轻叩，节奏不急不缓，正是约定的暗号。他迅速收起舆图，吹熄油灯，转身推开了通往后院的侧门。",
];

fn read_vm_rss_mb() -> f64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn read_battery_temp_c() -> Option<f64> {
    for path in &[
        "/sys/class/power_supply/battery/temp",
        "/sys/class/thermal/thermal_zone0/temp",
    ] {
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(v) = raw.trim().parse::<f64>() {
                return Some(if v > 1000.0 { v / 1000.0 } else if v > 100.0 { v / 10.0 } else { v });
            }
        }
    }
    None
}

fn run_stress(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <path>");
        std::process::exit(2);
    });
    let repack_dir = parse_string_flag(args, "--repack-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qtts_repack"));
    let rounds = parse_usize_flag(args, "--rounds", 3).max(1);
    let timesteps = parse_usize_flag(args, "--timesteps", 6);
    let paced_speed = parse_string_flag(args, "--paced")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v > 0.0);
    let out_wav = parse_string_flag(args, "--out").map(PathBuf::from);
    let seed_base = parse_string_flag(args, "--seed")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(42);

    let profile = DeviceProfile::probe();
    print_profile(&profile);

    let t_open = Instant::now();
    let container =
        QttsContainer::open(&ModelSource::FilePath(qtts_path.clone())).expect("open .qtts");
    reject_prosody_lm_for_tts_cli(&container, "synth");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let t_repack = Instant::now();
    let repack = container
        .open_or_build_repack_cache(&repack_dir, profile.isa_tier)
        .expect("open/build repack cache");
    let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;

    let total_paras = rounds * STRESS_NOVEL_PARAGRAPHS.len();
    let total_chars: usize = (0..total_paras)
        .map(|i| STRESS_NOVEL_PARAGRAPHS[i % STRESS_NOVEL_PARAGRAPHS.len()].chars().count())
        .sum();
    println!(
        "\n=== Sustained Chapter Stress Test: arch={:?} paragraphs={} chars={} open={:.2}ms repack={:.2}ms (hit={}) ===",
        container.arch(),
        total_paras,
        total_chars,
        open_ms,
        repack_ms,
        repack.was_cache_hit(),
    );

    let mut all_pcm: Vec<f32> = Vec::new();
    let mut total_audio_sec = 0.0f64;
    let mut total_wall_ms = 0.0f64;
    let mut min_rtf = f64::INFINITY;
    let mut max_rtf = 0.0f64;
    let rss_start = read_vm_rss_mb();
    let temp_start = read_battery_temp_c();
    let mut temp_peak = temp_start.unwrap_or(0.0);

    let out_sr: u32 = match container.arch() {
        ModelArch::VoxCpm15 => {
            let shared = VoxCpmSharedCache::from_qtts(&container).expect("load VoxCpmSharedCache");
            let vox = VoxCpm15Engine::load_with_bundle_and_precision(
                &container,
                &repack,
                profile.isa_tier,
                &shared,
                &voice_models::voxcpm15::accel::VoxCpmHtpBundle::cpu_only(),
                parse_vocoder_precision_flag(args).unwrap_or(VocoderPrecision::Auto),
            )
            .expect("load VoxCpm15Engine");
            let sr = vox.dims.sample_rate;
            for p_idx in 0..total_paras {
                let text = STRESS_NOVEL_PARAGRAPHS[p_idx % STRESS_NOVEL_PARAGRAPHS.len()];
                let sentences = split_sentences(text);
                let mut para_wall_ms = 0.0f64;
                let mut para_audio_sec = 0.0f64;
                let mut para_ttfa = 0.0f64;
                for (si, sent) in sentences.iter().enumerate() {
                    let cfg = VoxCpmGenerateConfig {
                        text: sent.clone(),
                        inference_timesteps: timesteps,
                        seed: seed_base + (p_idx * 16 + si) as u64,
                        ..Default::default()
                    };
                    let (pcm, st) = vox
                        .synthesize_native_44k(&profile, &cfg, None, None, &CancelToken::new())
                        .expect("VoxCPM stress synth");
                    if si == 0 {
                        para_ttfa = st.ttfa_ms;
                    }
                    para_wall_ms += st.wall_ms;
                    para_audio_sec += st.audio_sec;
                    if out_wav.is_some() {
                        all_pcm.extend_from_slice(&pcm);
                        all_pcm.resize(all_pcm.len() + (sr as usize * 160) / 1000, 0.0);
                    }
                }
                let rtf = para_wall_ms / (para_audio_sec * 1000.0).max(1e-6);
                min_rtf = min_rtf.min(rtf);
                max_rtf = max_rtf.max(rtf);
                total_audio_sec += para_audio_sec;
                total_wall_ms += para_wall_ms;
                let rss = read_vm_rss_mb();
                let peak_rss = read_peak_rss_mb();
                let temp = read_battery_temp_c();
                if let Some(t) = temp {
                    temp_peak = temp_peak.max(t);
                }
                println!(
                    "  [para {}/{}] chars={} audio={:.2}s wall={:.2}s rtf={:.4} ttfa={:.1}ms vm_rss={:.1}MB peak_rss={:.1}MB temp={}",
                    p_idx + 1,
                    total_paras,
                    text.chars().count(),
                    para_audio_sec,
                    para_wall_ms / 1000.0,
                    rtf,
                    para_ttfa,
                    rss,
                    peak_rss,
                    temp.map(|t| format!("{t:.1}C")).unwrap_or_else(|| "n/a".into()),
                );
                if let Some(spd) = paced_speed {
                    let play_ms = (para_audio_sec * 1000.0) / spd;
                    let sleep_ms = (play_ms - para_wall_ms).max(0.0) as u64;
                    if sleep_ms > 0 && p_idx + 1 < total_paras {
                        std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                    }
                }
            }
            sr
        }
        ModelArch::ProsodyLm => {
            eprintln!("QTTS model is a prosody_lm director model, not a TTS engine");
            std::process::exit(2);
        }
        ModelArch::Unknown(other) => {
            eprintln!("Unsupported .qtts model architecture for stress test: {other}");
            std::process::exit(2);
        }
    };

    let overall_rtf = total_wall_ms / (total_audio_sec * 1000.0).max(1e-6);
    let rss_end = read_vm_rss_mb();
    let peak_rss = read_peak_rss_mb();
    println!(
        "\n=== STRESS SUMMARY ===\n  \
         total_chars={} | total_audio={:.2}s ({:.2} min) | total_wall={:.2}s\n  \
         overall_rtf={:.4} (min={:.4}, max={:.4}) | 1.5x_ready={} | 2.0x_ready={}\n  \
         vm_rss: {:.1}MB -> {:.1}MB (peak={:.1}MB) | temp: {} -> peak {:.1}C",
        total_chars,
        total_audio_sec,
        total_audio_sec / 60.0,
        total_wall_ms / 1000.0,
        overall_rtf,
        min_rtf,
        max_rtf,
        overall_rtf <= 0.667,
        overall_rtf <= 0.50,
        rss_start,
        rss_end,
        peak_rss,
        temp_start.map(|t| format!("{t:.1}C")).unwrap_or_else(|| "n/a".into()),
        temp_peak,
    );

    if let Some(wav_path) = out_wav {
        write_wav_pcm16_mono(&wav_path, out_sr, &all_pcm).expect("write stress WAV");
        println!("  Saved full stress chapter WAV -> {}", wav_path.display());
    }
}

/// Real-time Android `AudioTrack` streaming continuity simulator exercising the EXACT production
/// 6-API pipeline (`init_engine` -> `synthesize_stream` -> `read_pcm_into` in 200 ms chunks).
///
/// Tracks `TTFA`, `underrun_count`, `total_stall_ms`, `max_stall_ms`, and E2E `RTF` across one or
/// more consecutive synthesis calls (to verify warm Prefix KV / VoxCPM voice-lock persistence!).
fn run_stream_sim(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <path>");
        std::process::exit(2);
    });
    let repack_dir = parse_string_flag(args, "--repack-dir")
        .unwrap_or_else(|| "/tmp/qtts_repack".to_string());
    let text_arg = parse_string_flag(args, "--text");
    let voice_arg = parse_string_flag(args, "--speaker")
        .or_else(|| parse_string_flag(args, "--voice"));
    let rate = parse_string_flag(args, "--rate")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0)
        .clamp(0.5, 2.5);
    let rounds = parse_usize_flag(args, "--rounds", 1).max(1);
    let out_wav = parse_string_flag(args, "--out").map(PathBuf::from);
    let pcm_budget_secs = parse_optional_usize_flag(args, "--pcm-budget-secs");
    let load_cfg = ModelLoadConfig {
        vocoder_precision: parse_vocoder_precision_flag(args),
        accel: parse_accel_offload_config(args, AccelPolicy::Auto, PerfHint::Balanced, None)
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            }),
    };

    let t_init = Instant::now();
    let profile = DeviceProfile::probe();
    let container = std::sync::Arc::new(
        QttsContainer::open(&ModelSource::FilePath(qtts_path.clone())).expect("open qtts"),
    );
    reject_prosody_lm_for_tts_cli(&container, "stream-sim");
    let cache_path = Path::new(&repack_dir);
    let pipeline: Box<dyn VoicePipeline> = match container.arch() {
        ModelArch::VoxCpm15 => {
            let vox = VoxCpm15Pipeline::from_container_with_config(container, cache_path, profile, &load_cfg)
                .expect("init VoxCpm15Pipeline");
            Box::new(if args.iter().any(|arg| arg == "--native-rate") {
                vox.with_native_output()
            } else {
                vox
            })
        }
        ModelArch::ProsodyLm => {
            eprintln!("QTTS model is a prosody_lm director model, not a TTS engine");
            std::process::exit(2);
        }
        ModelArch::Unknown(other) => {
            eprintln!("Unsupported .qtts arch: {other}");
            std::process::exit(2);
        }
    };
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    let voices = pipeline.list_voices();
    let voice_id = voice_arg.unwrap_or_else(|| {
        voices
            .first()
            .map(|v| v.voice_id.clone())
            .unwrap_or_else(|| "zh_narrator_calm".to_string())
    });
    println!(
        "=== REAL-TIME AUDIOTRACK STREAM-SIM ===\n  pipeline={} | qtts={} | init={:.2}ms | voice={} | rate={:.2}x | rounds={}",
        pipeline.pipeline_name(), qtts_path, init_ms, voice_id, rate, rounds
    );

    // Optional simulated sink. Unlike throughput mode, limit delivery to this
    // much unread audio, then drain at real time before starting another request.
    let pace_ms = parse_usize_flag(args, "--pace-ms", 0);
    let wait_until = |origin: Instant, end_sec: f64| {
        let delay = end_sec - origin.elapsed().as_secs_f64();
        if delay > 0.0 {
            std::thread::sleep(std::time::Duration::from_secs_f64(delay));
        }
    };
    if pace_ms > 0 {
        println!("  paced_sink_ms={pace_ms} (wall and RTF include consumer waits)");
    }

    let mut all_pcm_f32: Vec<f32> = Vec::new();
    let output_hz = pipeline.output_sample_rate();
    println!("  output_hz={output_hz}");
    let bytes_per_sec = (output_hz as f64) * (AUDIO_BYTES_PER_SAMPLE as f64);

    for r in 0..rounds {
        let text = text_arg
            .clone()
            .unwrap_or_else(|| STRESS_NOVEL_PARAGRAPHS[r % STRESS_NOVEL_PARAGRAPHS.len()].to_string());
        let t_req = Instant::now();
        let mut stream = pipeline
            .synthesize_stream(
                SynthesisRequest {
                    text: text.clone(),
                    voice_id: voice_id.clone(),
                    speech_rate: rate,
                },
                CancelToken::new(),
                ThermalLevel::None,
            )
            .expect("synthesize_stream");
        if let Some(secs) = pcm_budget_secs {
            let clamped = (secs as u64).clamp(3, 60);
            stream
                .configure_buffering(
                    Buffering::new(
                        std::time::Duration::ZERO,
                        std::time::Duration::from_secs(clamped),
                        FixedBudget,
                    )
                    .expect("valid PCM budget"),
                )
                .expect("configure stream buffering");
        }

        let mut buf = vec![0u8; output_hz as usize / 5 * AUDIO_BYTES_PER_SAMPLE];
        let mut ttfa_ms: Option<f64> = None;
        let mut play_origin: Option<Instant> = None;
        let mut playhead_end_sec = 0.0f64;
        let mut total_bytes = 0usize;
        let mut underrun_count = 0usize;
        let mut total_stall_ms = 0.0f64;
        let mut max_stall_ms = 0.0f64;
        let mut chunk_idx = 0usize;

        while let Some(meta) = stream.read_pcm_into(&mut buf).expect("read_pcm_into") {
            let n = meta.bytes_written as usize;
            if n > 0 {
                let now = Instant::now();
                let chunk_audio_sec = (n as f64) / bytes_per_sec;
                if ttfa_ms.is_none() {
                    ttfa_ms = Some(t_req.elapsed().as_secs_f64() * 1000.0);
                    play_origin = Some(now);
                    playhead_end_sec = chunk_audio_sec;
                } else {
                    let elapsed_play = play_origin.unwrap().elapsed().as_secs_f64();
                    if elapsed_play > playhead_end_sec {
                        let stall_ms = (elapsed_play - playhead_end_sec) * 1000.0;
                        underrun_count += 1;
                        total_stall_ms += stall_ms;
                        max_stall_ms = max_stall_ms.max(stall_ms);
                        println!(
                            "    [UNDERRUN #{underrun_count}] at play_t={:.2}s (chunk {chunk_idx}): stall={:.1}ms",
                            elapsed_play, stall_ms
                        );
                        playhead_end_sec = elapsed_play + chunk_audio_sec;
                    } else {
                        playhead_end_sec += chunk_audio_sec;
                    }
                }
                total_bytes += n;
                chunk_idx += 1;

                if out_wav.is_some() {
                    for &pair in buf[..n].as_chunks::<2>().0 {
                        let s = i16::from_le_bytes(pair) as f32 / 32768.0;
                        all_pcm_f32.push(s);
                    }
                }
            }
            if pace_ms > 0 {
                if let Some(origin) = play_origin {
                    wait_until(origin, playhead_end_sec - pace_ms as f64 / 1000.0);
                }
            }
            if meta.is_final {
                break;
            }
        }

        if pace_ms > 0 {
            if let Some(origin) = play_origin {
                wait_until(origin, playhead_end_sec);
            }
        }
        let wall_sec = t_req.elapsed().as_secs_f64();
        let audio_sec = (total_bytes as f64) / bytes_per_sec;
        let rtf = wall_sec / audio_sec.max(1e-6);
        println!(
            "  [round {}/{}] chars={} | audio={:.2}s | wall={:.2}s | RTF={:.4} | TTFA={:.1}ms | underruns={} | total_stall={:.1}ms | max_stall={:.1}ms | vm_rss={:.1}MB",
            r + 1,
            rounds,
            text.chars().count(),
            audio_sec,
            wall_sec,
            rtf,
            ttfa_ms.unwrap_or(0.0),
            underrun_count,
            total_stall_ms,
            max_stall_ms,
            read_vm_rss_mb(),
        );
        if std::env::var("VOICE_PRINT_OBS").as_deref() == Ok("1") {
            if let Some(obs) = stream.observation() {
                obs.update(|f| {
                    let p = f.patches.max(1) as f64;
                    println!(
                        "    [obs] anchor_ms={:.1} prefill_ms={:.1} lm_ms={:.1} ({:.2}/p) dit_ms={:.1} ({:.2}/p) vae_ms={:.1} ({:.2}/p) total_ms={:.1} audit_ms={:.1} patches={} first_patch_ms={:.1} first_emit_ms={:.1} setup_ms={:.1}",
                        f.anchor_ms,
                        f.prefill,
                        f.lm,
                        f.lm / p,
                        f.dit,
                        f.dit / p,
                        f.vae,
                        f.vae / p,
                        f.total.unwrap_or(-1.0),
                        f.audit_ms,
                        f.patches,
                        f.first_patch_ms.unwrap_or(-1.0),
                        f.first_emit_ms.unwrap_or(-1.0),
                        f.setup_ms.unwrap_or(-1.0),
                    );
                    for &op in voice_runtime::observation::Op::ALL {
                        let m = f.metrics[op as usize];
                        let avg = if m.calls > 0 {
                            (m.ns as f64 / 1_000_000.0) / m.calls as f64
                        } else {
                            0.0
                        };
                        println!(
                            "    [op] {} calls={} total_ms={:.1} avg_ms={:.2} bad={} failed={}",
                            op.name(),
                            m.calls,
                            m.ns as f64 / 1_000_000.0,
                            avg,
                            m.bad,
                            m.failed,
                        );
                    }
                });
            }
        }
        if out_wav.is_some() && r + 1 < rounds {
            all_pcm_f32.resize(all_pcm_f32.len() + (output_hz as usize * 350) / 1000, 0.0);
        }
    }

    if let Some(wav_path) = out_wav {
        write_wav_pcm16_mono(&wav_path, output_hz, &all_pcm_f32)
            .expect("write stream-sim WAV");
        println!("  Saved streamed {output_hz} Hz WAV -> {}", wav_path.display());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Vox2BatchExecPlan {
    requested_batch: usize,
    effective_batch: usize,
    offloads_lm: bool,
    use_single_sentence_loop: bool,
}

fn parse_vox2_batch_config(args: &[String]) -> Result<(usize, AccelOffloadConfig), String> {
    let requested_batch = parse_usize_flag(args, "--batch-size", 4).clamp(1, 4);
    let default_batch_policy = AccelPolicy::Hybrid {
        prefer_batch4: requested_batch > 1,
        offload_locenc: true,
    };
    let accel_cfg = parse_accel_offload_config(
        args,
        default_batch_policy,
        PerfHint::Sustained,
        Some(requested_batch > 1),
    )?;
    if requested_batch > 1 && matches!(accel_cfg.policy, AccelPolicy::FullAccel) {
        return Err(format!(
            "Conflicting flags: --batch-size {requested_batch} cannot be combined with Full-Accel LM (--htp-lm / --accel-policy full). \
             Use --accel-policy auto to detect Full-Accel B4 capability, --accel-policy hybrid-b4 for Hybrid, or --batch-size 1 for explicit Full-Accel B=1."
        ));
    }
    Ok((requested_batch, accel_cfg))
}

fn plan_vox2_batch_execution(
    requested_batch: usize,
    exec_profile: voice_runtime::accel::ExecutionProfile,
    lock_voice: bool,
    has_loc_dit_b4: bool,
    has_loc_enc_b4: bool,
) -> Vox2BatchExecPlan {
    let offloads_lm = exec_profile.offloads_lm();
    let use_single_sentence_loop = if requested_batch == 1 {
        offloads_lm || lock_voice
    } else {
        offloads_lm && !(has_loc_dit_b4 && has_loc_enc_b4)
    };
    let effective_batch = if use_single_sentence_loop {
        1
    } else {
        requested_batch
    };
    Vox2BatchExecPlan {
        requested_batch,
        effective_batch,
        offloads_lm,
        use_single_sentence_loop,
    }
}

fn format_vox2_power_loop_header(
    rounds: usize,
    pace_rate: f64,
    plan: Vox2BatchExecPlan,
) -> String {
    format!(
        "=== Steady-State Power Loop Summary (rounds={}, pace={:.2}x, requested_batch={}, effective_batch={}, htp_lm={}) ===",
        rounds,
        pace_rate,
        plan.requested_batch,
        plan.effective_batch,
        plan.offloads_lm,
    )
}

fn format_vox2_benchmark_header(
    model_label: &str,
    backend_name: &str,
    isa_tier: voice_hal::IsaTier,
    plan: Vox2BatchExecPlan,
    execution_profile: &str,
    accel_perf: PerfHint,
) -> String {
    format!(
        "{model_label} Multi-Sentence Batch Benchmark [backend={backend_name} isa={isa_tier:?} requested_batch={} effective_batch={} execution_profile={execution_profile} htp_lm={} accel_perf={accel_perf}]",
        plan.requested_batch,
        plan.effective_batch,
        plan.offloads_lm,
    )
}

fn run_bench_vox2_batch(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <voxcpm2.qtts>");
        std::process::exit(2);
    });
    let repack_dir = parse_string_flag(args, "--repack-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qtts_repack"));
    let (requested_batch, accel_cfg) = parse_vox2_batch_config(args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let htp_perf = accel_cfg.initial_perf_hint;
    let vocoder_precision = parse_vocoder_precision_flag(args);
    let timesteps = parse_usize_flag(args, "--timesteps", 6);
    let cfg_value = parse_string_flag(args, "--cfg")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(2.0);
    let temperature = parse_string_flag(args, "--temperature")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0);
    let max_patches = parse_usize_flag(args, "--max-patches", 2000);
    let ar_threads_override = parse_optional_usize_flag(args, "--threads");
    let voc_threads_override = parse_optional_usize_flag(args, "--vocoder-threads");
    let seed = parse_string_flag(args, "--seed")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(42);
    let rounds = parse_usize_flag(args, "--rounds", 1).max(1);
    let pace_rate = parse_string_flag(args, "--pace-rate")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let lock_voice = has_flag(args, "--lock-voice");
    let use_kv_prefix_cache = !has_flag(args, "--no-kv-prefix-cache");
    let use_legado_corpus = has_flag(args, "--legado");
    let out_wav = parse_string_flag(args, "--out").map(PathBuf::from);
    let sentences: Vec<String> = match parse_string_flag(args, "--text") {
        Some(t) => split_sentences(&t),
        None if use_legado_corpus => vec![
            "推开木门，微凉的夜风迎面吹了进来。".to_string(),
            "他低头看了眼掌心的铜钥匙，没有说话。".to_string(),
            "走廊尽头的油灯轻轻晃动，影子拉得很长。".to_string(),
            "远处钟楼敲响了三下，街道彻底安静下来。".to_string(),
            "她把旧信折叠好，轻轻放进外套内侧口袋。".to_string(),
            "明天清晨的第一班火车，绝不能再错过了。".to_string(),
        ],
        None => DEFAULT_VOX2_BATCH_SENTENCES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    };

    let profile = DeviceProfile::probe();
    print_profile(&profile);

    let t_open = Instant::now();
    let container =
        QttsContainer::open(&ModelSource::FilePath(qtts_path.clone())).expect("open .qtts");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    if container.arch() != ModelArch::VoxCpm15 {
        eprintln!(
            "bench-vox2-batch requires a VoxCPM .qtts model, got {:?}",
            container.arch()
        );
        std::process::exit(2);
    }

    let t_repack = Instant::now();
    let repack = container
        .open_or_build_repack_cache(&repack_dir, profile.isa_tier)
        .expect("open/build repack cache");
    let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;

    let t_bind = Instant::now();
    let dims_preview = VoxCpm15Dims::from_qtts(&container).expect("parse VoxCPM dims");
    let htp_bundle = resolve_voxcpm_htp_bundle(
        &profile,
        &repack_dir,
        container.model_fingerprint,
        dims_preview.is_v2,
        dims_preview.dit_mean_mode,
        &accel_cfg,
    );
    let shared = VoxCpmSharedCache::from_qtts(&container).expect("load VoxCpmSharedCache");
    let vox = VoxCpm15Engine::load_with_bundle_and_precision(
        &container,
        &repack,
        profile.isa_tier,
        &shared,
        &htp_bundle,
        vocoder_precision.unwrap_or(VocoderPrecision::Auto),
    )
    .expect("load VoxCpm15Engine");
    let bind_ms = t_bind.elapsed().as_secs_f64() * 1000.0;

    let vox_cfg = VoxCpmGenerateConfig {
        max_len: max_patches,
        inference_timesteps: timesteps,
        cfg_value,
        temperature,
        retry_badcase: false,
        seed,
        perf_hint: htp_perf,
        use_ref_audio_prefix_cache: use_kv_prefix_cache,
        ..Default::default()
    };

    let mut locked_prompt: Option<voice_models::voxcpm15::VoxCpmVoicePrompt> = None;

    let native_sr = vox.dims.sample_rate;
    let mut last_pcm = Vec::new();
    let mut last_stats = voice_models::voxcpm15::VoxCpmBatchStats::default();
    let mut total_active_ms = 0.0f64;
    let mut total_sleep_ms = 0.0f64;
    let mut total_audio_sec = 0.0f64;
    let mut total_prefill_ms = 0.0f64;
    let mut total_lm_ms = 0.0f64;
    let mut total_locdit_ms = 0.0f64;
    let mut total_locenc_ms = 0.0f64;
    let mut total_vae_ms = 0.0f64;
    let t_session = Instant::now();

    let exec_plan = plan_vox2_batch_execution(
        requested_batch,
        vox.execution_profile(),
        lock_voice,
        vox.has_loc_dit_b4(),
        vox.has_loc_enc_b4(),
    );
    if exec_plan.requested_batch != exec_plan.effective_batch {
        eprintln!(
            "  [bench-vox2-batch] note: policy `{}` resolved to `{}` (offloads_lm={}); running effective_batch={} (requested_batch={})",
            accel_cfg.policy,
            vox.execution_profile(),
            exec_plan.offloads_lm,
            exec_plan.effective_batch,
            exec_plan.requested_batch,
        );
    }

    for round_idx in 0..rounds {
        let t_round = Instant::now();
        let (pcm_f32, stats) = if exec_plan.use_single_sentence_loop {
            let mut all_pcm = Vec::new();
            let mut st = voice_models::voxcpm15::VoxCpmBatchStats {
                sentences: sentences.len(),
                batch_size: 1,
                execution_profile: vox.execution_profile().to_string(),
                loc_dit_backend: vox.loc_dit_backend_name().to_string(),
                loc_enc_backend: vox.loc_enc_backend_name().to_string(),
                cpu_loc_dit_loaded: vox.has_cpu_loc_dit(),
                cpu_loc_enc_loaded: vox.has_cpu_loc_enc(),
                ..Default::default()
            };
            let mut per_sentence_prefill_ms = Vec::with_capacity(sentences.len());
            for (s_idx, s) in sentences.iter().enumerate() {
                let mut scfg = vox_cfg.clone();
                scfg.text = s.clone();
                scfg.seed = seed.wrapping_add(s_idx as u64);
                scfg.prompt = locked_prompt.clone();
                let out = vox
                    .synthesize_native_44k_with_patches(
                        &profile,
                        &scfg,
                        ar_threads_override,
                        voc_threads_override,
                        &CancelToken::new(),
                    )
                    .expect("VoxCPM Full-NPU B=1 synthesis failed");
                let (spcm, spatches, sstats) = (out.pcm, out.patches, out.stats);
                if lock_voice
                    && locked_prompt.is_none()
                    && sstats.stopped_by_head
                    && spatches.len() >= 6
                {
                    let keep_n = spatches
                        .len()
                        .min(voice_models::voxcpm15::VOXCPM2_REF_PREFIX_MAX_PATCHES);
                    let ref_patches = spatches[..keep_n].to_vec();
                    let ar_pool = ClusterThreadPool::for_role(
                        &profile,
                        ClusterRole::PerfSteady,
                        ar_threads_override.or(Some(4)),
                    );
                    let cached_embeds = vox
                        .preencode_prompt_patches(
                            &ar_pool,
                            &ref_patches,
                            htp_perf,
                            &CancelToken::new(),
                        )
                        .ok();
                    locked_prompt = Some(voice_models::voxcpm15::VoxCpmVoicePrompt::new(
                        s.clone(),
                        ref_patches,
                        cached_embeds,
                    ));
                }
                per_sentence_prefill_ms.push(sstats.prefill_ms);
                st.per_sentence_patches.push(sstats.patches_generated);
                st.total_patches += sstats.patches_generated;
                st.prefill_ms += sstats.prefill_ms;
                st.lm_ms += sstats.lm_ms;
                st.locdit_ms += sstats.locdit_ms;
                st.locenc_ms += sstats.locenc_ms;
                st.vae_ms += sstats.vae_ms;
                if s_idx == 0 {
                    st.ttfa_ms = sstats.ttfa_ms;
                }
                all_pcm.extend_from_slice(&spcm);
            }
            if round_idx == 0 || rounds == 1 {
                println!(
                    "  [prefill_per_sentence_ms] {:?} (lock_voice={} kv_prefix_cache={})",
                    per_sentence_prefill_ms
                        .iter()
                        .map(|v| format!("{v:.1}"))
                        .collect::<Vec<_>>(),
                    lock_voice,
                    use_kv_prefix_cache,
                );
            }
            st.wall_ms = t_round.elapsed().as_secs_f64() * 1000.0;
            st.audio_sec = all_pcm.len() as f64 / native_sr as f64;
            st.rtf = if st.audio_sec > 0.0 {
                (st.wall_ms / 1000.0) / st.audio_sec
            } else {
                0.0
            };
            st.peak_rss_mb = read_peak_rss_mb();
            (all_pcm, st)
        } else {
            vox.synthesize_sentences_batch(
                &sentences,
                exec_plan.effective_batch,
                &vox_cfg,
                &profile,
                ar_threads_override,
                voc_threads_override,
                &CancelToken::new(),
            )
            .expect("VoxCPM batch synthesis failed")
        };

        let round_active_ms = t_round.elapsed().as_secs_f64() * 1000.0;
        let mut round_sleep_ms = 0.0f64;
        if pace_rate > 0.0 && round_idx + 1 < rounds {
            let target_ms = (stats.audio_sec / pace_rate) * 1000.0;
            if target_ms > round_active_ms {
                round_sleep_ms = target_ms - round_active_ms;
                std::thread::sleep(std::time::Duration::from_secs_f64(round_sleep_ms / 1000.0));
            }
        }
        total_active_ms += round_active_ms;
        total_sleep_ms += round_sleep_ms;
        total_audio_sec += stats.audio_sec;
        total_prefill_ms += stats.prefill_ms;
        total_lm_ms += stats.lm_ms;
        total_locdit_ms += stats.locdit_ms;
        total_locenc_ms += stats.locenc_ms;
        total_vae_ms += stats.vae_ms;
        if rounds > 1 {
            println!(
                "  [round {:02}/{}] requested_batch={} effective_batch={} htp_lm={} | audio={:.2}s | active={:.2}s | sleep={:.2}s | rtf={:.4} | lm={:.0}ms dit={:.0}ms enc={:.0}ms pre={:.0}ms",
                round_idx + 1,
                rounds,
                exec_plan.requested_batch,
                stats.batch_size,
                exec_plan.offloads_lm,
                stats.audio_sec,
                round_active_ms / 1000.0,
                round_sleep_ms / 1000.0,
                stats.rtf,
                stats.lm_ms,
                stats.locdit_ms,
                stats.locenc_ms,
                stats.prefill_ms,
            );
        }
        last_pcm = pcm_f32;
        last_stats = stats;
    }
    let session_wall_sec = t_session.elapsed().as_secs_f64();
    let (pcm_f32, stats) = (last_pcm, last_stats);
    if rounds > 1 {
        let duty_pct = if session_wall_sec > 0.0 {
            (total_active_ms / 1000.0) / session_wall_sec * 100.0
        } else {
            0.0
        };
        let power_hdr = format_vox2_power_loop_header(rounds, pace_rate, exec_plan);
        println!(
            "\n{power_hdr}\n  \
             session_wall={:.2}s | active={:.2}s ({:.1}% duty) | sleep={:.2}s | total_audio={:.2}s | avg_rtf={:.4}\n  \
             sum_ms: prefill={:.0} lm={:.0} locdit={:.0} locenc={:.0} vae={:.0} | peak_rss={:.1} MB",
            session_wall_sec,
            total_active_ms / 1000.0,
            duty_pct,
            total_sleep_ms / 1000.0,
            total_audio_sec,
            (total_active_ms / 1000.0) / total_audio_sec.max(1e-6),
            total_prefill_ms,
            total_lm_ms,
            total_locdit_ms,
            total_locenc_ms,
            total_vae_ms,
            read_peak_rss_mb(),
        );
    }

    let (rms_db, peak, non_finite) = compute_pcm_quality(&pcm_f32);
    if let Some(wav_path) = out_wav.as_ref() {
        write_wav_pcm16_mono(wav_path, native_sr, &pcm_f32).expect("write WAV file");
    }

    let model_label = if vox.dims.is_v2 {
        "VoxCPM2"
    } else {
        "VoxCPM 1.5"
    };
    let bench_hdr = format_vox2_benchmark_header(
        model_label,
        vox.backend_name(),
        profile.isa_tier,
        exec_plan,
        &stats.execution_profile,
        htp_perf,
    );
    println!("\n{bench_hdr}");
    for (i, s) in sentences.iter().enumerate() {
        println!(
            "  [{:02}] patches={:3} text={:?}",
            i + 1,
            stats.per_sentence_patches.get(i).copied().unwrap_or(0),
            s,
        );
    }
    println!(
        "  loc_dit_backend={} (b4={}, cpu_loaded={}) | loc_enc_backend={} (b4={}, cpu_loaded={})\n  \
         sentences={} | total_patches={} | timesteps={} | cfg={:.2} | samples={} ({}Hz PCM16 mono) | non_finite={} | peak={:.4}\n  \
         open_ms={:.2} | repack_ms={:.2} (hit={}) | bind_ms={:.2} | ttfa_ms={:.2}\n  \
         prefill_ms={:.2} | lm_ms={:.2} | locdit_ms={:.2} | locenc_ms={:.2} | vae_ms={:.2}\n  \
         wall_ms={:.2} | audio_sec={:.3} | rtf={:.4} | peak_rss_mb={:.1} | rms_db={:.2}",
        stats.loc_dit_backend,
        stats.loc_dit_b4_active,
        stats.cpu_loc_dit_loaded,
        stats.loc_enc_backend,
        stats.loc_enc_b4_active,
        stats.cpu_loc_enc_loaded,
        stats.sentences,
        stats.total_patches,
        timesteps,
        cfg_value,
        pcm_f32.len(),
        native_sr,
        non_finite,
        peak,
        open_ms,
        repack_ms,
        repack.was_cache_hit(),
        bind_ms,
        stats.ttfa_ms,
        stats.prefill_ms,
        stats.lm_ms,
        stats.locdit_ms,
        stats.locenc_ms,
        stats.vae_ms,
        stats.wall_ms,
        stats.audio_sec,
        stats.rtf,
        stats.peak_rss_mb,
        rms_db,
    );
    if let Some(wav_path) = out_wav.as_ref() {
        println!("  Saved WAV -> {}", wav_path.display());
    }
}

fn run_probe_device(args: &[String]) {
    let mut emit_json = false;
    let mut emit_md = false;
    let mut run_bench = true;
    let mut bench_ms: u64 = 2000;
    let mut out_json: Option<PathBuf> = None;
    let mut out_md: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => emit_json = true,
            "--markdown" | "--md" => emit_md = true,
            "--skip-bench" => run_bench = false,
            "--bench-ms" => {
                i += 1;
                let raw = args.get(i).unwrap_or_else(|| {
                    eprintln!("probe-device: --bench-ms requires a value");
                    std::process::exit(2);
                });
                bench_ms = raw.parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("probe-device: invalid --bench-ms value: {raw}");
                    std::process::exit(2);
                });
            }
            "--out-json" => {
                i += 1;
                let raw = args.get(i).unwrap_or_else(|| {
                    eprintln!("probe-device: --out-json requires a path");
                    std::process::exit(2);
                });
                out_json = Some(PathBuf::from(raw));
            }
            "--out-md" => {
                i += 1;
                let raw = args.get(i).unwrap_or_else(|| {
                    eprintln!("probe-device: --out-md requires a path");
                    std::process::exit(2);
                });
                out_md = Some(PathBuf::from(raw));
            }
            other => {
                eprintln!("probe-device: unknown flag: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let mut opts = voice_hal::probe_report::ProbeOptions::cli_default(
        env!("CARGO_PKG_VERSION"),
        run_bench,
    );
    opts.bench_budget_ms = bench_ms;
    let report = voice_hal::probe_report::DeviceProbeReport::collect(&opts);
    let json = report.to_json();
    let md = report.to_markdown();

    if let Some(path) = out_json {
        if let Err(e) = std::fs::write(&path, &json) {
            eprintln!("probe-device: failed to write {}: {e}", path.display());
            std::process::exit(1);
        }
    }
    if let Some(path) = out_md {
        if let Err(e) = std::fs::write(&path, &md) {
            eprintln!("probe-device: failed to write {}: {e}", path.display());
            std::process::exit(1);
        }
    }

    if emit_json && !emit_md {
        print!("{json}");
    } else if emit_md && !emit_json {
        print!("{md}");
    } else if emit_json && emit_md {
        println!("{md}");
        println!("{json}");
    } else {
        print!("{md}");
    }
}

#[cfg(test)]
mod probe_device_tests {
    #[test]
    fn probe_report_json_parses_cleanly_with_serde_json() {
        let opts = voice_hal::probe_report::ProbeOptions::cli_default("0.1.0", false);
        let report = voice_hal::probe_report::DeviceProbeReport::collect(&opts);
        let json = report.to_json();
        let parsed: serde_json::Value =
            serde_json::from_str(&json).expect("probe_report JSON must be valid JSON");
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["report_kind"], "bellbird-device-report");
        assert_eq!(parsed["collector"]["source"], "voice-cli");
        assert!(parsed["cpu"]["logical_cores"].as_u64().unwrap_or(0) >= 1);
        assert!(parsed["soc"]["registry_match"]["auth_policy"].is_string());
        assert!(parsed["qualcomm_fastrpc"]["dlopen_libcdsprpc_status"].is_string());
        assert!(parsed["nnapi"]["status"].is_string());
        assert!(parsed["vulkan_compute"]["status"].is_string());
    }

    fn svec(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn unified_accel_cli_flags_and_legacy_shim_validation() {
        use super::parse_accel_offload_config;
        use voice_runtime::accel::{AccelPolicy, PerfHint};

        // 1. Unified flags parse cleanly
        let c1 = parse_accel_offload_config(
            &svec("--plugin-dir /p --graph-dir /g --accel-policy hybrid-b4 --accel-perf eco"),
            AccelPolicy::Auto,
            PerfHint::Sustained,
            None,
        )
        .unwrap();
        assert_eq!(
            c1.policy,
            AccelPolicy::Hybrid {
                prefer_batch4: true,
                offload_locenc: true,
            }
        );
        assert_eq!(c1.initial_perf_hint, PerfHint::Eco);
        assert_eq!(c1.plugin_dir.as_deref(), Some(std::path::Path::new("/p")));
        assert_eq!(c1.graph_dir.as_deref(), Some(std::path::Path::new("/g")));

        // 2. Legacy flags map cleanly when --accel-policy is absent
        let c2 = parse_accel_offload_config(
            &svec("--no-htp-lm --no-locenc-htp --htp-perf balanced"),
            AccelPolicy::Auto,
            PerfHint::Sustained,
            None,
        )
        .unwrap();
        assert_eq!(
            c2.policy,
            AccelPolicy::Hybrid {
                prefer_batch4: false,
                offload_locenc: false,
            }
        );
        assert_eq!(c2.initial_perf_hint, PerfHint::Balanced);

        let c3 = parse_accel_offload_config(
            &svec("--htp-lm"),
            AccelPolicy::Hybrid {
                prefer_batch4: false,
                offload_locenc: true,
            },
            PerfHint::Sustained,
            Some(false),
        )
        .unwrap();
        assert_eq!(c3.policy, AccelPolicy::FullAccel);

        // 3. Contradictory combinations rejected explicitly
        for bad in [
            "--accel-policy full --no-htp-lm",
            "--accel-policy auto --htp-lm",
            "--accel-policy hybrid --no-locenc-htp",
            "--htp-lm --no-htp-lm",
            "--htp-lm --no-locenc-htp",
            "--accel-perf balanced --htp-perf sustained",
            "--accel-policy turbo",
            "--accel-perf nitro",
            "--accel-policy",
            "--graph-dir",
        ] {
            assert!(
                parse_accel_offload_config(
                    &svec(bad),
                    AccelPolicy::Auto,
                    PerfHint::Balanced,
                    None
                )
                .is_err(),
                "expected error for: {bad}"
            );
        }
    }

    #[test]
    fn vox2_full_accel_batch_requires_both_b4_graphs() {
        use voice_runtime::accel::{AccelTarget, ExecutionProfile};

        let profile = ExecutionProfile::FullAccel(AccelTarget::from_tag("qnn:v79").unwrap());
        for (dit, enc, expected) in [(true, true, 4), (true, false, 1), (false, true, 1)] {
            let plan = super::plan_vox2_batch_execution(4, profile, false, dit, enc);
            assert_eq!(plan.effective_batch, expected);
            assert_eq!(plan.use_single_sentence_loop, expected == 1);
            assert!(plan.offloads_lm);
        }
    }

    #[test]
    fn vox2_batch_rejects_full_accel_conflicts_and_reports_effective_batch_truthfully() {
        use super::{
            format_vox2_benchmark_header, format_vox2_power_loop_header, parse_vox2_batch_config,
            plan_vox2_batch_execution,
        };
        use voice_hal::IsaTier;
        use voice_runtime::accel::{AccelPolicy, AccelTarget, ExecutionProfile, PerfHint};

        // 1. Explicit B>1 (or default B=4) + Full-Accel LM MUST fail before model load
        for bad in [
            "--batch-size 4 --htp-lm",
            "--batch-size 2 --htp-lm",
            "--htp-lm",
            "--batch-size 4 --accel-policy full",
            "--batch-size 2 --accel-policy full-accel",
            "--accel-policy full",
        ] {
            let err = parse_vox2_batch_config(&svec(bad)).unwrap_err();
            assert!(
                err.contains("B=1") && err.contains("hybrid-b4") && err.contains("--accel-policy auto"),
                "unexpected error for `{bad}`: {err}"
            );
        }

        // 2. Valid combinations parse cleanly
        let (b1_full, c_b1_full) = parse_vox2_batch_config(&svec("--batch-size 1 --htp-lm")).unwrap();
        assert_eq!(b1_full, 1);
        assert_eq!(c_b1_full.policy, AccelPolicy::FullAccel);

        let (b1_full2, c_b1_full2) =
            parse_vox2_batch_config(&svec("--batch-size 1 --accel-policy full")).unwrap();
        assert_eq!(b1_full2, 1);
        assert_eq!(c_b1_full2.policy, AccelPolicy::FullAccel);

        let (b4_auto, c_b4_auto) =
            parse_vox2_batch_config(&svec("--batch-size 4 --accel-policy auto")).unwrap();
        assert_eq!(b4_auto, 4);
        assert_eq!(c_b4_auto.policy, AccelPolicy::Auto);

        let (b4_def, c_b4_def) = parse_vox2_batch_config(&svec("--batch-size 4")).unwrap();
        assert_eq!(b4_def, 4);
        assert_eq!(
            c_b4_def.policy,
            AccelPolicy::Hybrid {
                prefer_batch4: true,
                offload_locenc: true,
            }
        );

        // 3. Summary truth: Auto + requested_batch=4 resolving to FullAccel without B4 graphs executes B=1 and reports BOTH
        let target_v79 = AccelTarget::from_tag("qnn:v79").unwrap();
        let p_auto_full =
            plan_vox2_batch_execution(4, ExecutionProfile::FullAccel(target_v79), false, false, false);
        assert_eq!(p_auto_full.requested_batch, 4);
        assert_eq!(p_auto_full.effective_batch, 1);
        assert!(p_auto_full.offloads_lm);
        assert!(p_auto_full.use_single_sentence_loop);
        let loop_hdr = format_vox2_power_loop_header(4, 1.5, p_auto_full);
        assert!(loop_hdr.contains("requested_batch=4"));
        assert!(loop_hdr.contains("effective_batch=1"));
        assert!(loop_hdr.contains("htp_lm=true"));
        let bench_hdr = format_vox2_benchmark_header(
            "VoxCPM2",
            "voxcpm2",
            IsaTier::ArmI8mm,
            p_auto_full,
            "full-accel:qnn:v79",
            PerfHint::Sustained,
        );
        assert!(bench_hdr.contains("requested_batch=4"));
        assert!(bench_hdr.contains("effective_batch=1"));
        assert!(bench_hdr.contains("htp_lm=true"));

        // 4. Summary truth: B=1 + FullAccel falling back to CpuOnly / HybridAccel MUST report htp_lm=false!
        let p_fallback_cpu =
            plan_vox2_batch_execution(1, ExecutionProfile::CpuOnly, true, false, false);
        assert_eq!(p_fallback_cpu.requested_batch, 1);
        assert_eq!(p_fallback_cpu.effective_batch, 1);
        assert!(!p_fallback_cpu.offloads_lm);
        assert!(p_fallback_cpu.use_single_sentence_loop);
        let fb_loop = format_vox2_power_loop_header(2, 1.0, p_fallback_cpu);
        assert!(fb_loop.contains("htp_lm=false"));
        let fb_bench = format_vox2_benchmark_header(
            "VoxCPM2",
            "voxcpm2",
            IsaTier::ArmI8mm,
            p_fallback_cpu,
            "cpu-only",
            PerfHint::Balanced,
        );
        assert!(fb_bench.contains("htp_lm=false"));

        // 5. Hybrid B4 executes B=4 and reports requested=4, effective=4, htp_lm=false
        let p_hyb4 =
            plan_vox2_batch_execution(4, ExecutionProfile::HybridAccel(target_v79), false, true, true);
        assert_eq!(p_hyb4.requested_batch, 4);
        assert_eq!(p_hyb4.effective_batch, 4);
        assert!(!p_hyb4.offloads_lm);
        assert!(!p_hyb4.use_single_sentence_loop);
    }
}
