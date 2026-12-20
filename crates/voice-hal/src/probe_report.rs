//! Shared hardware & sandbox capability probe report (`schema_version = 1`).
//!
//! Compiled ONLY when the `device-probe` Cargo feature is enabled (`voice-cli` and
//! `Bellbird-Detect.apk`), never inside production `libvoice_engine.so`.
//!
//! Design invariants:
//! - Zero vendor NPU SDK static linking (`dlopen` only for `libcdsprpc.so`, `libneuralnetworks.so`,
//!   and `libvulkan.so`, with RAII teardown on every exit path).
//! - Strict privacy allowlist: NEVER reads or emits IMEI, Android ID, serial numbers, MAC
//!   addresses, IMSI, Wi-Fi SSIDs, usernames, or arbitrary host paths.
//! - Modular staged probes so Android's same-UID `:probe` service can execute risky probes
//!   separately with a watchdog and preserve partial results on driver crash/timeout.
//! - Zero extra crate dependencies (self-contained JSON and Markdown serializers with independent
//!   escaping and non-finite float -> `null` handling).

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crate::arena::StaticArena;
use crate::kleidiai::{KleidiCpuBackend, RepackedQ4Matrix};
use crate::quant::{CanonicalQ4G32, DEFAULT_GROUP_SIZE};
use crate::soc_registry::{
    authorize_accel, resolve_soc_identity, AccelAuthPolicy, SocIdentityResolution,
};
use crate::thread_pool::{ClusterRole, ClusterThreadPool};
use crate::topology::{
    probe_raw_core_signals, read_android_sysprop, ClusterKind, CoreRawSignals, DeviceProfile,
    OwnedSocSignals,
};

pub const PROBE_REPORT_SCHEMA_VERSION: u32 = 1;
pub const PROBE_REPORT_KIND: &str = "bellbird-device-report";

/// Metadata identifying the collector surface (`detect-apk` vs `voice-cli`).
#[derive(Debug, Clone)]
pub struct ProbeCollectorInfo {
    pub source: String,
    pub app_version: String,
    pub sandbox_context: String,
}

impl ProbeCollectorInfo {
    pub fn cli(version: &str) -> Self {
        Self {
            source: "voice-cli".to_string(),
            app_version: sanitize_token(version, 32),
            sandbox_context: "shell".to_string(),
        }
    }

    pub fn detect_apk(version: &str) -> Self {
        Self {
            source: "detect-apk".to_string(),
            app_version: sanitize_token(version, 32),
            sandbox_context: "untrusted_app".to_string(),
        }
    }
}

/// Sanitized device & OS metadata (strict privacy allowlist).
#[derive(Debug, Clone, Default)]
pub struct DeviceOsInfo {
    pub brand: Option<String>,
    pub manufacturer: Option<String>,
    pub model: Option<String>,
    pub device: Option<String>,
    pub android_release: Option<String>,
    pub sdk_int: Option<u32>,
    pub abi: String,
    pub total_ram_mb: Option<u64>,
    pub available_ram_mb: Option<u64>,
    pub swap_total_mb: Option<u64>,
    pub page_size_bytes: u64,
    pub adpf_hint_api: bool,
    pub thermal_api: bool,
    pub audio_output_sample_rate_hz: Option<u32>,
    pub audio_output_frames_per_buffer: Option<u32>,
}

/// Sanitized SoC identity and registry match outcome.
#[derive(Debug, Clone, Default)]
pub struct SocProbeInfo {
    pub ro_soc_manufacturer: Option<String>,
    pub ro_soc_model: Option<String>,
    pub ro_hardware: Option<String>,
    pub ro_hardware_chipname: Option<String>,
    pub ro_board_platform: Option<String>,
    pub ro_mediatek_platform: Option<String>,
    pub ro_product_board: Option<String>,
    pub soc0_machine: Option<String>,
    pub soc0_id: Option<String>,
    pub soc0_family: Option<String>,
    pub matched_id: Option<String>,
    pub marketing_name: Option<String>,
    pub vendor: Option<String>,
    pub backend: Option<String>,
    pub target_tag: Option<String>,
    pub status: String,
    pub conflict: bool,
    pub auth_policy: String,
    pub auth_reason: Option<String>,
}

/// Cluster summary in the report.
#[derive(Debug, Clone)]
pub struct ClusterReport {
    pub kind: &'static str,
    pub core_ids: Vec<usize>,
    pub max_freq_khz: u64,
    pub l2_cache_kb: u64,
}

/// Bounded 2-second KleidiAI microbenchmark outcome.
#[derive(Debug, Clone)]
pub struct KleidiBenchReport {
    pub status: String,
    pub isa_tier: String,
    pub has_arm_kernels: bool,
    pub threads: usize,
    pub n: usize,
    pub k: usize,
    pub duration_ms: u64,
    pub m1_ms: Option<f64>,
    pub m4_ms: Option<f64>,
    pub m1_gflops: Option<f64>,
    pub m4_gflops: Option<f64>,
}

impl KleidiBenchReport {
    pub fn skipped() -> Self {
        Self {
            status: "skipped".to_string(),
            isa_tier: "unknown".to_string(),
            has_arm_kernels: false,
            threads: 0,
            n: 0,
            k: 0,
            duration_ms: 0,
            m1_ms: None,
            m4_ms: None,
            m1_gflops: None,
            m4_gflops: None,
        }
    }

    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            ..Self::skipped()
        }
    }
}

/// CPU topology, ISA features, raw per-core signals, and KleidiAI benchmark.
#[derive(Debug, Clone)]
pub struct CpuProbeInfo {
    pub arch: String,
    pub logical_cores: usize,
    pub isa_tier: String,
    pub hwcap_hex: String,
    pub hwcap2_hex: String,
    pub arm_fp16: bool,
    pub arm_dotprod: bool,
    pub arm_i8mm: bool,
    pub arm_bf16: bool,
    pub arm_sve2: bool,
    pub arm_sme: bool,
    pub arm_sme2: bool,
    pub x86_avx2: bool,
    pub x86_avx512f: bool,
    pub live_allowed_cpus: Vec<usize>,
    pub clusters: Vec<ClusterReport>,
    pub cores: Vec<CoreRawSignals>,
    pub kleidiai_bench: KleidiBenchReport,
}

/// Discrete filesystem/access check status (never conflating EACCES / ENOENT / unknown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathAccessStatus {
    Ok,
    Denied,
    NotFound,
    Other,
}

impl PathAccessStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Denied => "eacces",
            Self::NotFound => "enoent",
            Self::Other => "other",
        }
    }
}

/// Isolated runtime `dlopen` + Qualcomm CDSP silicon capability probe result.
#[derive(Debug, Clone)]
pub struct FastRpcRuntimeProbe {
    pub dlopen_status: String,
    pub dlopen_error_code: Option<String>,
    pub cdsp_hexagon_arch: Option<u16>,
    pub cdsp_arch_ver_hex: Option<String>,
    pub cdsp_vtcm_mb: Option<u32>,
    pub cdsp_hvx_128b_units: Option<u32>,
    pub cdsp_unsigned_pd: Option<bool>,
    pub opencl_dlopen_status: String,
    pub mtk_neuron_dlopen_status: String,
}

impl FastRpcRuntimeProbe {
    pub fn failed(status: &str) -> Self {
        let st = sanitize_token(status, 24);
        Self {
            dlopen_status: st.clone(),
            dlopen_error_code: Some(st),
            cdsp_hexagon_arch: None,
            cdsp_arch_ver_hex: None,
            cdsp_vtcm_mb: None,
            cdsp_hvx_128b_units: None,
            cdsp_unsigned_pd: None,
            opencl_dlopen_status: "skipped".to_string(),
            mtk_neuron_dlopen_status: "skipped".to_string(),
        }
    }

    /// Encode as a compact, single-line ASCII `key=val;` string for IPC between `:probe` and UI.
    pub fn encode_ipc(&self) -> String {
        let mut parts = Vec::with_capacity(9);
        parts.push(format!("dl={}", sanitize_token(&self.dlopen_status, 24)));
        if let Some(err) = &self.dlopen_error_code {
            let clean = sanitize_token(err, 32);
            if !clean.is_empty() {
                parts.push(format!("err={clean}"));
            }
        }
        if let Some(arch) = self.cdsp_hexagon_arch {
            parts.push(format!("arch={arch}"));
        }
        if let Some(hex) = &self.cdsp_arch_ver_hex {
            let clean = sanitize_token(hex, 24);
            if !clean.is_empty() {
                parts.push(format!("arch_hex={clean}"));
            }
        }
        if let Some(vtcm) = self.cdsp_vtcm_mb {
            parts.push(format!("vtcm_mb={vtcm}"));
        }
        if let Some(hvx) = self.cdsp_hvx_128b_units {
            parts.push(format!("hvx128={hvx}"));
        }
        if let Some(upd) = self.cdsp_unsigned_pd {
            parts.push(format!("upd={}", if upd { 1 } else { 0 }));
        }
        parts.push(format!("ocl={}", sanitize_token(&self.opencl_dlopen_status, 24)));
        parts.push(format!(
            "mtk={}",
            sanitize_token(&self.mtk_neuron_dlopen_status, 24)
        ));
        parts.join(";")
    }

    /// Decode an IPC string (also accepts legacy plain status strings like `"crashed"` / `"timeout"`).
    pub fn decode_ipc(raw: &str, legacy_err: Option<&str>) -> Self {
        let trimmed = raw.trim();
        if !trimmed.contains('=') {
            let st = if trimmed.is_empty() { "skipped" } else { trimmed };
            let mut out = Self::failed(st);
            out.dlopen_error_code = legacy_err
                .filter(|s| !s.is_empty())
                .map(|s| sanitize_token(s, 32));
            return out;
        }
        let mut out = Self {
            dlopen_status: "skipped".to_string(),
            dlopen_error_code: None,
            cdsp_hexagon_arch: None,
            cdsp_arch_ver_hex: None,
            cdsp_vtcm_mb: None,
            cdsp_hvx_128b_units: None,
            cdsp_unsigned_pd: None,
            opencl_dlopen_status: "skipped".to_string(),
            mtk_neuron_dlopen_status: "skipped".to_string(),
        };
        for pair in trimmed.split(';') {
            let Some((k, v)) = pair.split_once('=') else {
                continue;
            };
            match k {
                "dl" => out.dlopen_status = sanitize_token(v, 24),
                "err" => out.dlopen_error_code = Some(sanitize_token(v, 32)),
                "arch" => out.cdsp_hexagon_arch = v.parse::<u16>().ok(),
                "arch_hex" => out.cdsp_arch_ver_hex = Some(sanitize_token(v, 24)),
                "vtcm_mb" => out.cdsp_vtcm_mb = v.parse::<u32>().ok(),
                "hvx128" => out.cdsp_hvx_128b_units = v.parse::<u32>().ok(),
                "upd" => out.cdsp_unsigned_pd = Some(v == "1"),
                "ocl" => out.opencl_dlopen_status = sanitize_token(v, 24),
                "mtk" => out.mtk_neuron_dlopen_status = sanitize_token(v, 24),
                _ => {}
            }
        }
        out
    }
}

/// Layered Qualcomm FastRPC & cross-vendor runtime library sandbox diagnostic.
#[derive(Debug, Clone)]
pub struct FastRpcProbeInfo {
    pub status: String,
    pub nodes: Vec<(String, PathAccessStatus)>,
    pub vendor_libcdsprpc_stat: PathAccessStatus,
    pub vendor_dsp_cdsp_stat: PathAccessStatus,
    pub dlopen_libcdsprpc_status: String,
    pub dlopen_error_code: Option<String>,
    pub cdsp_hexagon_arch: Option<u16>,
    pub cdsp_arch_ver_hex: Option<String>,
    pub cdsp_vtcm_mb: Option<u32>,
    pub cdsp_hvx_128b_units: Option<u32>,
    pub cdsp_unsigned_pd: Option<bool>,
    pub opencl_dlopen_status: String,
    pub mtk_neuron_dlopen_status: String,
    pub public_libs_status: String,
    pub vendor_public_libs: Vec<String>,
}

impl FastRpcProbeInfo {
    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            nodes: Vec::new(),
            vendor_libcdsprpc_stat: PathAccessStatus::Other,
            vendor_dsp_cdsp_stat: PathAccessStatus::Other,
            dlopen_libcdsprpc_status: sanitize_token(status, 24),
            dlopen_error_code: Some(sanitize_token(status, 32)),
            cdsp_hexagon_arch: None,
            cdsp_arch_ver_hex: None,
            cdsp_vtcm_mb: None,
            cdsp_hvx_128b_units: None,
            cdsp_unsigned_pd: None,
            opencl_dlopen_status: "skipped".to_string(),
            mtk_neuron_dlopen_status: "skipped".to_string(),
            public_libs_status: sanitize_token(status, 24),
            vendor_public_libs: Vec::new(),
        }
    }

    /// Combine already-collected safe layers (nodes/stat/public libs) with a separately
    /// executed `dlopen("libcdsprpc.so")` status (e.g. from `:probe` isolated worker).
    pub fn with_dlopen_result(
        mut self,
        dlopen_status: &str,
        dlopen_error_code: Option<&str>,
    ) -> Self {
        self.dlopen_libcdsprpc_status = sanitize_token(dlopen_status, 24);
        self.dlopen_error_code = dlopen_error_code.map(|s| sanitize_token(s, 32));
        if self.dlopen_libcdsprpc_status == "crashed" || self.dlopen_libcdsprpc_status == "timeout"
        {
            self.status = "partial".to_string();
        }
        self
    }

    /// Combine safe layers with the full isolated runtime probe (FastRPC + CDSP caps + OpenCL/Neuron).
    pub fn with_runtime_probe(mut self, rt: FastRpcRuntimeProbe) -> Self {
        self.dlopen_libcdsprpc_status = sanitize_token(&rt.dlopen_status, 24);
        self.dlopen_error_code = rt.dlopen_error_code.map(|s| sanitize_token(&s, 32));
        self.cdsp_hexagon_arch = rt.cdsp_hexagon_arch;
        self.cdsp_arch_ver_hex = rt.cdsp_arch_ver_hex;
        self.cdsp_vtcm_mb = rt.cdsp_vtcm_mb;
        self.cdsp_hvx_128b_units = rt.cdsp_hvx_128b_units;
        self.cdsp_unsigned_pd = rt.cdsp_unsigned_pd;
        self.opencl_dlopen_status = sanitize_token(&rt.opencl_dlopen_status, 24);
        self.mtk_neuron_dlopen_status = sanitize_token(&rt.mtk_neuron_dlopen_status, 24);
        if self.dlopen_libcdsprpc_status == "crashed" || self.dlopen_libcdsprpc_status == "timeout"
        {
            self.status = "partial".to_string();
        }
        self
    }
}

/// One discovered Android `ANeuralNetworks` device.
#[derive(Debug, Clone)]
pub struct NnapiDeviceInfo {
    pub name: String,
    pub version: String,
    pub device_type: String,
    pub feature_level: Option<i64>,
}

/// `ANeuralNetworks` dynamic enumeration outcome.
#[derive(Debug, Clone)]
pub struct NnapiProbeInfo {
    pub status: String,
    pub deprecated_on_android_15: bool,
    pub devices: Vec<NnapiDeviceInfo>,
}

impl NnapiProbeInfo {
    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            deprecated_on_android_15: false,
            devices: Vec::new(),
        }
    }
}

/// One discovered Vulkan Compute physical device.
#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub vendor_id_hex: String,
    pub device_type: String,
    pub api_version: String,
    pub driver_version_hex: String,
    pub compute_queue_count: u32,
    pub max_compute_shared_memory_bytes: u32,
    pub max_compute_workgroup_invocations: u32,
    pub max_compute_workgroup_size: [u32; 3],
    pub subgroup_size: Option<u32>,
    pub subgroup_arithmetic: Option<bool>,
    pub subgroup_shuffle: Option<bool>,
    pub shader_float16: Option<bool>,
    pub shader_int8: Option<bool>,
    pub storage_16bit: Option<bool>,
    pub storage_8bit: Option<bool>,
    pub shader_integer_dot_product: Option<bool>,
    pub cooperative_matrix: Option<bool>,
    pub device_local_mb: u64,
    pub uma_inferred: bool,
}

/// Vulkan Compute dynamic probe outcome.
#[derive(Debug, Clone)]
pub struct VulkanProbeInfo {
    pub status: String,
    pub devices: Vec<VulkanDeviceInfo>,
}

impl VulkanProbeInfo {
    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            devices: Vec::new(),
        }
    }
}

/// Complete sanitized hardware & sandbox probe report (`bellbird-device-report.v1`).
#[derive(Debug, Clone)]
pub struct DeviceProbeReport {
    pub collector: ProbeCollectorInfo,
    pub device: DeviceOsInfo,
    pub soc: SocProbeInfo,
    pub cpu: CpuProbeInfo,
    pub qualcomm_fastrpc: FastRpcProbeInfo,
    pub nnapi: NnapiProbeInfo,
    pub vulkan_compute: VulkanProbeInfo,
}

/// Configuration for running `DeviceProbeReport::collect`.
#[derive(Debug, Clone)]
pub struct ProbeOptions {
    pub collector: ProbeCollectorInfo,
    pub run_bench: bool,
    pub bench_budget_ms: u64,
    pub run_fastrpc: bool,
    pub run_nnapi: bool,
    pub run_vulkan: bool,
}

impl ProbeOptions {
    pub fn cli_default(version: &str, run_bench: bool) -> Self {
        Self {
            collector: ProbeCollectorInfo::cli(version),
            run_bench,
            bench_budget_ms: 2000,
            run_fastrpc: true,
            run_nnapi: true,
            run_vulkan: true,
        }
    }
}

impl DeviceProbeReport {
    /// Collect all enabled probe sections synchronously.
    pub fn collect(opts: &ProbeOptions) -> Self {
        let (device, soc, mut cpu) = probe_base_info();
        if opts.run_bench {
            cpu.kleidiai_bench = probe_kleidiai_microbench(opts.bench_budget_ms);
        }
        let qualcomm_fastrpc = if opts.run_fastrpc {
            probe_qualcomm_fastrpc()
        } else {
            FastRpcProbeInfo::failed("skipped")
        };
        let nnapi = if opts.run_nnapi {
            probe_nnapi(device.sdk_int)
        } else {
            NnapiProbeInfo::failed("skipped")
        };
        let vulkan_compute = if opts.run_vulkan {
            probe_vulkan_compute()
        } else {
            VulkanProbeInfo::failed("skipped")
        };
        Self {
            collector: opts.collector.clone(),
            device,
            soc,
            cpu,
            qualcomm_fastrpc,
            nnapi,
            vulkan_compute,
        }
    }

    /// Render strict, sanitized JSON matching `bellbird-device-report` schema v1.
    pub fn to_json(&self) -> String {
        let bench_json = kleidi_bench_to_json(&self.cpu.kleidiai_bench);
        let fastrpc_json = fastrpc_to_json(&self.qualcomm_fastrpc);
        let nnapi_json = nnapi_to_json(&self.nnapi);
        let vulkan_json = vulkan_to_json(&self.vulkan_compute);
        assemble_staged_report_json(
            &self.collector,
            &self.device,
            &self.soc,
            &self.cpu,
            &bench_json,
            &fastrpc_json,
            &nnapi_json,
            &vulkan_json,
        )
    }

    /// Render a GitHub Issue / PR friendly sanitized Markdown report.
    pub fn to_markdown(&self) -> String {
        let bench_row = kleidi_bench_md_value(&self.cpu.kleidiai_bench);
        let (fastrpc_row, libs_row) = fastrpc_md_values(&self.qualcomm_fastrpc);
        let nnapi_row = nnapi_md_value(&self.nnapi);
        let vulkan_row = vulkan_md_value(&self.vulkan_compute);
        let readiness = compute_readiness_verdict(&self.soc, &self.cpu, &self.qualcomm_fastrpc, &vulkan_row);
        assemble_staged_report_markdown(
            &self.collector,
            &self.device,
            &self.soc,
            &self.cpu,
            &readiness,
            &bench_row,
            &fastrpc_row,
            &libs_row,
            &nnapi_row,
            &vulkan_row,
        )
    }
}

/// Serialize `KleidiBenchReport` as a JSON object fragment.
pub fn kleidi_bench_to_json(b: &KleidiBenchReport) -> String {
    let mut s = String::with_capacity(256);
    s.push_str("{\n");
    let _ = writeln!(s, "      \"status\": {},", json_str(&b.status));
    let _ = writeln!(s, "      \"isa_tier\": {},", json_str(&b.isa_tier));
    let _ = writeln!(s, "      \"has_arm_kernels\": {},", b.has_arm_kernels);
    let _ = writeln!(s, "      \"threads\": {},", b.threads);
    let _ = writeln!(s, "      \"n\": {},", b.n);
    let _ = writeln!(s, "      \"k\": {},", b.k);
    let _ = writeln!(s, "      \"duration_ms\": {},", b.duration_ms);
    let _ = writeln!(s, "      \"m1_ms\": {},", json_opt_f64(b.m1_ms));
    let _ = writeln!(s, "      \"m4_ms\": {},", json_opt_f64(b.m4_ms));
    let _ = writeln!(s, "      \"m1_gflops\": {},", json_opt_f64(b.m1_gflops));
    let _ = writeln!(s, "      \"m4_gflops\": {}", json_opt_f64(b.m4_gflops));
    s.push_str("    }");
    s
}

/// Compute a concise developer readiness summary from real probed hardware & sandbox facts.
pub fn compute_readiness_verdict(
    soc: &SocProbeInfo,
    cpu: &CpuProbeInfo,
    fastrpc: &FastRpcProbeInfo,
    vulkan_row: &str,
) -> String {
    let mut parts = Vec::new();
    if soc.vendor.as_deref() == Some("qualcomm") || fastrpc.dlopen_libcdsprpc_status == "ok" {
        if fastrpc.dlopen_libcdsprpc_status == "ok" {
            let mut si = Vec::new();
            if let Some(a) = fastrpc.cdsp_hexagon_arch {
                si.push(format!("silicon=v{a}"));
            }
            if let Some(v) = fastrpc.cdsp_vtcm_mb {
                si.push(format!("VTCM={v}MB"));
            }
            if let Some(h) = fastrpc.cdsp_hvx_128b_units {
                si.push(format!("HVX={h}x128B"));
            }
            if let Some(u) = fastrpc.cdsp_unsigned_pd {
                si.push(format!("unsigned_pd={u}"));
            }
            let detail = if si.is_empty() {
                String::new()
            } else {
                format!(" ({})", si.join(", "))
            };
            match soc.auth_policy.as_str() {
                "authoritative" => {
                    let tag = soc.target_tag.as_deref().unwrap_or("qnn");
                    parts.push(format!("QNN HTP: READY [{tag}]{detail}"));
                }
                _ => {
                    let st = &soc.status;
                    parts.push(format!("QNN HTP: CANDIDATE [{st}]{detail}"));
                }
            }
        } else if soc.auth_policy == "authoritative" {
            parts.push(format!(
                "QNN HTP: BLOCKED (FastRPC={} -> CPU fallback)",
                fastrpc.dlopen_libcdsprpc_status
            ));
        }
    }
    parts.push(format!("CPU KleidiAI: {}", cpu.isa_tier));
    if fastrpc.opencl_dlopen_status == "ok" {
        parts.push("OpenCL: ok".to_string());
    }
    if fastrpc.mtk_neuron_dlopen_status == "ok" {
        parts.push("MTK Neuron: ok".to_string());
    }
    if !vulkan_row.starts_with("status=") && !vulkan_row.is_empty() {
        parts.push("Vulkan: ok".to_string());
    }
    parts.join(" · ")
}

/// Serialize `FastRpcProbeInfo` as a JSON object fragment.
pub fn fastrpc_to_json(f: &FastRpcProbeInfo) -> String {
    let mut s = String::with_capacity(512);
    s.push_str("{\n");
    let _ = writeln!(s, "    \"status\": {},", json_str(&f.status));
    s.push_str("    \"nodes\": {");
    for (i, (node, st)) in f.nodes.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{}: {}", json_str(node), json_str(st.as_str()));
    }
    s.push_str("},\n");
    let _ = writeln!(
        s,
        "    \"vendor_libcdsprpc_stat\": {},",
        json_str(f.vendor_libcdsprpc_stat.as_str())
    );
    let _ = writeln!(
        s,
        "    \"vendor_dsp_cdsp_stat\": {},",
        json_str(f.vendor_dsp_cdsp_stat.as_str())
    );
    let _ = writeln!(
        s,
        "    \"dlopen_libcdsprpc_status\": {},",
        json_str(&f.dlopen_libcdsprpc_status)
    );
    let _ = writeln!(
        s,
        "    \"dlopen_error_code\": {},",
        json_opt_str(&f.dlopen_error_code)
    );
    let _ = writeln!(
        s,
        "    \"cdsp_hexagon_arch\": {},",
        json_opt_u64(f.cdsp_hexagon_arch.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"cdsp_arch_ver_hex\": {},",
        json_opt_str(&f.cdsp_arch_ver_hex)
    );
    let _ = writeln!(
        s,
        "    \"cdsp_vtcm_mb\": {},",
        json_opt_u64(f.cdsp_vtcm_mb.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"cdsp_hvx_128b_units\": {},",
        json_opt_u64(f.cdsp_hvx_128b_units.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"cdsp_unsigned_pd\": {},",
        json_opt_bool(f.cdsp_unsigned_pd)
    );
    let _ = writeln!(
        s,
        "    \"opencl_dlopen_status\": {},",
        json_str(&f.opencl_dlopen_status)
    );
    let _ = writeln!(
        s,
        "    \"mtk_neuron_dlopen_status\": {},",
        json_str(&f.mtk_neuron_dlopen_status)
    );
    let _ = writeln!(
        s,
        "    \"public_libs_status\": {},",
        json_str(&f.public_libs_status)
    );
    s.push_str("    \"vendor_public_libs\": [");
    for (i, lib) in f.vendor_public_libs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&json_str(lib));
    }
    s.push_str("]\n  }");
    s
}

/// Serialize `NnapiProbeInfo` as a JSON object fragment.
pub fn nnapi_to_json(n: &NnapiProbeInfo) -> String {
    let mut s = String::with_capacity(384);
    s.push_str("{\n");
    let _ = writeln!(s, "    \"status\": {},", json_str(&n.status));
    let _ = writeln!(
        s,
        "    \"deprecated_on_android_15\": {},",
        n.deprecated_on_android_15
    );
    s.push_str("    \"devices\": [");
    for (i, d) in n.devices.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let _ = write!(
            s,
            "      {{\"name\": {}, \"version\": {}, \"type\": {}, \"feature_level\": {}}}",
            json_str(&d.name),
            json_str(&d.version),
            json_str(&d.device_type),
            json_opt_i64(d.feature_level)
        );
    }
    if !n.devices.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("]\n  }");
    s
}

/// Serialize `VulkanProbeInfo` as a JSON object fragment.
pub fn vulkan_to_json(v: &VulkanProbeInfo) -> String {
    let mut s = String::with_capacity(512);
    s.push_str("{\n");
    let _ = writeln!(s, "    \"status\": {},", json_str(&v.status));
    s.push_str("    \"devices\": [");
    for (i, d) in v.devices.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let _ = write!(
            s,
            "      {{\"name\": {}, \"vendor_id\": {}, \"device_type\": {}, \"api_version\": {}, \"driver_version\": {}, \"compute_queue_count\": {}, \"max_compute_shared_memory_bytes\": {}, \"max_compute_workgroup_invocations\": {}, \"max_compute_workgroup_size\": [{}, {}, {}], \"subgroup_size\": {}, \"subgroup_arithmetic\": {}, \"subgroup_shuffle\": {}, \"shader_float16\": {}, \"shader_int8\": {}, \"storage_16bit\": {}, \"storage_8bit\": {}, \"shader_integer_dot_product\": {}, \"cooperative_matrix\": {}, \"device_local_mb\": {}, \"uma_inferred\": {}}}",
            json_str(&d.name),
            json_str(&d.vendor_id_hex),
            json_str(&d.device_type),
            json_str(&d.api_version),
            json_str(&d.driver_version_hex),
            d.compute_queue_count,
            d.max_compute_shared_memory_bytes,
            d.max_compute_workgroup_invocations,
            d.max_compute_workgroup_size[0],
            d.max_compute_workgroup_size[1],
            d.max_compute_workgroup_size[2],
            json_opt_u64(d.subgroup_size.map(u64::from)),
            json_opt_bool(d.subgroup_arithmetic),
            json_opt_bool(d.subgroup_shuffle),
            json_opt_bool(d.shader_float16),
            json_opt_bool(d.shader_int8),
            json_opt_bool(d.storage_16bit),
            json_opt_bool(d.storage_8bit),
            json_opt_bool(d.shader_integer_dot_product),
            json_opt_bool(d.cooperative_matrix),
            d.device_local_mb,
            d.uma_inferred
        );
    }
    if !v.devices.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("]\n  }");
    s
}

pub fn kleidi_bench_md_value(b: &KleidiBenchReport) -> String {
    if b.status == "ok" {
        format!(
            "{}T · M=1 {} ms ({} GFLOP/s) · M=4 {} ms ({} GFLOP/s) · {} ms wall",
            b.threads,
            fmt_opt_f64(b.m1_ms, 2),
            fmt_opt_f64(b.m1_gflops, 2),
            fmt_opt_f64(b.m4_ms, 2),
            fmt_opt_f64(b.m4_gflops, 2),
            b.duration_ms
        )
    } else {
        b.status.clone()
    }
}

pub fn fastrpc_md_values(f: &FastRpcProbeInfo) -> (String, String) {
    let nodes_str = f
        .nodes
        .iter()
        .map(|(n, st)| format!("{}={}", n, st.as_str()))
        .collect::<Vec<_>>()
        .join(", ");
    let mut cdsp_parts = Vec::new();
    if let Some(a) = f.cdsp_hexagon_arch {
        cdsp_parts.push(format!("v{a}"));
    }
    if let Some(v) = f.cdsp_vtcm_mb {
        cdsp_parts.push(format!("VTCM={v}MB"));
    }
    if let Some(h) = f.cdsp_hvx_128b_units {
        cdsp_parts.push(format!("HVX={h}x128B"));
    }
    if let Some(u) = f.cdsp_unsigned_pd {
        cdsp_parts.push(format!("unsigned_pd={u}"));
    }
    let cdsp_seg = if cdsp_parts.is_empty() {
        String::new()
    } else {
        format!(" · CDSP: {}", cdsp_parts.join(", "))
    };
    let fastrpc_row = format!(
        "dlopen(libcdsprpc.so)={}{} · /vendor/lib64/libcdsprpc.so={} · /vendor/dsp/cdsp={} · nodes: {} · OpenCL={} · MTK-Neuron={}",
        f.dlopen_libcdsprpc_status,
        cdsp_seg,
        f.vendor_libcdsprpc_stat.as_str(),
        f.vendor_dsp_cdsp_stat.as_str(),
        if nodes_str.is_empty() { "none" } else { &nodes_str },
        f.opencl_dlopen_status,
        f.mtk_neuron_dlopen_status,
    );
    let libs_row = if f.vendor_public_libs.is_empty() {
        format!("none (status={})", f.public_libs_status)
    } else {
        f.vendor_public_libs.join(", ")
    };
    (fastrpc_row, libs_row)
}

pub fn nnapi_md_value(n: &NnapiProbeInfo) -> String {
    if n.devices.is_empty() {
        format!("status={}", n.status)
    } else {
        n.devices
            .iter()
            .map(|d| {
                format!(
                    "{} ({}, FL={})",
                    d.name,
                    d.device_type,
                    d.feature_level
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "N/A".to_string())
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

pub fn vulkan_md_value(v: &VulkanProbeInfo) -> String {
    if v.devices.is_empty() {
        format!("status={}", v.status)
    } else {
        let fmt_opt_b = |b: Option<bool>| match b {
            Some(true) => "true",
            Some(false) => "false",
            None => "N/A",
        };
        v.devices
            .iter()
            .map(|d| {
                format!(
                    "{} (API {}, shmem={}KB, sg={}, sg_arith={}, sg_shuf={}, fp16={}, int8={}, s16={}, s8={}, int8_dot={}, coop_mat={}, uma_inferred={})",
                    d.name,
                    d.api_version,
                    d.max_compute_shared_memory_bytes / 1024,
                    d.subgroup_size
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "N/A".to_string()),
                    fmt_opt_b(d.subgroup_arithmetic),
                    fmt_opt_b(d.subgroup_shuffle),
                    fmt_opt_b(d.shader_float16),
                    fmt_opt_b(d.shader_int8),
                    fmt_opt_b(d.storage_16bit),
                    fmt_opt_b(d.storage_8bit),
                    fmt_opt_b(d.shader_integer_dot_product),
                    fmt_opt_b(d.cooperative_matrix),
                    d.uma_inferred
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// Assemble a complete schema-v1 JSON report from base info + staged JSON object fragments.
#[allow(clippy::too_many_arguments)]
pub fn assemble_staged_report_json(
    collector: &ProbeCollectorInfo,
    device: &DeviceOsInfo,
    soc: &SocProbeInfo,
    cpu: &CpuProbeInfo,
    bench_json: &str,
    fastrpc_json: &str,
    nnapi_json: &str,
    vulkan_json: &str,
) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str("{\n");
    let _ = writeln!(s, "  \"schema_version\": {},", PROBE_REPORT_SCHEMA_VERSION);
    let _ = writeln!(s, "  \"report_kind\": {},", json_str(PROBE_REPORT_KIND));

    s.push_str("  \"collector\": {\n");
    let _ = writeln!(s, "    \"source\": {},", json_str(&collector.source));
    let _ = writeln!(s, "    \"app_version\": {},", json_str(&collector.app_version));
    let _ = writeln!(
        s,
        "    \"sandbox_context\": {}",
        json_str(&collector.sandbox_context)
    );
    s.push_str("  },\n");

    s.push_str("  \"device\": {\n");
    let _ = writeln!(s, "    \"brand\": {},", json_opt_str(&device.brand));
    let _ = writeln!(
        s,
        "    \"manufacturer\": {},",
        json_opt_str(&device.manufacturer)
    );
    let _ = writeln!(s, "    \"model\": {},", json_opt_str(&device.model));
    let _ = writeln!(s, "    \"device\": {},", json_opt_str(&device.device));
    let _ = writeln!(
        s,
        "    \"android_release\": {},",
        json_opt_str(&device.android_release)
    );
    let _ = writeln!(
        s,
        "    \"sdk_int\": {},",
        json_opt_u64(device.sdk_int.map(u64::from))
    );
    let _ = writeln!(s, "    \"abi\": {},", json_str(&device.abi));
    let _ = writeln!(
        s,
        "    \"total_ram_mb\": {},",
        json_opt_u64(device.total_ram_mb)
    );
    let _ = writeln!(
        s,
        "    \"available_ram_mb\": {},",
        json_opt_u64(device.available_ram_mb)
    );
    let _ = writeln!(
        s,
        "    \"swap_total_mb\": {},",
        json_opt_u64(device.swap_total_mb)
    );
    let _ = writeln!(s, "    \"page_size_bytes\": {},", device.page_size_bytes);
    let _ = writeln!(s, "    \"adpf_hint_api\": {},", device.adpf_hint_api);
    let _ = writeln!(s, "    \"thermal_api\": {},", device.thermal_api);
    let _ = writeln!(
        s,
        "    \"audio_output_sample_rate_hz\": {},",
        json_opt_u64(device.audio_output_sample_rate_hz.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"audio_output_frames_per_buffer\": {}",
        json_opt_u64(device.audio_output_frames_per_buffer.map(u64::from))
    );
    s.push_str("  },\n");

    s.push_str("  \"soc\": {\n");
    let _ = writeln!(
        s,
        "    \"ro_soc_manufacturer\": {},",
        json_opt_str(&soc.ro_soc_manufacturer)
    );
    let _ = writeln!(
        s,
        "    \"ro_soc_model\": {},",
        json_opt_str(&soc.ro_soc_model)
    );
    let _ = writeln!(
        s,
        "    \"ro_hardware\": {},",
        json_opt_str(&soc.ro_hardware)
    );
    let _ = writeln!(
        s,
        "    \"ro_hardware_chipname\": {},",
        json_opt_str(&soc.ro_hardware_chipname)
    );
    let _ = writeln!(
        s,
        "    \"ro_board_platform\": {},",
        json_opt_str(&soc.ro_board_platform)
    );
    let _ = writeln!(
        s,
        "    \"ro_mediatek_platform\": {},",
        json_opt_str(&soc.ro_mediatek_platform)
    );
    let _ = writeln!(
        s,
        "    \"ro_product_board\": {},",
        json_opt_str(&soc.ro_product_board)
    );
    let _ = writeln!(
        s,
        "    \"soc0_machine\": {},",
        json_opt_str(&soc.soc0_machine)
    );
    let _ = writeln!(s, "    \"soc0_id\": {},", json_opt_str(&soc.soc0_id));
    let _ = writeln!(
        s,
        "    \"soc0_family\": {},",
        json_opt_str(&soc.soc0_family)
    );
    s.push_str("    \"registry_match\": {\n");
    let _ = writeln!(s, "      \"matched_id\": {},", json_opt_str(&soc.matched_id));
    let _ = writeln!(
        s,
        "      \"marketing_name\": {},",
        json_opt_str(&soc.marketing_name)
    );
    let _ = writeln!(s, "      \"vendor\": {},", json_opt_str(&soc.vendor));
    let _ = writeln!(s, "      \"backend\": {},", json_opt_str(&soc.backend));
    let _ = writeln!(
        s,
        "      \"target_tag\": {},",
        json_opt_str(&soc.target_tag)
    );
    let _ = writeln!(s, "      \"status\": {},", json_str(&soc.status));
    let _ = writeln!(s, "      \"conflict\": {},", soc.conflict);
    let _ = writeln!(s, "      \"auth_policy\": {},", json_str(&soc.auth_policy));
    let _ = writeln!(s, "      \"auth_reason\": {}", json_opt_str(&soc.auth_reason));
    s.push_str("    }\n");
    s.push_str("  },\n");

    s.push_str("  \"cpu\": {\n");
    let _ = writeln!(s, "    \"arch\": {},", json_str(&cpu.arch));
    let _ = writeln!(s, "    \"logical_cores\": {},", cpu.logical_cores);
    let _ = writeln!(s, "    \"isa_tier\": {},", json_str(&cpu.isa_tier));
    let _ = writeln!(s, "    \"hwcap\": {},", json_str(&cpu.hwcap_hex));
    let _ = writeln!(s, "    \"hwcap2\": {},", json_str(&cpu.hwcap2_hex));
    s.push_str("    \"features\": {\n");
    let _ = writeln!(s, "      \"arm_fp16\": {},", cpu.arm_fp16);
    let _ = writeln!(s, "      \"arm_dotprod\": {},", cpu.arm_dotprod);
    let _ = writeln!(s, "      \"arm_i8mm\": {},", cpu.arm_i8mm);
    let _ = writeln!(s, "      \"arm_bf16\": {},", cpu.arm_bf16);
    let _ = writeln!(s, "      \"arm_sve2\": {},", cpu.arm_sve2);
    let _ = writeln!(s, "      \"arm_sme\": {},", cpu.arm_sme);
    let _ = writeln!(s, "      \"arm_sme2\": {},", cpu.arm_sme2);
    let _ = writeln!(s, "      \"x86_avx2\": {},", cpu.x86_avx2);
    let _ = writeln!(s, "      \"x86_avx512f\": {}", cpu.x86_avx512f);
    s.push_str("    },\n");
    let _ = writeln!(
        s,
        "    \"live_allowed_cpus\": {},",
        json_usize_array(&cpu.live_allowed_cpus)
    );
    s.push_str("    \"clusters\": [");
    for (i, c) in cpu.clusters.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let _ = write!(
            s,
            "      {{\"kind\": {}, \"core_ids\": {}, \"max_freq_khz\": {}, \"l2_cache_kb\": {}}}",
            json_str(c.kind),
            json_usize_array(&c.core_ids),
            c.max_freq_khz,
            c.l2_cache_kb
        );
    }
    if !cpu.clusters.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("],\n");
    s.push_str("    \"cores\": [");
    for (i, c) in cpu.cores.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let midr_hex = c.midr_el1.map(|m| format!("0x{m:016x}"));
        let _ = write!(
            s,
            "      {{\"cpu_id\": {}, \"max_freq_khz\": {}, \"cpu_capacity\": {}, \"midr_el1\": {}, \"l2_cache_kb\": {}}}",
            c.cpu_id,
            json_opt_u64(c.max_freq_khz),
            json_opt_u64(c.cpu_capacity.map(u64::from)),
            json_opt_str(&midr_hex),
            json_opt_u64(c.l2_cache_kb)
        );
    }
    if !cpu.cores.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("],\n");
    let _ = writeln!(s, "    \"kleidiai_bench\": {bench_json}");
    s.push_str("  },\n");
    let _ = writeln!(s, "  \"qualcomm_fastrpc\": {fastrpc_json},");
    let _ = writeln!(s, "  \"nnapi\": {nnapi_json},");
    let _ = writeln!(s, "  \"vulkan_compute\": {vulkan_json}");
    s.push_str("}\n");
    s
}

/// Assemble a GitHub Issue / PR friendly sanitized Markdown report from staged values.
#[allow(clippy::too_many_arguments)]
pub fn assemble_staged_report_markdown(
    collector: &ProbeCollectorInfo,
    device: &DeviceOsInfo,
    soc: &SocProbeInfo,
    cpu: &CpuProbeInfo,
    readiness: &str,
    bench_row: &str,
    fastrpc_row: &str,
    libs_row: &str,
    nnapi_row: &str,
    vulkan_row: &str,
) -> String {
    let mut md = String::with_capacity(2048);
    let brand = device.brand.as_deref().unwrap_or("Unknown");
    let model = device.model.as_deref().unwrap_or("Unknown");
    let _ = writeln!(
        md,
        "### Bellbird Device Hardware Report — {} {}",
        md_escape(brand),
        md_escape(model)
    );
    md.push('\n');
    let _ = writeln!(
        md,
        "> Collector: `{}` v{} (`{}`) · Schema v{} · Sanitized (zero PII / zero network)",
        md_code_span(&collector.source),
        md_escape(&collector.app_version),
        md_code_span(&collector.sandbox_context),
        PROBE_REPORT_SCHEMA_VERSION
    );
    md.push('\n');

    md.push_str("| Field | Value |\n| :--- | :--- |\n");
    let _ = writeln!(md, "| Readiness | {} |", md_escape(readiness));
    let avail_ram = device
        .available_ram_mb
        .map(|v| format!("{v} MB avail"))
        .unwrap_or_else(|| "avail N/A".to_string());
    let swap_ram = device
        .swap_total_mb
        .map(|v| format!("{v} MB swap"))
        .unwrap_or_else(|| "swap N/A".to_string());
    let _ = writeln!(
        md,
        "| Device / OS | {} {} (`{}`) · Android {} (SDK {}) · {} · {} MB RAM ({}, {}) · Page {} B |",
        md_escape(brand),
        md_escape(model),
        md_code_span(device.device.as_deref().unwrap_or("N/A")),
        md_escape(device.android_release.as_deref().unwrap_or("N/A")),
        device
            .sdk_int
            .map(|v| v.to_string())
            .unwrap_or_else(|| "N/A".to_string()),
        md_escape(&device.abi),
        device
            .total_ram_mb
            .map(|v| v.to_string())
            .unwrap_or_else(|| "N/A".to_string()),
        avail_ram,
        swap_ram,
        device.page_size_bytes
    );
    let audio_str = match (
        device.audio_output_sample_rate_hz,
        device.audio_output_frames_per_buffer,
    ) {
        (Some(sr), Some(fb)) => format!("{sr} Hz / {fb} frames"),
        (Some(sr), None) => format!("{sr} Hz"),
        _ => "N/A".to_string(),
    };
    let _ = writeln!(
        md,
        "| Runtime / Audio | `adpf={}` · `thermal={}` · native_audio={} |",
        device.adpf_hint_api, device.thermal_api, audio_str
    );
    let mut extra_soc = String::new();
    if let Some(p) = soc.ro_board_platform.as_deref() {
        let _ = write!(extra_soc, " · `platform={}`", md_code_span(p));
    }
    if let Some(c) = soc.ro_hardware_chipname.as_deref() {
        let _ = write!(extra_soc, " · `chipname={}`", md_code_span(c));
    }
    if let Some(m) = soc.ro_mediatek_platform.as_deref() {
        let _ = write!(extra_soc, " · `mtk={}`", md_code_span(m));
    }
    let _ = writeln!(
        md,
        "| SoC Identity | `ro.soc.model={}` · `soc0/machine={}` · `soc0/soc_id={}` · `ro.soc.manufacturer={}`{} |",
        md_code_span(soc.ro_soc_model.as_deref().unwrap_or("N/A")),
        md_code_span(soc.soc0_machine.as_deref().unwrap_or("N/A")),
        md_code_span(soc.soc0_id.as_deref().unwrap_or("N/A")),
        md_code_span(soc.ro_soc_manufacturer.as_deref().unwrap_or("N/A")),
        extra_soc,
    );
    let _ = writeln!(
        md,
        "| Registry Match | `matched_id={}` · `target_tag={}` · `status={}` · `auth={}` |",
        md_code_span(soc.matched_id.as_deref().unwrap_or("none")),
        md_code_span(soc.target_tag.as_deref().unwrap_or("none")),
        md_code_span(&soc.status),
        md_code_span(&soc.auth_policy),
    );
    let _ = writeln!(
        md,
        "| CPU / ISA | {} cores · `{}` (`fp16={} dotprod={} i8mm={} bf16={} sme2={}`) · `HWCAP={}` / `HWCAP2={}` |",
        cpu.logical_cores,
        md_code_span(&cpu.isa_tier),
        cpu.arm_fp16,
        cpu.arm_dotprod,
        cpu.arm_i8mm,
        cpu.arm_bf16,
        cpu.arm_sme2,
        md_code_span(&cpu.hwcap_hex),
        md_code_span(&cpu.hwcap2_hex),
    );
    let _ = writeln!(md, "| KleidiAI 2s Bench | {} |", md_escape(bench_row));
    let _ = writeln!(md, "| FastRPC / Accel Libs | {} |", md_escape(fastrpc_row));
    let _ = writeln!(md, "| Vendor Public Libs | `{}` |", md_code_span(libs_row));
    let _ = writeln!(md, "| ANeuralNetworks | {} |", md_escape(nnapi_row));
    let _ = writeln!(md, "| Vulkan Compute | {} |", md_escape(vulkan_row));

    if !cpu.clusters.is_empty() {
        md.push_str("\n#### CPU Clusters\n");
        for c in &cpu.clusters {
            let l2_str = if c.l2_cache_kb > 0 {
                format!("`{} KB`", c.l2_cache_kb)
            } else {
                "`N/A`".to_string()
            };
            let first_core = c
                .core_ids
                .first()
                .and_then(|&cid| cpu.cores.iter().find(|x| x.cpu_id == cid));
            let cap_str = first_core
                .and_then(|x| x.cpu_capacity)
                .map(|v| format!(", cap `{v}`"))
                .unwrap_or_default();
            let midr_str = first_core
                .and_then(|x| x.midr_el1)
                .map(|m| format!(", midr `0x{m:08x}`"))
                .unwrap_or_default();
            let _ = writeln!(
                md,
                "- **{}**: cores `{:?}`, max `{} MHz`, L2 {}{}{}",
                c.kind,
                c.core_ids,
                c.max_freq_khz / 1000,
                l2_str,
                cap_str,
                midr_str
            );
        }
    }
    md
}

/// Probe device metadata, SoC signals + registry match, and CPU topology (fast, zero risky drivers).
pub fn probe_base_info() -> (DeviceOsInfo, SocProbeInfo, CpuProbeInfo) {
    let device = probe_device_os_info();
    let soc = probe_soc_info();
    let profile = DeviceProfile::probe();
    let cores = probe_raw_core_signals();
    let clusters = profile
        .clusters
        .iter()
        .map(|c| ClusterReport {
            kind: match c.kind {
                ClusterKind::Prime => "prime",
                ClusterKind::Perf => "perf",
                ClusterKind::Little => "little",
                ClusterKind::Uniform => "uniform",
            },
            core_ids: c.core_ids.clone(),
            max_freq_khz: c.max_freq_khz,
            l2_cache_kb: c.l2_cache_kb,
        })
        .collect();

    let f = profile.isa_features;
    let cpu = CpuProbeInfo {
        arch: profile.arch.to_string(),
        logical_cores: profile.logical_cores,
        isa_tier: profile.isa_tier.cache_tag().to_string(),
        hwcap_hex: format!("0x{:x}", f.raw_hwcap),
        hwcap2_hex: format!("0x{:x}", f.raw_hwcap2),
        arm_fp16: f.arm_fp16,
        arm_dotprod: f.arm_dotprod,
        arm_i8mm: f.arm_i8mm,
        arm_bf16: f.arm_bf16,
        arm_sve2: f.arm_sve2,
        arm_sme: f.arm_sme,
        arm_sme2: f.arm_sme2,
        x86_avx2: f.x86_avx2,
        x86_avx512f: f.x86_avx512f,
        live_allowed_cpus: DeviceProfile::live_allowed_cpus(),
        clusters,
        cores,
        kleidiai_bench: KleidiBenchReport::skipped(),
    };
    (device, soc, cpu)
}

fn probe_device_os_info() -> DeviceOsInfo {
    let page_size_bytes = query_page_size_bytes();
    let (total_ram_mb, available_ram_mb, swap_total_mb) = read_meminfo_mb();
    let (adpf_hint_api, thermal_api) = probe_adpf_and_thermal_apis();
    let abi = read_android_sysprop("ro.product.cpu.abi")
        .and_then(|s| sanitize_strict_ident(&s, 24))
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let sdk_int = read_android_sysprop("ro.build.version.sdk").and_then(|s| s.parse::<u32>().ok());
    DeviceOsInfo {
        brand: read_android_sysprop("ro.product.brand").map(|s| sanitize_display(&s, 48)),
        manufacturer: read_android_sysprop("ro.product.manufacturer")
            .map(|s| sanitize_display(&s, 48)),
        model: read_android_sysprop("ro.product.model").map(|s| sanitize_display(&s, 64)),
        device: read_android_sysprop("ro.product.device").map(|s| sanitize_display(&s, 48)),
        android_release: read_android_sysprop("ro.build.version.release")
            .and_then(|s| sanitize_strict_ident(&s, 16)),
        sdk_int,
        abi,
        total_ram_mb,
        available_ram_mb,
        swap_total_mb,
        page_size_bytes,
        adpf_hint_api,
        thermal_api,
        audio_output_sample_rate_hz: None,
        audio_output_frames_per_buffer: None,
    }
}

fn probe_soc_info() -> SocProbeInfo {
    let owned = OwnedSocSignals::probe();
    let borrowed = owned.as_borrowed();
    let resolution = resolve_soc_identity(&borrowed);
    let auth = authorize_accel(&resolution);

    let (matched_id, marketing_name, vendor, backend, target_tag, status, conflict) = match resolution
    {
        SocIdentityResolution::Matched(e) => (
            Some(e.id.to_string()),
            Some(e.marketing_name.to_string()),
            Some(e.vendor.to_string()),
            Some(e.backend.to_string()),
            Some(e.target_tag.to_string()),
            e.status.as_str().to_string(),
            false,
        ),
        SocIdentityResolution::NumericCandidateOnly(e) => (
            Some(e.id.to_string()),
            Some(e.marketing_name.to_string()),
            Some(e.vendor.to_string()),
            Some(e.backend.to_string()),
            Some(e.target_tag.to_string()),
            "numeric_candidate_only".to_string(),
            false,
        ),
        SocIdentityResolution::Conflict { .. } => {
            (None, None, None, None, None, "conflict".to_string(), true)
        }
        SocIdentityResolution::KnownNonQualcomm { vendor } => (
            None,
            None,
            Some(vendor.to_string()),
            None,
            None,
            "known_non_qualcomm".to_string(),
            false,
        ),
        SocIdentityResolution::Unknown => (None, None, None, None, None, "unknown".to_string(), false),
    };

    let (auth_policy, auth_reason) = match auth {
        AccelAuthPolicy::Authoritative { .. } => ("authoritative".to_string(), None),
        AccelAuthPolicy::AllowSelfProbe { .. } => ("allow_self_probe".to_string(), None),
        AccelAuthPolicy::Denied { reason } => ("denied".to_string(), Some(reason.to_string())),
    };

    SocProbeInfo {
        ro_soc_manufacturer: owned.soc_manufacturer.map(|s| sanitize_display(&s, 48)),
        ro_soc_model: owned.soc_model.map(|s| sanitize_display(&s, 48)),
        ro_hardware: owned.hardware.map(|s| sanitize_display(&s, 48)),
        ro_hardware_chipname: read_android_sysprop("ro.hardware.chipname")
            .map(|s| sanitize_display(&s, 48)),
        ro_board_platform: owned.board_platform.map(|s| sanitize_display(&s, 48)),
        ro_mediatek_platform: read_android_sysprop("ro.mediatek.platform")
            .map(|s| sanitize_display(&s, 48)),
        ro_product_board: read_android_sysprop("ro.product.board")
            .map(|s| sanitize_display(&s, 48)),
        soc0_machine: owned.soc_machine.map(|s| sanitize_display(&s, 48)),
        soc0_id: owned
            .soc_id
            .as_deref()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|n| n.to_string()),
        soc0_family: owned.soc_family.map(|s| sanitize_display(&s, 48)),
        matched_id,
        marketing_name,
        vendor,
        backend,
        target_tag,
        status,
        conflict,
        auth_policy,
        auth_reason,
    }
}

/// Bounded KleidiAI Q4 GEMV (`M=1`) & TinyGEMM (`M=4`) microbenchmark (`N=2048, K=2048`).
///
/// Enforces a single absolute wall-clock deadline (`<= 2000 ms`) across weight prep, warmup,
/// M=1, and M=4 loops; returns `"partial"` or `"timeout"` if the budget expires early.
pub fn probe_kleidiai_microbench(budget_ms: u64) -> KleidiBenchReport {
    let t_start = Instant::now();
    let budget = Duration::from_millis(budget_ms.clamp(200, 2000));
    let deadline = t_start + budget;

    let profile = DeviceProfile::probe();
    let backend = KleidiCpuBackend::new(profile.isa_tier);
    let cores = profile.cooperative_mask(true);
    let threads = cores.len().clamp(1, 6);
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(threads));

    const N: usize = 2048;
    const K: usize = 2048;
    const BL: usize = DEFAULT_GROUP_SIZE;

    // Deterministic synthetic weights (small LCG, no heap bloat)
    let mut fp32_weights = vec![0.0f32; N * K];
    let mut state: u32 = 0x1234_5678;
    for v in &mut fp32_weights {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((state >> 16) as f32) * (1.0 / 32768.0) - 1.0;
        *v = u * 0.25;
    }
    if Instant::now() >= deadline {
        return KleidiBenchReport {
            status: "timeout".to_string(),
            isa_tier: profile.isa_tier.cache_tag().to_string(),
            has_arm_kernels: crate::kleidiai::has_arm_kleidiai_kernels(),
            threads,
            n: N,
            k: K,
            duration_ms: t_start.elapsed().as_millis() as u64,
            ..KleidiBenchReport::skipped()
        };
    }

    let q4 = CanonicalQ4G32::quantize_from_f32(&fp32_weights, N, K, BL);
    drop(fp32_weights);
    if Instant::now() >= deadline {
        return KleidiBenchReport {
            status: "timeout".to_string(),
            isa_tier: profile.isa_tier.cache_tag().to_string(),
            has_arm_kernels: crate::kleidiai::has_arm_kleidiai_kernels(),
            threads,
            n: N,
            k: K,
            duration_ms: t_start.elapsed().as_millis() as u64,
            ..KleidiBenchReport::skipped()
        };
    }

    let Ok(packed) = RepackedQ4Matrix::from_canonical(profile.isa_tier, &q4, None) else {
        return KleidiBenchReport::failed("repack_failed");
    };

    let arena = StaticArena::new(4 * 1024 * 1024);
    let lhs_m1 = vec![0.125f32; K];
    let lhs_m4 = vec![0.125f32; 4 * K];
    let mut dst_m1 = vec![0.0f32; N];
    let mut dst_m4 = vec![0.0f32; 4 * N];

    // Warmup 1 iteration each only while strictly inside absolute deadline.
    if Instant::now() < deadline {
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs_m1, packed.as_view(), &mut dst_m1);
        std::hint::black_box(dst_m1[0]);
    }
    if Instant::now() < deadline {
        backend.matmul_q4_g32(&pool, &arena, 4, &lhs_m4, packed.as_view(), &mut dst_m4);
        std::hint::black_box(dst_m4[0]);
    }

    let now = Instant::now();
    let (m1_ms, m4_ms) = if now >= deadline {
        (None, None)
    } else {
        let rem = deadline.saturating_duration_since(now);
        let m1_deadline = now + rem / 2;
        let m1 = run_timed_until(m1_deadline, 500, || {
            backend.matmul_q4_g32(&pool, &arena, 1, &lhs_m1, packed.as_view(), &mut dst_m1);
            std::hint::black_box(dst_m1[0]);
        });
        let m4 = run_timed_until(deadline, 500, || {
            backend.matmul_q4_g32(&pool, &arena, 4, &lhs_m4, packed.as_view(), &mut dst_m4);
            std::hint::black_box(dst_m4[0]);
        });
        (m1, m4)
    };

    let elapsed_ms = t_start.elapsed().as_millis() as u64;
    let within_budget = Instant::now() <= deadline;
    let flops_m1 = 2.0 * (N as f64) * (K as f64);
    let flops_m4 = 2.0 * 4.0 * (N as f64) * (K as f64);
    let m1_gflops = m1_ms.filter(|&ms| ms > 0.0).map(|ms| flops_m1 / (ms * 1e6));
    let m4_gflops = m4_ms.filter(|&ms| ms > 0.0).map(|ms| flops_m4 / (ms * 1e6));
    let status = match (m1_ms.is_some(), m4_ms.is_some(), within_budget) {
        (true, true, true) => "ok",
        (true, _, _) | (_, true, _) => "partial",
        (false, false, _) => "timeout",
    }
    .to_string();

    KleidiBenchReport {
        status,
        isa_tier: profile.isa_tier.cache_tag().to_string(),
        has_arm_kernels: crate::kleidiai::has_arm_kleidiai_kernels(),
        threads,
        n: N,
        k: K,
        duration_ms: elapsed_ms,
        m1_ms,
        m4_ms,
        m1_gflops,
        m4_gflops,
    }
}

fn run_timed_until<F: FnMut()>(deadline: Instant, max_iters: usize, mut f: F) -> Option<f64> {
    let t0 = Instant::now();
    if t0 >= deadline {
        return None;
    }
    let mut completed_iters = 0usize;
    let mut completed_elapsed = Duration::ZERO;
    for _ in 0..max_iters {
        f();
        let now = Instant::now();
        if now > deadline {
            // Do not accept a sample whose iteration overran the deadline.
            break;
        }
        completed_iters += 1;
        completed_elapsed = now.saturating_duration_since(t0);
        if now == deadline {
            break;
        }
    }
    if completed_iters == 0 {
        return None;
    }
    let avg_ms = completed_elapsed.as_secs_f64() * 1000.0 / (completed_iters as f64);
    avg_ms.is_finite().then_some(avg_ms)
}

/// Safe read-only FastRPC layers (nodes, `/vendor/lib64/libcdsprpc.so` stat, `/vendor/dsp/cdsp`, and public libs).
/// Never invokes `dlopen`, so these results survive even if `dlopen("libcdsprpc.so")` crashes.
pub fn probe_qualcomm_fastrpc_safe() -> FastRpcProbeInfo {
    let node_paths = [
        "/dev/adsprpc-smd",
        "/dev/fastrpc-cdsp",
        "/dev/fastrpc-cdsp-secure",
        "/dev/adsprpc-smd-secure",
    ];
    let nodes: Vec<(String, PathAccessStatus)> = node_paths
        .iter()
        .map(|&p| (p.to_string(), check_path_access(p)))
        .collect();
    let vendor_libcdsprpc_stat = check_path_access("/vendor/lib64/libcdsprpc.so");
    let vendor_dsp_cdsp_stat = check_path_access("/vendor/dsp/cdsp");
    let (public_libs_status, vendor_public_libs) = scan_vendor_public_libraries();

    FastRpcProbeInfo {
        status: "ok".to_string(),
        nodes,
        vendor_libcdsprpc_stat,
        vendor_dsp_cdsp_stat,
        dlopen_libcdsprpc_status: "pending".to_string(),
        dlopen_error_code: None,
        cdsp_hexagon_arch: None,
        cdsp_arch_ver_hex: None,
        cdsp_vtcm_mb: None,
        cdsp_hvx_128b_units: None,
        cdsp_unsigned_pd: None,
        opencl_dlopen_status: "pending".to_string(),
        mtk_neuron_dlopen_status: "pending".to_string(),
        public_libs_status,
        vendor_public_libs,
    }
}

/// Decode Qualcomm FastRPC `ARCH_VER` capability register low byte (BCD-encoded Hexagon ISA version).
/// E.g., `0x1008c69` (SM8475) -> `Some(69)`, `0x8c79` (SM8750) -> `Some(79)`.
pub fn decode_hexagon_arch_ver(raw: u32) -> Option<u16> {
    if raw == 0 {
        return None;
    }
    let low = (raw & 0xff) as u8;
    let hi = low >> 4;
    let lo = low & 0x0f;
    if hi > 9 || lo > 9 {
        return None;
    }
    let arch = u16::from(hi) * 10 + u16::from(lo);
    (60..=99).contains(&arch).then_some(arch)
}

/// Separate risky `dlopen("libcdsprpc.so")` sandbox check (run inside `:probe` in APK).
pub fn probe_qualcomm_fastrpc_dlopen() -> (String, Option<String>) {
    probe_dlopen_sanitized("libcdsprpc.so")
}

/// Full isolated runtime library & Qualcomm CDSP silicon capability probe (run inside `:probe`).
///
/// Queries `libcdsprpc.so` via `dlopen` + `dlsym("remote_handle_control")` (`DSPRPC_GET_DSP_INFO = 2`,
/// `CDSP_DOMAIN_ID = 3`) to read real Hexagon `ARCH_VER`, `VTCM`, `HVX_128B`, and `UNSIGNED_PD` directly
/// from silicon with zero vendor SDK static linking, plus checks `libOpenCL.so` & MediaTek Neuron `dlopen`.
pub fn probe_qualcomm_fastrpc_runtime() -> FastRpcRuntimeProbe {
    let mut cdsp_hexagon_arch = None;
    let mut cdsp_arch_ver_hex = None;
    let mut cdsp_vtcm_mb = None;
    let mut cdsp_hvx_128b_units = None;
    let mut cdsp_unsigned_pd = None;

    let (dlopen_status, dlopen_error_code) = {
        #[cfg(unix)]
        {
            let Ok(c_name) = CString::new("libcdsprpc.so") else {
                return FastRpcRuntimeProbe::failed("invalid_soname");
            };
            let raw = unsafe { libc::dlopen(c_name.as_ptr(), probe_dlopen_flags()) };
            if !raw.is_null() {
                let guard = ProbeDlHandle(raw);
                #[repr(C)]
                struct RemoteDspCapability {
                    domain: u32,
                    attribute_id: u32,
                    capability: u32,
                }
                type FnRemoteHandleControl =
                    unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
                const DSPRPC_GET_DSP_INFO: u32 = 2;
                const CDSP_DOMAIN_ID: u32 = 3;
                const ATTR_UNSIGNED_PD_SUPPORT: u32 = 1;
                const ATTR_HVX_SUPPORT_128B: u32 = 3;
                const ATTR_VTCM_PAGE: u32 = 4;
                const ATTR_VTCM_COUNT: u32 = 5;
                const ATTR_ARCH_VER: u32 = 6;

                if let Some(ctrl) =
                    unsafe { dlsym_opt::<FnRemoteHandleControl>(guard.0, "remote_handle_control") }
                {
                    let query = |attr: u32| -> Option<u32> {
                        let mut cap = RemoteDspCapability {
                            domain: CDSP_DOMAIN_ID,
                            attribute_id: attr,
                            capability: 0,
                        };
                        let rc = unsafe {
                            ctrl(
                                DSPRPC_GET_DSP_INFO,
                                (&mut cap as *mut RemoteDspCapability).cast(),
                                std::mem::size_of::<RemoteDspCapability>() as u32,
                            )
                        };
                        (rc == 0).then_some(cap.capability)
                    };
                    if let Some(v) = query(ATTR_UNSIGNED_PD_SUPPORT) {
                        cdsp_unsigned_pd = Some(v != 0);
                    }
                    if let Some(v) = query(ATTR_HVX_SUPPORT_128B) {
                        if v > 0 {
                            cdsp_hvx_128b_units = Some(v);
                        }
                    }
                    if let (Some(page), Some(count)) =
                        (query(ATTR_VTCM_PAGE), query(ATTR_VTCM_COUNT))
                    {
                        let total_bytes = u64::from(page).saturating_mul(u64::from(count));
                        if total_bytes >= 1024 * 1024 {
                            cdsp_vtcm_mb = Some((total_bytes / (1024 * 1024)) as u32);
                        }
                    }
                    if let Some(raw_arch) = query(ATTR_ARCH_VER) {
                        if raw_arch != 0 {
                            cdsp_arch_ver_hex = Some(format!("0x{raw_arch:x}"));
                            cdsp_hexagon_arch = decode_hexagon_arch_ver(raw_arch);
                        }
                    }
                }
                ("ok".to_string(), None)
            } else {
                classify_dlerror()
            }
        }
        #[cfg(not(unix))]
        {
            ("unsupported".to_string(), Some("non_unix".to_string()))
        }
    };

    let (opencl_dlopen_status, _) = probe_dlopen_sanitized("libOpenCL.so");
    let mtk_neuron_dlopen_status = {
        let (s1, _) = probe_dlopen_sanitized("libneuronusdk_adapter.mtk.so");
        if s1 == "ok" {
            s1
        } else {
            let (s2, _) = probe_dlopen_sanitized("libneuron_adapter.so");
            if s2 == "ok" {
                s2
            } else if s1 != "not_found" {
                s1
            } else {
                s2
            }
        }
    };

    FastRpcRuntimeProbe {
        dlopen_status,
        dlopen_error_code,
        cdsp_hexagon_arch,
        cdsp_arch_ver_hex,
        cdsp_vtcm_mb,
        cdsp_hvx_128b_units,
        cdsp_unsigned_pd,
        opencl_dlopen_status,
        mtk_neuron_dlopen_status,
    }
}

/// Full Qualcomm FastRPC + CDSP silicon + cross-vendor runtime probe.
pub fn probe_qualcomm_fastrpc() -> FastRpcProbeInfo {
    let safe = probe_qualcomm_fastrpc_safe();
    let rt = probe_qualcomm_fastrpc_runtime();
    safe.with_runtime_probe(rt)
}

fn check_path_access(path: &str) -> PathAccessStatus {
    #[cfg(unix)]
    {
        let Ok(cstr) = CString::new(path) else {
            return PathAccessStatus::Other;
        };
        let rc = unsafe { libc::access(cstr.as_ptr(), libc::R_OK) };
        if rc == 0 {
            return PathAccessStatus::Ok;
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::EACCES) | Some(libc::EPERM) => PathAccessStatus::Denied,
            Some(libc::ENOENT) => PathAccessStatus::NotFound,
            _ => PathAccessStatus::Other,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        PathAccessStatus::Other
    }
}

#[cfg(unix)]
fn probe_dlopen_flags() -> c_int {
    // Pin OEM vendor/driver DSOs (FastRPC, NNAPI, Vulkan/Adreno ICD) in memory until
    // process teardown (`RTLD_NODELETE`) so `pthread_key_create` TLS destructors registered
    // by vendor libraries never jump into unmapped `.text` (`SEGV_ACCERR`) when a worker
    // thread exits after `dlclose()`.
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        libc::RTLD_NOW | libc::RTLD_LOCAL
    }
}

#[cfg(unix)]
struct ProbeDlHandle(*mut c_void);

#[cfg(unix)]
impl Drop for ProbeDlHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                libc::dlclose(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
fn classify_dlerror() -> (String, Option<String>) {
    let err_ptr = unsafe { libc::dlerror() };
    let err_msg = if err_ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(err_ptr) }
            .to_string_lossy()
            .to_ascii_lowercase()
    };
    if err_msg.contains("not accessible for the namespace") {
        ("denied".to_string(), Some("linker_namespace_denied".to_string()))
    } else if err_msg.contains("permission denied") || err_msg.contains("eacces") {
        ("denied".to_string(), Some("permission_denied".to_string()))
    } else if err_msg.contains("not found") || err_msg.contains("no such file") {
        ("not_found".to_string(), Some("library_not_found".to_string()))
    } else if err_msg.contains("cannot locate symbol") || err_msg.contains("undefined symbol") {
        ("symbol_error".to_string(), Some("unresolved_symbol".to_string()))
    } else {
        ("other".to_string(), Some("dlopen_failed".to_string()))
    }
}

fn probe_dlopen_sanitized(soname: &str) -> (String, Option<String>) {
    #[cfg(unix)]
    {
        let Ok(c_name) = CString::new(soname) else {
            return ("other".to_string(), Some("invalid_soname".to_string()));
        };
        let raw = unsafe { libc::dlopen(c_name.as_ptr(), probe_dlopen_flags()) };
        if !raw.is_null() {
            let _guard = ProbeDlHandle(raw);
            return ("ok".to_string(), None);
        }
        classify_dlerror()
    }
    #[cfg(not(unix))]
    {
        let _ = soname;
        ("unsupported".to_string(), Some("non_unix".to_string()))
    }
}

/// Allowlist filter for `/vendor/etc/public.libraries*.txt` (NPU / DSP / GPU libs only).
pub fn filter_vendor_public_lib_lines(content: &str) -> Vec<String> {
    const ALLOW_PREFIXES: &[&str] = &[
        "libcdsprpc",
        "libadsprpc",
        "libsdsprpc",
        "libqnn",
        "libsnpe",
        "libneuron",
        "libapu",
        "libmtk",
        "libhiai",
        "libenn",
        "libedgetpu",
        "liblitert",
        "libopencl",
        "libvulkan",
        "libhexagon",
        "libfastcv",
    ];
    let mut out = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let token = line.split_whitespace().next().unwrap_or("");
        if token.is_empty() || token.contains('/') || token.contains('\\') || token.contains("..") {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if ALLOW_PREFIXES.iter().any(|p| lower.starts_with(p)) {
            let clean = sanitize_token(token, 48);
            if !clean.is_empty() && !out.contains(&clean) {
                out.push(clean);
            }
        }
    }
    out.sort();
    out
}

fn scan_vendor_public_libraries() -> (String, Vec<String>) {
    let mut combined = String::new();
    let mut read_ok = 0usize;
    let mut read_err = 0usize;
    let mut dir_denied = false;

    match std::fs::read_dir("/vendor/etc") {
        Ok(entries) => {
            let mut paths = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s == "public.libraries.txt"
                    || (s.starts_with("public.libraries-") && s.ends_with(".txt"))
                {
                    paths.push(entry.path());
                }
            }
            paths.sort();
            for p in paths {
                match std::fs::read_to_string(&p) {
                    Ok(text) => {
                        combined.push_str(&text);
                        combined.push('\n');
                        read_ok += 1;
                    }
                    Err(_) => read_err += 1,
                }
            }
        }
        Err(e) => {
            if e.kind() == std::io::ErrorKind::PermissionDenied {
                dir_denied = true;
            }
            // Even if `/vendor/etc` directory listing is denied by SELinux, directly reading
            // `/vendor/etc/public.libraries.txt` often succeeds in `untrusted_app`.
            match std::fs::read_to_string("/vendor/etc/public.libraries.txt") {
                Ok(text) => {
                    combined.push_str(&text);
                    combined.push('\n');
                    read_ok += 1;
                }
                Err(fe) if fe.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => read_err += 1,
            }
        }
    }

    let status = if read_ok > 0 && read_err == 0 && !dir_denied {
        "ok"
    } else if read_ok > 0 {
        "partial"
    } else if dir_denied {
        "dir_denied"
    } else if read_err > 0 {
        "read_error"
    } else {
        "not_found"
    };
    (status.to_string(), filter_vendor_public_lib_lines(&combined))
}

#[cfg(unix)]
unsafe fn read_bounded_cstr(ptr: *const c_char, max_bytes: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let len = libc::strnlen(ptr, max_bytes);
    if len == max_bytes {
        return Some("unterminated".to_string());
    }
    let bytes = std::slice::from_raw_parts(ptr as *const u8, len);
    Some(String::from_utf8_lossy(bytes).into_owned())
}

/// Dynamic Android `ANeuralNetworks` device enumeration via `dlopen("libneuralnetworks.so")`.
pub fn probe_nnapi(sdk_int: Option<u32>) -> NnapiProbeInfo {
    let deprecated_on_android_15 = sdk_int.is_some_and(|v| v >= 35);
    #[cfg(not(unix))]
    {
        return NnapiProbeInfo {
            status: "unsupported".to_string(),
            deprecated_on_android_15,
            devices: Vec::new(),
        };
    }
    #[cfg(unix)]
    {
        let Ok(c_lib) = CString::new("libneuralnetworks.so") else {
            return NnapiProbeInfo::failed("other");
        };
        let raw = unsafe { libc::dlopen(c_lib.as_ptr(), probe_dlopen_flags()) };
        if raw.is_null() {
            return NnapiProbeInfo {
                status: "unavailable".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        }
        let guard = ProbeDlHandle(raw);

        type FnGetDeviceCount = unsafe extern "C" fn(*mut u32) -> c_int;
        type FnGetDevice = unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int;
        type FnGetName = unsafe extern "C" fn(*const c_void, *mut *const c_char) -> c_int;
        type FnGetVersion = unsafe extern "C" fn(*const c_void, *mut *const c_char) -> c_int;
        type FnGetType = unsafe extern "C" fn(*const c_void, *mut i32) -> c_int;
        type FnGetFeatureLevel = unsafe extern "C" fn(*const c_void, *mut i64) -> c_int;

        let Some(get_count) = (unsafe { dlsym_opt::<FnGetDeviceCount>(guard.0, "ANeuralNetworks_getDeviceCount") }) else {
            return NnapiProbeInfo {
                status: "symbols_missing".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        };
        let Some(get_device) = (unsafe { dlsym_opt::<FnGetDevice>(guard.0, "ANeuralNetworks_getDevice") }) else {
            return NnapiProbeInfo {
                status: "symbols_missing".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        };
        let get_name = unsafe { dlsym_opt::<FnGetName>(guard.0, "ANeuralNetworksDevice_getName") };
        let get_ver =
            unsafe { dlsym_opt::<FnGetVersion>(guard.0, "ANeuralNetworksDevice_getVersion") };
        let get_type = unsafe { dlsym_opt::<FnGetType>(guard.0, "ANeuralNetworksDevice_getType") };
        let get_fl = unsafe {
            dlsym_opt::<FnGetFeatureLevel>(guard.0, "ANeuralNetworksDevice_getFeatureLevel")
        };

        let mut count: u32 = 0;
        if unsafe { get_count(&mut count) } != 0 {
            return NnapiProbeInfo {
                status: "query_failed".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        }
        let capped = count.min(32);
        let mut devices = Vec::with_capacity(capped as usize);
        for idx in 0..capped {
            let mut dev: *mut c_void = std::ptr::null_mut();
            if unsafe { get_device(idx, &mut dev) } != 0 || dev.is_null() {
                continue;
            }
            let name = get_name
                .and_then(|f| {
                    let mut p: *const c_char = std::ptr::null();
                    if unsafe { f(dev, &mut p) } == 0 && !p.is_null() {
                        let raw = unsafe { read_bounded_cstr(p, 256) }?;
                        Some(sanitize_display(&raw, 64))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "unknown".to_string());
            let version = get_ver
                .and_then(|f| {
                    let mut p: *const c_char = std::ptr::null();
                    if unsafe { f(dev, &mut p) } == 0 && !p.is_null() {
                        let raw = unsafe { read_bounded_cstr(p, 256) }?;
                        Some(sanitize_display(&raw, 48))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "unknown".to_string());
            let device_type = get_type
                .and_then(|f| {
                    let mut ty: i32 = 0;
                    if unsafe { f(dev, &mut ty) } == 0 {
                        Some(match ty {
                            1 => "OTHER".to_string(),
                            2 => "CPU".to_string(),
                            3 => "GPU".to_string(),
                            4 => "ACCELERATOR".to_string(),
                            other => format!("UNKNOWN({other})"),
                        })
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "UNKNOWN".to_string());
            let feature_level = get_fl.and_then(|f| {
                let mut fl: i64 = 0;
                if unsafe { f(dev, &mut fl) } == 0 {
                    Some(fl)
                } else {
                    None
                }
            });
            devices.push(NnapiDeviceInfo {
                name,
                version,
                device_type,
                feature_level,
            });
        }

        NnapiProbeInfo {
            status: "ok".to_string(),
            deprecated_on_android_15,
            devices,
        }
    }
}

/// Dynamic Vulkan Compute capability probe via `dlopen("libvulkan.so")`.
///
/// Creates a minimal headless `VkInstance` (no surface extensions), enumerates physical devices,
/// queries compute queue count, subgroup size, FP16/INT8/16-bit storage features (respecting
/// Vulkan 1.1+ / 1.2+ `apiVersion`), and inferred UMA heap ratio. Destroys `VkInstance` BEFORE
/// `dlclose` on every exit path via RAII drop ordering.
pub fn probe_vulkan_compute() -> VulkanProbeInfo {
    #[cfg(not(unix))]
    {
        return VulkanProbeInfo::failed("unsupported");
    }
    #[cfg(unix)]
    {
        probe_vulkan_compute_unix()
    }
}

#[cfg(unix)]
fn probe_vulkan_compute_unix() -> VulkanProbeInfo {
    // Standard Vulkan 1.0/1.1/1.2 C-ABI structures (verified against Khronos vulkan_core.h).
    const VK_SUCCESS: i32 = 0;
    const VK_INCOMPLETE: i32 = 5;
    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1_000_083_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: u32 = 1_000_177_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1_000_082_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 =
        1_000_280_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1_000_506_000;
    const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: u32 = 0x0000_0004;
    const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: u32 = 0x0000_0010;
    const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
    const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
    const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C, align(8))]
    struct VkPhysicalDeviceLimitsPrefix {
        // Complete VkPhysicalDeviceLimits is 504 bytes (align 8) on 64-bit;
        // maxComputeWorkGroupInvocations sits at exact byte offset 232.
        raw: [u8; 504],
    }

    #[repr(C)]
    struct VkPhysicalDeviceSparseProperties {
        residency_standard_2d_block_shape: u32,
        residency_standard_2d_multisample_block_shape: u32,
        residency_standard_3d_block_shape: u32,
        residency_aligned_mip_size: u32,
        residency_non_resident_strict: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [c_char; 256],
        pipeline_cache_uuid: [u8; 16],
        limits: VkPhysicalDeviceLimitsPrefix,
        sparse_properties: VkPhysicalDeviceSparseProperties,
    }

    #[repr(C)]
    struct VkExtent3D {
        width: u32,
        height: u32,
        depth: u32,
    }

    #[repr(C)]
    struct VkQueueFamilyProperties {
        queue_flags: u32,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: VkExtent3D,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryType {
        property_flags: u32,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryHeap {
        size: u64,
        flags: u32,
        _pad: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkPhysicalDeviceSubgroupProperties {
        s_type: u32,
        p_next: *mut c_void,
        subgroup_size: u32,
        supported_stages: u32,
        supported_operations: u32,
        quad_operations_in_all_stages: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceProperties2 {
        s_type: u32,
        p_next: *mut c_void,
        properties: VkPhysicalDeviceProperties,
    }

    #[repr(C)]
    struct VkPhysicalDevice16BitStorageFeatures {
        s_type: u32,
        p_next: *mut c_void,
        storage_buffer_16bit_access: u32,
        uniform_and_storage_buffer_16bit_access: u32,
        storage_push_constant_16: u32,
        storage_input_output_16: u32,
    }

    #[repr(C)]
    struct VkPhysicalDevice8BitStorageFeatures {
        s_type: u32,
        p_next: *mut c_void,
        storage_buffer_8bit_access: u32,
        uniform_and_storage_buffer_8bit_access: u32,
        storage_push_constant_8: u32,
    }

    #[repr(C)]
    struct VkExtensionProperties {
        extension_name: [c_char; 256],
        spec_version: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceShaderFloat16Int8Features {
        s_type: u32,
        p_next: *mut c_void,
        shader_float16: u32,
        shader_int8: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceVulkan12Features {
        s_type: u32,
        p_next: *mut c_void,
        // 47 VkBool32 fields in VkPhysicalDeviceVulkan12Features (verified against NDK vulkan_core.h):
        // index 2 = storageBuffer8BitAccess, index 7 = shaderFloat16, index 8 = shaderInt8.
        bools: [u32; 47],
    }

    #[repr(C)]
    struct VkPhysicalDeviceVulkan13Features {
        s_type: u32,
        p_next: *mut c_void,
        // 15 VkBool32 fields in VkPhysicalDeviceVulkan13Features (NDK r29 size=80):
        // index 13 (offset 68) = shaderIntegerDotProduct.
        bools: [u32; 15],
    }

    #[repr(C)]
    struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
        s_type: u32,
        p_next: *mut c_void,
        shader_integer_dot_product: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
        s_type: u32,
        p_next: *mut c_void,
        cooperative_matrix: u32,
        cooperative_matrix_robust_buffer_access: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceFeatures2 {
        s_type: u32,
        p_next: *mut c_void,
        features: [u32; 55],
    }

    // Compile-time layout assertions verified against NDK r29 `<vulkan/vulkan_core.h>` on 64-bit.
    #[cfg(target_pointer_width = "64")]
    {
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceProperties>() == 824);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceProperties, limits) == 296);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceMemoryProperties>() == 520);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceMemoryProperties, memory_heaps) == 264);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceVulkan12Features>() == 208);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceVulkan13Features>() == 80);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceShaderIntegerDotProductFeatures>() == 24);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceShaderIntegerDotProductFeatures, shader_integer_dot_product) == 16);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>() == 24);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceCooperativeMatrixFeaturesKHR, cooperative_matrix) == 16);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceProperties2>() == 840);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceFeatures2>() == 240);
        const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceSubgroupProperties>() == 32);
        const _: () = assert!(std::mem::offset_of!(VkPhysicalDeviceSubgroupProperties, supported_operations) == 24);
    }

    type FnGetInstanceProcAddr = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
    type FnCreateInstance =
        unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
    type FnDestroyInstance = unsafe extern "C" fn(*mut c_void, *const c_void);
    type FnEnumPhysDevs = unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type FnGetPhysProps = unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceProperties);
    type FnGetPhysMemProps =
        unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties);
    type FnGetQueueProps =
        unsafe extern "C" fn(*mut c_void, *mut u32, *mut VkQueueFamilyProperties);
    type FnEnumDevExts = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *mut u32,
        *mut VkExtensionProperties,
    ) -> i32;
    type FnGetPhysProps2 = unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceProperties2);
    type FnGetPhysFeats2 = unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceFeatures2);

    struct VkInstanceGuard {
        instance: *mut c_void,
        destroy: FnDestroyInstance,
    }
    impl Drop for VkInstanceGuard {
        fn drop(&mut self) {
            if !self.instance.is_null() {
                unsafe {
                    (self.destroy)(self.instance, std::ptr::null());
                }
                self.instance = std::ptr::null_mut();
            }
        }
    }

    let c_lib_candidates = ["libvulkan.so", "libvulkan.so.1"];
    let mut dl_raw: *mut c_void = std::ptr::null_mut();
    for cand in c_lib_candidates {
        if let Ok(c_name) = CString::new(cand) {
            dl_raw = unsafe { libc::dlopen(c_name.as_ptr(), probe_dlopen_flags()) };
            if !dl_raw.is_null() {
                break;
            }
        }
    }
    if dl_raw.is_null() {
        return VulkanProbeInfo::failed("unavailable");
    }
    // Declare `_dl_guard` BEFORE `vk_guard` so `vkDestroyInstance` runs BEFORE `dlclose`!
    let _dl_guard = ProbeDlHandle(dl_raw);

    let Some(get_proc) = (unsafe { dlsym_opt::<FnGetInstanceProcAddr>(_dl_guard.0, "vkGetInstanceProcAddr") }) else {
        return VulkanProbeInfo::failed("symbols_missing");
    };
    // Verify a reliable loader `vkDestroyInstance` BEFORE creating any VkInstance so an
    // allocated instance can never leak across `dlclose`.
    let loader_destroy = unsafe { dlsym_opt::<FnDestroyInstance>(_dl_guard.0, "vkDestroyInstance") };

    let resolve_vk = |inst: *mut c_void, name: &CStr| -> *mut c_void {
        unsafe { get_proc(inst, name.as_ptr()) }
    };

    let create_ptr = resolve_vk(std::ptr::null_mut(), c"vkCreateInstance");
    if create_ptr.is_null() || loader_destroy.is_none() {
        return VulkanProbeInfo::failed("symbols_missing");
    }
    let fn_create: FnCreateInstance = unsafe { std::mem::transmute(create_ptr) };

    // Request Vulkan 1.3 -> 1.2 -> 1.1 -> 1.0 in descending order; record negotiated instance API level.
    let mut instance: *mut c_void = std::ptr::null_mut();
    let mut negotiated_minor: u32 = 0;
    for (minor_ver, api_ver) in [
        (3u32, (1u32 << 22) | (3u32 << 12)),
        (2u32, (1u32 << 22) | (2u32 << 12)),
        (1u32, (1u32 << 22) | (1u32 << 12)),
        (0u32, 1u32 << 22),
    ] {
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: c"BellbirdDetect".as_ptr(),
            application_version: 1,
            p_engine_name: c"voice-hal".as_ptr(),
            engine_version: 1,
            api_version: api_ver,
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: std::ptr::null(),
        };
        let rc = unsafe { fn_create(&create_info, std::ptr::null(), &mut instance) };
        if rc == VK_SUCCESS && !instance.is_null() {
            negotiated_minor = minor_ver;
            break;
        }
        instance = std::ptr::null_mut();
    }
    if instance.is_null() {
        return VulkanProbeInfo::failed("create_instance_failed");
    }

    // Immediately wrap in RAII guard using instance-resolved destroy (falling back to loader).
    let destroy_ptr = resolve_vk(instance, c"vkDestroyInstance");
    let fn_destroy: FnDestroyInstance = if !destroy_ptr.is_null() {
        unsafe { std::mem::transmute::<*mut c_void, FnDestroyInstance>(destroy_ptr) }
    } else {
        loader_destroy.unwrap()
    };
    let vk_guard = VkInstanceGuard {
        instance,
        destroy: fn_destroy,
    };

    let enum_ptr = resolve_vk(vk_guard.instance, c"vkEnumeratePhysicalDevices");
    let props_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceProperties");
    let mem_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceMemoryProperties");
    let queue_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceQueueFamilyProperties");
    let dev_ext_ptr = resolve_vk(vk_guard.instance, c"vkEnumerateDeviceExtensionProperties");
    if enum_ptr.is_null() || props_ptr.is_null() || mem_ptr.is_null() || queue_ptr.is_null() {
        return VulkanProbeInfo::failed("symbols_missing");
    }

    let fn_enum: FnEnumPhysDevs = unsafe { std::mem::transmute(enum_ptr) };
    let fn_props: FnGetPhysProps = unsafe { std::mem::transmute(props_ptr) };
    let fn_mem: FnGetPhysMemProps = unsafe { std::mem::transmute(mem_ptr) };
    let fn_queues: FnGetQueueProps = unsafe { std::mem::transmute(queue_ptr) };
    let fn_dev_exts: Option<FnEnumDevExts> = if !dev_ext_ptr.is_null() {
        Some(unsafe { std::mem::transmute::<*mut c_void, FnEnumDevExts>(dev_ext_ptr) })
    } else {
        None
    };

    let props2_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceProperties2");
    let feats2_ptr = resolve_vk(vk_guard.instance, c"vkGetPhysicalDeviceFeatures2");
    let fn_props2: Option<FnGetPhysProps2> = if !props2_ptr.is_null() {
        Some(unsafe { std::mem::transmute::<*mut c_void, FnGetPhysProps2>(props2_ptr) })
    } else {
        None
    };
    let fn_feats2: Option<FnGetPhysFeats2> = if !feats2_ptr.is_null() {
        Some(unsafe { std::mem::transmute::<*mut c_void, FnGetPhysFeats2>(feats2_ptr) })
    } else {
        None
    };

    let mut dev_count: u32 = 0;
    let rc = unsafe { fn_enum(vk_guard.instance, &mut dev_count, std::ptr::null_mut()) };
    if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
        return VulkanProbeInfo::failed("enumerate_failed");
    }
    if dev_count == 0 {
        return VulkanProbeInfo {
            status: "no_devices".to_string(),
            devices: Vec::new(),
        };
    }
    let mut partial = rc == VK_INCOMPLETE;
    let mut cap = dev_count.min(8);
    if dev_count > 8 {
        partial = true;
    }
    let mut phys_devs = vec![std::ptr::null_mut(); cap as usize];
    let rc2 = unsafe { fn_enum(vk_guard.instance, &mut cap, phys_devs.as_mut_ptr()) };
    if rc2 != VK_SUCCESS && rc2 != VK_INCOMPLETE {
        return VulkanProbeInfo::failed("enumerate_failed");
    }
    if rc2 == VK_INCOMPLETE {
        partial = true;
    }
    phys_devs.truncate((cap as usize).min(phys_devs.len()));

    let mut devices = Vec::with_capacity(phys_devs.len());
    for pdev in phys_devs {
        if pdev.is_null() {
            continue;
        }
        let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        unsafe { fn_props(pdev, &mut props) };
        let major = (props.api_version >> 22) & 0x7f;
        let minor = (props.api_version >> 12) & 0x3ff;
        let patch = props.api_version & 0xfff;

        let nul_pos = props
            .device_name
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(props.device_name.len());
        let name_bytes: Vec<u8> = props.device_name[..nul_pos].iter().map(|&c| c as u8).collect();
        let name = sanitize_display(&String::from_utf8_lossy(&name_bytes), 64);

        let device_type = match props.device_type {
            1 => "INTEGRATED_GPU",
            2 => "DISCRETE_GPU",
            3 => "VIRTUAL_GPU",
            4 => "CPU",
            _ => "OTHER",
        }
        .to_string();

        // Exact byte offsets inside VkPhysicalDeviceLimits verified against NDK r29 vulkan_core.h:
        //   216 = maxComputeSharedMemorySize, 232 = maxComputeWorkGroupInvocations,
        //   236..248 = maxComputeWorkGroupSize[3].
        let read_limit_u32 = |off: usize| -> u32 {
            u32::from_ne_bytes([
                props.limits.raw[off],
                props.limits.raw[off + 1],
                props.limits.raw[off + 2],
                props.limits.raw[off + 3],
            ])
        };
        let max_shared_mem = read_limit_u32(216);
        let max_wg_invocations = read_limit_u32(232);
        let max_wg_size = [
            read_limit_u32(236),
            read_limit_u32(240),
            read_limit_u32(244),
        ];

        // Compute queue families
        let mut q_count: u32 = 0;
        unsafe { fn_queues(pdev, &mut q_count, std::ptr::null_mut()) };
        if q_count > 16 {
            partial = true;
        }
        let q_cap = q_count.min(16) as usize;
        let mut q_props: Vec<VkQueueFamilyProperties> =
            (0..q_cap).map(|_| unsafe { std::mem::zeroed() }).collect();
        let mut q_got = q_cap as u32;
        if q_got > 0 {
            unsafe { fn_queues(pdev, &mut q_got, q_props.as_mut_ptr()) };
        }
        let q_valid = (q_got as usize).min(q_props.len());
        let compute_queue_count: u32 = q_props[..q_valid]
            .iter()
            .filter(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            .map(|q| q.queue_count)
            .sum();

        // Memory properties -> device_local_mb & UMA inference
        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { fn_mem(pdev, &mut mem_props) };
        let heap_count = (mem_props.memory_heap_count as usize).min(16);
        let type_count = (mem_props.memory_type_count as usize).min(32);
        let mut heap_host_visible = [false; 16];
        for mt in &mem_props.memory_types[..type_count] {
            let hi = mt.heap_index as usize;
            if hi < heap_count
                && (mt.property_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                && (mt.property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0
            {
                heap_host_visible[hi] = true;
            }
        }
        let mut total_dev_local: u64 = 0;
        let mut host_vis_dev_local: u64 = 0;
        for (hi, h) in mem_props.memory_heaps[..heap_count].iter().enumerate() {
            if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
                total_dev_local = total_dev_local.saturating_add(h.size);
                if heap_host_visible[hi] {
                    host_vis_dev_local = host_vis_dev_local.saturating_add(h.size);
                }
            }
        }
        let uma_inferred = total_dev_local > 0
            && (host_vis_dev_local.saturating_mul(100) >= total_dev_local.saturating_mul(75));

        // Vulkan 1.1+ Subgroup properties & shader/storage/dot/cooperative-matrix features
        let mut subgroup_size = None;
        let mut subgroup_arithmetic = None;
        let mut subgroup_shuffle = None;
        let mut shader_float16 = None;
        let mut shader_int8 = None;
        let mut storage_16bit = None;
        let mut storage_8bit = None;
        let mut shader_integer_dot_product = None;
        let mut cooperative_matrix = None;

        // Effective API level is min(negotiated instance version, physical device version).
        let eff_v13 = (major > 1 || (major == 1 && minor >= 3)) && negotiated_minor >= 3;
        let eff_v12 = (major > 1 || (major == 1 && minor >= 2)) && negotiated_minor >= 2;
        let eff_v11 = (major > 1 || (major == 1 && minor >= 1)) && negotiated_minor >= 1;

        if eff_v11 {
            if let Some(f2) = fn_props2 {
                let mut sg = VkPhysicalDeviceSubgroupProperties {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                    p_next: std::ptr::null_mut(),
                    subgroup_size: 0,
                    supported_stages: 0,
                    supported_operations: 0,
                    quad_operations_in_all_stages: 0,
                };
                let mut p2 = VkPhysicalDeviceProperties2 {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                    p_next: (&mut sg as *mut VkPhysicalDeviceSubgroupProperties).cast(),
                    properties: unsafe { std::mem::zeroed() },
                };
                unsafe { f2(pdev, &mut p2) };
                if sg.subgroup_size > 0 {
                    subgroup_size = Some(sg.subgroup_size);
                    subgroup_arithmetic =
                        Some((sg.supported_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
                    subgroup_shuffle =
                        Some((sg.supported_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0);
                }
            }

            if let Some(f2) = fn_feats2 {
                // Enumerate device extensions so KHR feature structs are ONLY chained when advertised.
                let mut has_fp16_i8_ext = false;
                let mut has_8bit_ext = false;
                let mut has_int8_dot_ext = false;
                let mut has_coop_matrix_ext = false;
                if let Some(enum_ext) = fn_dev_exts {
                    let mut ext_count: u32 = 0;
                    let erc = unsafe {
                        enum_ext(pdev, std::ptr::null(), &mut ext_count, std::ptr::null_mut())
                    };
                    if erc != VK_SUCCESS {
                        partial = true;
                    }
                    if (erc == VK_SUCCESS || erc == VK_INCOMPLETE) && ext_count > 0 {
                        if ext_count > 512 {
                            partial = true;
                        }
                        let mut cap_e = ext_count.min(512);
                        let mut exts: Vec<VkExtensionProperties> = (0..cap_e)
                            .map(|_| unsafe { std::mem::zeroed() })
                            .collect();
                        let erc2 = unsafe {
                            enum_ext(pdev, std::ptr::null(), &mut cap_e, exts.as_mut_ptr())
                        };
                        if erc2 != VK_SUCCESS {
                            partial = true;
                        }
                        if erc2 == VK_SUCCESS || erc2 == VK_INCOMPLETE {
                            let n = (cap_e as usize).min(exts.len());
                            for e in &exts[..n] {
                                let nul = e
                                    .extension_name
                                    .iter()
                                    .position(|&c| c == 0)
                                    .unwrap_or(e.extension_name.len());
                                let bytes: Vec<u8> =
                                    e.extension_name[..nul].iter().map(|&c| c as u8).collect();
                                match bytes.as_slice() {
                                    b"VK_KHR_shader_float16_int8" => has_fp16_i8_ext = true,
                                    b"VK_KHR_8bit_storage" => has_8bit_ext = true,
                                    b"VK_KHR_shader_integer_dot_product" => has_int8_dot_ext = true,
                                    b"VK_KHR_cooperative_matrix" => has_coop_matrix_ext = true,
                                    _ => {}
                                }
                            }
                        }
                    }
                } else {
                    partial = true;
                }

                let mut s16 = VkPhysicalDevice16BitStorageFeatures {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                    p_next: std::ptr::null_mut(),
                    storage_buffer_16bit_access: 0,
                    uniform_and_storage_buffer_16bit_access: 0,
                    storage_push_constant_16: 0,
                    storage_input_output_16: 0,
                };
                let mut head: *mut c_void =
                    (&mut s16 as *mut VkPhysicalDevice16BitStorageFeatures).cast();

                let mut v12 = VkPhysicalDeviceVulkan12Features {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                    p_next: std::ptr::null_mut(),
                    bools: [0; 47],
                };
                let mut v13 = VkPhysicalDeviceVulkan13Features {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                    p_next: std::ptr::null_mut(),
                    bools: [0; 15],
                };
                let mut fp16_i8 = VkPhysicalDeviceShaderFloat16Int8Features {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                    p_next: std::ptr::null_mut(),
                    shader_float16: 0,
                    shader_int8: 0,
                };
                let mut s8 = VkPhysicalDevice8BitStorageFeatures {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                    p_next: std::ptr::null_mut(),
                    storage_buffer_8bit_access: 0,
                    uniform_and_storage_buffer_8bit_access: 0,
                    storage_push_constant_8: 0,
                };
                let mut dot_khr = VkPhysicalDeviceShaderIntegerDotProductFeatures {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
                    p_next: std::ptr::null_mut(),
                    shader_integer_dot_product: 0,
                };
                let mut coop_khr = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
                    p_next: std::ptr::null_mut(),
                    cooperative_matrix: 0,
                    cooperative_matrix_robust_buffer_access: 0,
                };

                if eff_v12 {
                    v12.p_next = head;
                    head = (&mut v12 as *mut VkPhysicalDeviceVulkan12Features).cast();
                } else {
                    if has_fp16_i8_ext {
                        fp16_i8.p_next = head;
                        head = (&mut fp16_i8 as *mut VkPhysicalDeviceShaderFloat16Int8Features)
                            .cast();
                    }
                    if has_8bit_ext {
                        s8.p_next = head;
                        head = (&mut s8 as *mut VkPhysicalDevice8BitStorageFeatures).cast();
                    }
                }
                if eff_v13 {
                    v13.p_next = head;
                    head = (&mut v13 as *mut VkPhysicalDeviceVulkan13Features).cast();
                } else if has_int8_dot_ext {
                    dot_khr.p_next = head;
                    head = (&mut dot_khr as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures)
                        .cast();
                }
                if has_coop_matrix_ext {
                    coop_khr.p_next = head;
                    head = (&mut coop_khr as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR)
                        .cast();
                }

                let mut feat2 = VkPhysicalDeviceFeatures2 {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                    p_next: head,
                    features: [0; 55],
                };
                unsafe { f2(pdev, &mut feat2) };
                storage_16bit = Some(s16.storage_buffer_16bit_access != 0);
                if eff_v12 {
                    storage_8bit = Some(v12.bools[2] != 0);
                    shader_float16 = Some(v12.bools[7] != 0);
                    shader_int8 = Some(v12.bools[8] != 0);
                } else {
                    if has_fp16_i8_ext {
                        shader_float16 = Some(fp16_i8.shader_float16 != 0);
                        shader_int8 = Some(fp16_i8.shader_int8 != 0);
                    }
                    if has_8bit_ext {
                        storage_8bit = Some(s8.storage_buffer_8bit_access != 0);
                    }
                }
                if eff_v13 {
                    shader_integer_dot_product = Some(v13.bools[13] != 0);
                } else if has_int8_dot_ext {
                    shader_integer_dot_product = Some(dot_khr.shader_integer_dot_product != 0);
                } else {
                    shader_integer_dot_product = Some(false);
                }
                cooperative_matrix = Some(has_coop_matrix_ext && coop_khr.cooperative_matrix != 0);
            }
        }

        devices.push(VulkanDeviceInfo {
            name,
            vendor_id_hex: format!("0x{:04x}", props.vendor_id),
            device_type,
            api_version: format!("{major}.{minor}.{patch}"),
            driver_version_hex: format!("0x{:x}", props.driver_version),
            compute_queue_count,
            max_compute_shared_memory_bytes: max_shared_mem,
            max_compute_workgroup_invocations: max_wg_invocations,
            max_compute_workgroup_size: max_wg_size,
            subgroup_size,
            subgroup_arithmetic,
            subgroup_shuffle,
            shader_float16,
            shader_int8,
            storage_16bit,
            storage_8bit,
            shader_integer_dot_product,
            cooperative_matrix,
            device_local_mb: total_dev_local / (1024 * 1024),
            uma_inferred,
        });
    }

    drop(vk_guard);
    VulkanProbeInfo {
        status: if partial { "partial" } else { "ok" }.to_string(),
        devices,
    }
}

#[cfg(unix)]
unsafe fn dlsym_opt<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
    let c_name = CString::new(name).ok()?;
    let ptr = libc::dlsym(handle, c_name.as_ptr());
    if ptr.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy(&ptr))
}

fn query_page_size_bytes() -> u64 {
    #[cfg(unix)]
    {
        let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if v > 0 {
            return v as u64;
        }
    }
    4096
}

fn read_meminfo_mb() -> (Option<u64>, Option<u64>, Option<u64>) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None, None);
    };
    let mut total = None;
    let mut avail = None;
    let mut swap = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).map(|kb| kb / 1024);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).map(|kb| kb / 1024);
        } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
            swap = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).map(|kb| kb / 1024);
        }
    }
    (total, avail, swap)
}

fn probe_adpf_and_thermal_apis() -> (bool, bool) {
    #[cfg(target_os = "android")]
    {
        let Ok(c_lib) = CString::new("libandroid.so") else {
            return (false, false);
        };
        let raw = unsafe { libc::dlopen(c_lib.as_ptr(), probe_dlopen_flags()) };
        if raw.is_null() {
            return (false, false);
        }
        let guard = ProbeDlHandle(raw);
        type FnGetHintMgr = unsafe extern "C" fn() -> *mut c_void;
        type FnAcquireThermal = unsafe extern "C" fn() -> *mut c_void;
        type FnReleaseThermal = unsafe extern "C" fn(*mut c_void);

        let adpf_ok = unsafe { dlsym_opt::<FnGetHintMgr>(guard.0, "APerformanceHint_getManager") }
            .is_some_and(|f| !unsafe { f() }.is_null());

        let thermal_ok = match (
            unsafe { dlsym_opt::<FnAcquireThermal>(guard.0, "AThermal_acquireManager") },
            unsafe { dlsym_opt::<FnReleaseThermal>(guard.0, "AThermal_releaseManager") },
        ) {
            (Some(acq), Some(rel)) => {
                let mgr = unsafe { acq() };
                if !mgr.is_null() {
                    unsafe { rel(mgr) };
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        (adpf_ok, thermal_ok)
    }
    #[cfg(not(target_os = "android"))]
    {
        (false, false)
    }
}

fn looks_like_mac_address(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 17 {
        return false;
    }
    for win in bytes.windows(17) {
        let sep = win[2];
        if (sep == b':' || sep == b'-')
            && win[5] == sep
            && win[8] == sep
            && win[11] == sep
            && win[14] == sep
            && [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16]
                .iter()
                .all(|&i| win[i].is_ascii_hexdigit())
        {
            return true;
        }
    }
    false
}

fn looks_like_path_or_serial(s: &str) -> bool {
    // Reject filesystem path segments (e.g. `/sdcard/`, `/data/`, `/home/`, `/mnt/`, `C:\`)
    if s.contains(":/") || s.contains(":\\") || s.starts_with('/') || s.contains("/../") {
        return true;
    }
    // Any slash-separated path with >= 2 slashes (e.g. `a/b/c`)
    if s.bytes().filter(|&b| b == b'/').count() >= 2 {
        return true;
    }
    // Reject long opaque hex/numeric serial-like tokens (>= 15 digits or >= 16 hex chars)
    for tok in s.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 15 && tok.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
        if tok.len() >= 16 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return true;
        }
    }
    looks_like_mac_address(s)
}

/// Sanitize a display string BEFORE truncation: strip control chars, redact paths/MACs/serials.
pub fn sanitize_display(raw: &str, max_chars: usize) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|&ch| !ch.is_control())
        .collect();
    if cleaned.is_empty() {
        return String::new();
    }
    if looks_like_path_or_serial(&cleaned) {
        return "[redacted]".to_string();
    }
    cleaned.chars().take(max_chars).collect()
}

/// Sanitize a strict external identifier (e.g. `abi`, `android_release`): alphanumeric/dot/dash/underscore only,
/// no colons/paths/MACs/serials.
fn sanitize_strict_ident(raw: &str, max_len: usize) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > max_len || looks_like_path_or_serial(trimmed) {
        return None;
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return None;
    }
    Some(trimmed.to_string())
}

/// Sanitize a strict identifier/token string (ASCII safe, no path separators, bounded length).
pub fn sanitize_token(raw: &str, max_len: usize) -> String {
    raw.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':' | '+'))
        .take(max_len)
        .collect()
}

pub fn json_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_str(v: &Option<String>) -> String {
    match v {
        Some(s) => json_str(s),
        None => "null".to_string(),
    }
}

fn json_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_i64(v: Option<i64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_bool(v: Option<bool>) -> String {
    match v {
        Some(b) => b.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.3}"),
        _ => "null".to_string(),
    }
}

fn json_usize_array(items: &[usize]) -> String {
    let mut out = String::from("[");
    for (i, n) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{n}");
    }
    out.push(']');
    out
}

/// Escape plain text inside a GitHub-Flavored Markdown table cell or heading.
/// Preserves parentheses for readability while neutralizing links/images (`[ ] !`),
/// raw HTML (`< >`), emphasis (`* _`), headings (`#`), code spans (`` ` ``), and table pipes (`|`).
pub fn md_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' | '|' | '[' | ']' | '<' | '>' | '*' | '_' | '#' | '!' => {
                out.push('\\');
                out.push(ch);
            }
            '`' => out.push('\''),
            '\n' | '\r' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Sanitize text placed inside an inline Markdown code span (`` `...` ``) within a GFM table cell.
/// Inside backticks, GitHub does not interpret backslash escapes for `_` or `(`, so only backticks,
/// table-splitting `|`, and newlines are neutralized.
pub fn md_code_span(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '|' => out.push_str("\\|"),
            '`' => out.push('\''),
            '\n' | '\r' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn fmt_opt_f64(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.prec$}"),
        _ => "N/A".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendor_public_lib_filter_keeps_only_allowlisted_npu_gpu_libs() {
        let sample = r#"
            # vendor public libraries
            libcdsprpc.so
            libQnnHtp.so 64
            libneuron_adapter.so
            liboem_telemetry.so
            ../escape/libcdsprpc.so
            libOpenCL.so
            libcdsprpc.so
        "#;
        let filtered = filter_vendor_public_lib_lines(sample);
        assert_eq!(
            filtered,
            vec![
                "libOpenCL.so",
                "libQnnHtp.so",
                "libcdsprpc.so",
                "libneuron_adapter.so",
            ]
        );
    }

    #[test]
    fn json_and_markdown_escape_independently_and_handle_nonfinite_floats() {
        assert_eq!(json_str("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
        assert_eq!(json_opt_f64(Some(f64::NAN)), "null");
        assert_eq!(json_opt_f64(Some(f64::INFINITY)), "null");
        assert_eq!(json_opt_f64(Some(12.3456)), "12.346");
        assert_eq!(
            md_escape("![img](https://x) <b>Adreno|830`test\nline</b>"),
            "\\!\\[img\\](https://x) \\<b\\>Adreno\\|830'test line\\</b\\>"
        );
        assert_eq!(
            md_code_span("untrusted_app|arm_i8mm`x\ny"),
            "untrusted_app\\|arm_i8mm'x y"
        );
        // Redacts paths, MACs, IMEI/serials BEFORE truncating.
        assert_eq!(sanitize_display("/data/user/0/secret", 64), "[redacted]");
        assert_eq!(sanitize_display("/sdcard/Download/foo", 64), "[redacted]");
        assert_eq!(sanitize_display("aa:bb:cc:dd:ee:ff", 64), "[redacted]");
        assert_eq!(sanitize_display("dev 861234567890123", 10), "[redacted]");
        assert_eq!(sanitize_display("0123456789abcdef", 64), "[redacted]");
        assert_eq!(sanitize_display("小米 15 Pro", 64), "小米 15 Pro");
    }

    #[test]
    fn collect_probe_report_without_bench_produces_valid_json_and_markdown() {
        let opts = ProbeOptions::cli_default("0.1.0", false);
        let report = DeviceProbeReport::collect(&opts);
        let json = report.to_json();
        assert!(json.contains("\"schema_version\": 1"));
        assert!(json.contains("\"report_kind\": \"bellbird-device-report\""));
        assert!(json.contains("\"matched_id\":"));
        assert!(json.contains("\"dlopen_libcdsprpc_status\":"));
        let md = report.to_markdown();
        assert!(md.contains("Bellbird Device Hardware Report"));
        assert!(md.contains("Readiness"));
        assert!(md.contains("FastRPC / Accel Libs"));
    }

    #[test]
    fn hexagon_arch_ver_bcd_and_fastrpc_ipc_roundtrip() {
        assert_eq!(decode_hexagon_arch_ver(0x1008c69), Some(69));
        assert_eq!(decode_hexagon_arch_ver(0x8c79), Some(79));
        assert_eq!(decode_hexagon_arch_ver(0x8c73), Some(73));
        assert_eq!(decode_hexagon_arch_ver(0x8c81), Some(81));
        assert_eq!(decode_hexagon_arch_ver(0x8c85), Some(85));
        assert_eq!(decode_hexagon_arch_ver(0), None);
        assert_eq!(decode_hexagon_arch_ver(0x8cff), None);

        let rt = FastRpcRuntimeProbe {
            dlopen_status: "ok".to_string(),
            dlopen_error_code: None,
            cdsp_hexagon_arch: Some(79),
            cdsp_arch_ver_hex: Some("0x8c79".to_string()),
            cdsp_vtcm_mb: Some(8),
            cdsp_hvx_128b_units: Some(6),
            cdsp_unsigned_pd: Some(true),
            opencl_dlopen_status: "ok".to_string(),
            mtk_neuron_dlopen_status: "not_found".to_string(),
        };
        let encoded = rt.encode_ipc();
        let decoded = FastRpcRuntimeProbe::decode_ipc(&encoded, None);
        assert_eq!(decoded.dlopen_status, "ok");
        assert_eq!(decoded.cdsp_hexagon_arch, Some(79));
        assert_eq!(decoded.cdsp_arch_ver_hex.as_deref(), Some("0x8c79"));
        assert_eq!(decoded.cdsp_vtcm_mb, Some(8));
        assert_eq!(decoded.cdsp_hvx_128b_units, Some(6));
        assert_eq!(decoded.cdsp_unsigned_pd, Some(true));
        assert_eq!(decoded.opencl_dlopen_status, "ok");
        assert_eq!(decoded.mtk_neuron_dlopen_status, "not_found");

        let crashed = FastRpcRuntimeProbe::decode_ipc("crashed", Some("crashed"));
        assert_eq!(crashed.dlopen_status, "crashed");
        assert_eq!(crashed.cdsp_hexagon_arch, None);
    }
}
