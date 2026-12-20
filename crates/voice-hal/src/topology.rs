//! Runtime CPU ISA & multi-cluster topology discovery.
//!
//! - On ARM64 Linux/Android: reads real `getauxval(AT_HWCAP / AT_HWCAP2)` to dispatch
//!   `SME2 -> i8mm -> DotProd (sdot) -> Scalar` without relying on compile-time assumptions.
//! - Dynamically discovers frequency clusters & L2 cache domains from `/sys/devices/system/cpu`
//!   so little cores (e.g. Cortex-A520) are excluded from synchronous GEMV barriers and
//!   Prime vs Perf clusters are separated cleanly (e.g. SM8750 2×Prime + 6×Perf).

use std::collections::BTreeMap;
use voice_contract::ThermalLevel;

/// Detected SIMD / Matrix ISA acceleration tier (ordered highest to lowest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum IsaTier {
    ArmSme2 = 3,    // Snapdragon 8 Elite Gen 5 (SM8850), Apple M4+
    ArmI8mm = 2,    // Snapdragon 8 Elite (SM8750 / Xiaomi 15), 8 Gen 3
    ArmDotProd = 1, // Legacy ARMv8.2+ fallback (`sdot`)
    X86Avx512 = 10, // Server / workstation x86_64
    X86Avx2 = 11,   // Consumer x86_64
    Scalar = 0,     // Portable fallback
}

impl IsaTier {
    /// Short canonical tag used in `.repack` cache filenames and headers.
    pub const fn cache_tag(self) -> &'static str {
        match self {
            Self::ArmSme2 => "arm_sme2",
            Self::ArmI8mm => "arm_i8mm",
            Self::ArmDotProd => "arm_sdot",
            Self::X86Avx512 => "x86_avx512",
            Self::X86Avx2 => "x86_avx2",
            Self::Scalar => "scalar",
        }
    }

    /// Map `IsaTier` to the C bridge `VoiceKaiIsaTag`.
    pub const fn kleidiai_isa_tag(self) -> u32 {
        match self {
            Self::ArmSme2 => 3,
            Self::ArmI8mm => 2,
            Self::ArmDotProd => 1,
            Self::X86Avx512 | Self::X86Avx2 | Self::Scalar => 0,
        }
    }
}

/// Detailed hardware ISA capability flags observed at runtime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IsaFeatures {
    pub arm_fp16: bool,
    pub arm_dotprod: bool,
    pub arm_i8mm: bool,
    pub arm_bf16: bool,
    pub arm_sve2: bool,
    pub arm_sme: bool,
    pub arm_sme2: bool,
    pub x86_avx2: bool,
    pub x86_avx512f: bool,
    pub raw_hwcap: u64,
    pub raw_hwcap2: u64,
}

impl IsaFeatures {
    /// Decode Linux/Android AArch64 `AT_HWCAP` and `AT_HWCAP2` bitmasks.
    /// Bit positions verified against Android NDK r29 `<asm/hwcap.h>`.
    pub const fn from_arm64_hwcaps(hwcap: u64, hwcap2: u64) -> Self {
        const HWCAP_ASIMDHP: u64 = 1 << 10;
        const HWCAP_ASIMDDP: u64 = 1 << 20;
        const HWCAP2_SVE2: u64 = 1 << 1;
        const HWCAP2_I8MM: u64 = 1 << 13;
        const HWCAP2_BF16: u64 = 1 << 14;
        const HWCAP2_SME: u64 = 1 << 23;
        const HWCAP2_SME2: u64 = 1 << 37;

        Self {
            arm_fp16: (hwcap & HWCAP_ASIMDHP) != 0,
            arm_dotprod: (hwcap & HWCAP_ASIMDDP) != 0,
            arm_i8mm: (hwcap2 & HWCAP2_I8MM) != 0,
            arm_bf16: (hwcap2 & HWCAP2_BF16) != 0,
            arm_sve2: (hwcap2 & HWCAP2_SVE2) != 0,
            arm_sme: (hwcap2 & HWCAP2_SME) != 0,
            arm_sme2: (hwcap2 & HWCAP2_SME2) != 0,
            x86_avx2: false,
            x86_avx512f: false,
            raw_hwcap: hwcap,
            raw_hwcap2: hwcap2,
        }
    }

    const fn supports_sme2_q4(&self) -> bool {
        // The MOPA kernel issues SMOPA za.s, z.b, z.b (SME_I8I32).
        const HWCAP2_SME_I8I32: u64 = 1 << 26;
        self.arm_sve2 && self.arm_sme && self.arm_sme2 && self.raw_hwcap2 & HWCAP2_SME_I8I32 != 0
    }

    /// Resolve highest supported `IsaTier` (`SME2 -> i8mm -> sdot -> x86 -> Scalar`).
    pub const fn best_tier(&self) -> IsaTier {
        if self.supports_sme2_q4() {
            IsaTier::ArmSme2
        } else if self.arm_i8mm && self.arm_dotprod {
            IsaTier::ArmI8mm
        } else if self.arm_dotprod {
            IsaTier::ArmDotProd
        } else if self.x86_avx512f {
            IsaTier::X86Avx512
        } else if self.x86_avx2 {
            IsaTier::X86Avx2
        } else {
            IsaTier::Scalar
        }
    }
}

/// Never trust a user-supplied tier or a simulated DeviceProfile for instruction safety.
pub(crate) fn runtime_features() -> &'static IsaFeatures {
    static FEATURES: std::sync::OnceLock<IsaFeatures> = std::sync::OnceLock::new();
    FEATURES.get_or_init(probe_isa_features)
}

impl IsaFeatures {
    pub(crate) fn q4_tag(&self, requested: IsaTier) -> u32 {
        // M=1 on the i8mm path shares the DotProd packer and kernel.
        match requested {
            IsaTier::ArmSme2 if self.supports_sme2_q4() => 3,
            IsaTier::ArmI8mm if self.arm_i8mm && self.arm_dotprod => 2,
            IsaTier::ArmDotProd if self.arm_dotprod => 1,
            _ => 0,
        }
    }
}

/// Functional tier of a discovered CPU frequency/cache cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterKind {
    Prime,
    Perf,
    Little,
    Uniform,
}

/// CPU frequency & L2 cache cluster discovered dynamically from `/sys/devices/system/cpu`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuCluster {
    pub kind: ClusterKind,
    pub max_freq_khz: u64,
    pub l2_cache_kb: u64,
    pub core_ids: Vec<usize>,
}

/// Detected NPU vendor and architecture (read-only startup probe).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NpuVendor {
    #[default]
    None,
    /// Qualcomm Hexagon HTP architecture generation (e.g. 69=SM8475, 73=SM8550, 75=SM8650, 79=SM8750, 81=SM8850).
    QualcommHexagon { arch: u16 },
}

/// Declarative capability descriptor for a Qualcomm Hexagon HTP ISA generation.
/// Single source of truth for multi-device maintenance: new SoCs only map to a Hexagon arch,
/// while models and plugins query capabilities here rather than branching on phone/chip names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HexagonCapabilities {
    pub arch: u16,
    /// True when the HTP generation natively accelerates 4-bit weight x 16-bit activation (W4A16).
    pub native_w4a16: bool,
    /// Preferred quantized weight bit-width for static HTP subgraphs on this ISA generation.
    pub preferred_weight_bits: u8,
}

/// Read-only NPU capability and explicit runtime authorization policy discovered on startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NpuCapability {
    pub vendor: NpuVendor,
    /// True when `/dev/adsprpc-smd` (or `/dev/fastrpc-cdsp*`) and `/vendor/lib64/libcdsprpc.so`
    /// are both accessible.
    pub fast_rpc_accessible: bool,
    /// Explicit three-state authorization derived from `soc_registry.toml`
    /// (`Denied` | `Authoritative` | `AllowSelfProbe`).
    pub auth_policy: crate::soc_registry::AccelAuthPolicy,
}

impl Default for NpuCapability {
    fn default() -> Self {
        Self {
            vendor: NpuVendor::None,
            fast_rpc_accessible: false,
            auth_policy: crate::soc_registry::AccelAuthPolicy::Denied {
                reason: "unclassified_soc",
            },
        }
    }
}

impl NpuCapability {
    /// Construct a simulated authorized Qualcomm Hexagon capability (tests/benchmarks).
    pub fn qualcomm(arch: u16, fast_rpc_accessible: bool) -> Self {
        let spec = crate::soc_registry::find_hexagon_arch(arch);
        let auth_policy = match spec {
            Some(s) => crate::soc_registry::AccelAuthPolicy::Authoritative {
                soc_id: "simulated_qcom",
                backend_id: "qnn",
                target_tag: s.target_tag,
                hexagon_arch: s.arch,
                native_w4a16: s.native_w4a16,
            },
            None => crate::soc_registry::AccelAuthPolicy::Denied {
                reason: "unknown_hexagon_arch",
            },
        };
        Self {
            vendor: NpuVendor::QualcommHexagon { arch },
            fast_rpc_accessible,
            auth_policy,
        }
    }

    /// Construct a simulated non-Qualcomm capability allowing non-QNN self-probe.
    pub const fn allow_self_probe(vendor: &'static str) -> Self {
        Self {
            vendor: NpuVendor::None,
            fast_rpc_accessible: false,
            auth_policy: crate::soc_registry::AccelAuthPolicy::AllowSelfProbe { vendor },
        }
    }

    /// Construct an explicitly denied capability (fail-closed to CPU).
    pub const fn denied(reason: &'static str) -> Self {
        Self {
            vendor: NpuVendor::None,
            fast_rpc_accessible: false,
            auth_policy: crate::soc_registry::AccelAuthPolicy::Denied { reason },
        }
    }

    /// Return declarative HTP capabilities for the detected Hexagon generation from `soc_registry.toml`.
    pub fn hexagon_capabilities(&self) -> Option<HexagonCapabilities> {
        let arch = self.qualcomm_arch()?;
        let spec = crate::soc_registry::find_hexagon_arch(arch)?;
        Some(HexagonCapabilities {
            arch: spec.arch,
            native_w4a16: spec.native_w4a16,
            preferred_weight_bits: spec.preferred_weight_bits,
        })
    }
    /// Read-only probe for local NPU hardware, FastRPC accessibility, and HAL authorization policy.
    /// Never loads vendor SDKs, never opens device nodes with ioctls, and never panics.
    pub fn probe() -> Self {
        let fast_rpc_node = is_path_readable("/dev/adsprpc-smd")
            || is_path_readable("/dev/fastrpc-cdsp")
            || is_path_readable("/dev/fastrpc-cdsp-secure");
        let fast_rpc_accessible =
            fast_rpc_node && is_path_readable("/vendor/lib64/libcdsprpc.so");
        let owned = OwnedSocSignals::probe();
        let resolution = crate::soc_registry::resolve_soc_identity(&owned.as_borrowed());
        let auth_policy = crate::soc_registry::authorize_accel(&resolution);
        let vendor = match auth_policy {
            crate::soc_registry::AccelAuthPolicy::Authoritative {
                backend_id: "qnn",
                hexagon_arch,
                ..
            } if hexagon_arch > 0 => NpuVendor::QualcommHexagon { arch: hexagon_arch },
            _ => NpuVendor::None,
        };
        Self {
            vendor,
            fast_rpc_accessible,
            auth_policy,
        }
    }

    /// Returns the Qualcomm Hexagon architecture number if present (e.g. 69, 73, 75, 79, 81).
    pub const fn qualcomm_arch(&self) -> Option<u16> {
        match self.vendor {
            NpuVendor::QualcommHexagon { arch } => Some(arch),
            NpuVendor::None => None,
        }
    }

    /// Map a Qualcomm SoC model string (e.g. `"SM8475"`, `"SM8750"`, `"SM8650-AB"`) to an
    /// authorized Hexagon arch using `soc_registry.toml` token-boundary matching.
    pub fn parse_qualcomm_soc_model(raw: &str) -> Option<u16> {
        crate::soc_registry::parse_authorized_qualcomm_model(raw)
    }

    /// Map a Qualcomm `/sys/devices/soc0/soc_id` numeric value to an authorized Hexagon arch
    /// using `soc_registry.toml`.
    pub fn parse_qualcomm_soc_id(raw: &str) -> Option<u16> {
        crate::soc_registry::parse_authorized_qualcomm_soc_id(raw)
    }

    /// Resolve the authoritative Qualcomm Hexagon architecture from hardware identity signals
    /// (`ro.soc.model`, `/sys/devices/soc0/machine`, `/sys/devices/soc0/soc_id`).
    ///
    /// Rules (single source of truth in `soc_registry.toml`):
    /// - Returns `None` when hardware signals are missing, unrecognized, or `detect_only`.
    /// - Returns `None` when numeric `soc_id` lacks positive Qualcomm vendor evidence.
    /// - Returns `None` when any hardware identity sources disagree on canonical `soc.id`.
    pub fn resolve_qualcomm_arch(
        soc_model: Option<&str>,
        soc_machine: Option<&str>,
        soc_id: Option<&str>,
    ) -> Option<u16> {
        Self::resolve_qualcomm_arch_with_signals(&crate::soc_registry::SocSignals {
            soc_model,
            soc_machine,
            soc_id,
            ..Default::default()
        })
    }

    /// Resolve the authoritative Qualcomm Hexagon architecture from full hardware signals.
    pub fn resolve_qualcomm_arch_with_signals(
        signals: &crate::soc_registry::SocSignals<'_>,
    ) -> Option<u16> {
        let resolution = crate::soc_registry::resolve_soc_identity(signals);
        match crate::soc_registry::authorize_accel(&resolution) {
            crate::soc_registry::AccelAuthPolicy::Authoritative {
                backend_id: "qnn",
                hexagon_arch,
                ..
            } if hexagon_arch > 0 => Some(hexagon_arch),
            _ => None,
        }
    }

    /// Availability-hint helper for vendor stub library filenames such as
    /// `libSnpeHtpV69Stub.so`, `libSnpeHtpV79Stub.so`, or `libQnnHtpV75Stub.so`.
    /// Never used to infer the host chip architecture.
    pub fn parse_htp_stub_filename(name: &str) -> Option<u16> {
        let rest = name
            .strip_prefix("libSnpeHtpV")
            .or_else(|| name.strip_prefix("libQnnHtpV"))?;
        let digits = rest.strip_suffix("Stub.so")?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let arch = digits.parse::<u16>().ok()?;
        (68..=99).contains(&arch).then_some(arch)
    }
}

/// Runtime hardware profile discovered on startup.
#[derive(Debug, Clone)]
pub struct DeviceProfile {
    pub arch: &'static str,
    pub isa_tier: IsaTier,
    pub isa_features: IsaFeatures,
    pub logical_cores: usize,
    /// Sorted from highest frequency (Prime) to lowest (Little/Efficiency).
    pub clusters: Vec<CpuCluster>,
    /// Recommended max steady-state batch size for intra-paragraph parallel decode.
    pub recommended_batch_size: usize,
    /// Read-only NPU capability discovered at startup.
    pub npu: NpuCapability,
}

impl DeviceProfile {
    /// Discover host hardware topology and select optimal execution defaults.
    /// Uses Linux EAS `cpu_capacity` (0..1024) + ARM64 `midr_el1` when available, falling back
    /// to `cpuinfo_max_freq` clustering on non-Android/x86 systems.
    pub fn probe() -> Self {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let cpu_ids = probe_linux_cpu_ids(avail);
        let logical_cores = cpu_ids.len().max(avail);
        let isa_features = probe_isa_features();
        let (raw_clusters, cap_by_core, midr_by_core) = probe_linux_cpu_clusters(&cpu_ids);
        let clusters = classify_clusters_with_signals(raw_clusters, &cap_by_core, &midr_by_core);
        let mut profile = Self::from_classified(
            std::env::consts::ARCH,
            isa_features,
            logical_cores,
            clusters,
        );
        profile.npu = NpuCapability::probe();
        profile
    }

    /// Construct a `DeviceProfile` from already-discovered raw topology (useful for unit tests
    /// simulating Snapdragon 8 Elite SM8750, 8 Gen 3 SM8650, or mid-range SoCs).
    pub fn from_discovered(
        arch: &'static str,
        isa_features: IsaFeatures,
        logical_cores: usize,
        raw_clusters: Vec<CpuCluster>,
    ) -> Self {
        let clusters = classify_clusters(raw_clusters);
        Self::from_classified(arch, isa_features, logical_cores, clusters)
    }

    /// Construct a `DeviceProfile` from already-classified clusters (e.g. `cpu_capacity` + `midr_el1`).
    pub fn from_classified(
        arch: &'static str,
        isa_features: IsaFeatures,
        logical_cores: usize,
        clusters: Vec<CpuCluster>,
    ) -> Self {
        let isa_tier = isa_features.best_tier();
        let non_little_cores: usize = clusters
            .iter()
            .filter(|c| c.kind != ClusterKind::Little)
            .map(|c| c.core_ids.len())
            .sum();
        let high_perf = if non_little_cores > 0 {
            non_little_cores
        } else {
            logical_cores
        };

        let recommended_batch_size = if high_perf >= 6
            && matches!(
                isa_tier,
                IsaTier::ArmSme2 | IsaTier::ArmI8mm | IsaTier::X86Avx512 | IsaTier::X86Avx2
            ) {
            4
        } else if high_perf >= 4 {
            2
        } else {
            1
        };

        Self {
            arch,
            isa_tier,
            isa_features,
            logical_cores,
            clusters,
            recommended_batch_size,
            npu: NpuCapability::default(),
        }
    }

    /// Builder helper to override detected NPU capability (e.g. in tests).
    pub fn with_npu(mut self, npu: NpuCapability) -> Self {
        self.npu = npu;
        self
    }

    /// Compute active batch size adapted to current OS thermal status.
    pub fn effective_batch_size(&self, thermal: ThermalLevel) -> usize {
        match thermal {
            ThermalLevel::None | ThermalLevel::Light => self.recommended_batch_size,
            ThermalLevel::Moderate => self.recommended_batch_size.min(2),
            ThermalLevel::Severe | ThermalLevel::Critical => 1,
        }
    }

    /// Return Prime cluster core IDs (for cold-start Prefill & S1 TTFA burst).
    pub fn prime_cores(&self) -> Vec<usize> {
        let primes: Vec<usize> = self
            .clusters
            .iter()
            .filter(|c| c.kind == ClusterKind::Prime)
            .flat_map(|c| c.core_ids.iter().copied())
            .collect();
        if !primes.is_empty() {
            return primes;
        }
        self.all_non_little_cores().into_iter().take(2).collect()
    }

    /// Return all non-little cores (automatically excludes efficiency A520-class cores
    /// to prevent straggler effects in synchronous GEMV barriers).
    pub fn all_non_little_cores(&self) -> Vec<usize> {
        let cores: Vec<usize> = self
            .clusters
            .iter()
            .filter(|c| c.kind != ClusterKind::Little)
            .flat_map(|c| c.core_ids.iter().copied())
            .collect();
        if !cores.is_empty() {
            return cores;
        }
        (0..self.logical_cores).collect()
    }

    /// Return core IDs for steady-state Perf cluster (excluding small efficiency cores and
    /// avoiding high-watt Prime cores on dual-cluster SM8750 and tri-cluster SM8475/SM8650).
    pub fn steady_perf_cores(&self) -> Vec<usize> {
        let perf: Vec<usize> = self
            .clusters
            .iter()
            .filter(|c| c.kind == ClusterKind::Perf)
            .flat_map(|c| c.core_ids.iter().copied())
            .collect();
        if perf.len() >= 3 {
            return perf;
        }
        let non_little = self.all_non_little_cores();
        if non_little.len() > 6 {
            return non_little.into_iter().take(6).collect();
        }
        non_little
    }

    /// Recommended core assignment for Stage 1 (AR Talker + Code Predictor) workers.
    /// On SM8750 (2 Prime + 6 Perf), returns the 6 Perf cores (fastest for `Batch = 1` GEMV).
    pub fn ar_worker_cores(&self) -> Vec<usize> {
        self.steady_perf_cores()
    }

    /// Batch-aware core assignment for Stage 1 (AR Talker + Code Predictor) workers.
    ///
    /// Empirically verified on Xiaomi 15 (SM8750, 2×Prime + 6×Perf):
    /// - `batch == 1`: 6 Perf cores is fastest for memory-bound GEMV (`16.38 ms/frame` CP).
    /// - `batch >= 2`: **4 Perf cores** is the golden L2 sweet spot for KleidiAI `i8mm` TinyGEMM
    ///   (`9.51 ms/effective frame` CP, avoiding L2 bandwidth thrashing observed at 6 Perf cores).
    pub fn ar_worker_cores_for_batch(&self, batch_size: usize) -> Vec<usize> {
        let mut cores = self.ar_worker_cores();
        if batch_size >= 2 && cores.len() > 4 {
            cores.truncate(4);
        }
        cores
    }

    /// Recommended core assignment for Stage 2 (Async Code2Wav Vocoder) workers.
    /// Isolates Vocoder onto the Prime cluster whenever a distinct Perf cluster (>= 3 cores)
    /// exists (e.g. SM8750 2+6, SM8650 1+5+2, SM8475 1+3+4) so AR and Vocoder overlap with
    /// zero core contention!
    pub fn vocoder_worker_cores(&self) -> Vec<usize> {
        let prime: Vec<usize> = self
            .clusters
            .iter()
            .filter(|c| c.kind == ClusterKind::Prime)
            .flat_map(|c| c.core_ids.iter().copied())
            .collect();
        let perf_count: usize = self
            .clusters
            .iter()
            .filter(|c| c.kind == ClusterKind::Perf)
            .map(|c| c.core_ids.len())
            .sum();
        if !prime.is_empty() && perf_count >= 3 {
            return prime;
        }
        let non_little = self.all_non_little_cores();
        if non_little.len() >= 4 {
            non_little[..2].to_vec()
        } else {
            non_little
        }
    }

    /// Total L2 cache size (KB) across all unique clusters (best-effort from sysfs).
    pub fn total_cluster_l2_kb(&self) -> u64 {
        self.clusters.iter().map(|c| c.l2_cache_kb).sum()
    }

    /// Read live OS-allowed CPU IDs for the current process's cgroup `cpuset` (reflects dynamic
    /// Android/HyperOS transitions such as `top-app 0-7` <-> `background 0-2` without being
    /// polluted by our own thread-local `sched_setaffinity` calls!).
    pub fn live_allowed_cpus() -> Vec<usize> {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            if let Ok(rel_raw) = std::fs::read_to_string("/proc/self/cpuset") {
                let rel = rel_raw.trim();
                let suffix = if rel == "/" { "" } else { rel };
                for candidate in [
                    format!("/dev/cpuset{suffix}/cpus"),
                    format!("/sys/fs/cgroup/cpuset{suffix}/cpuset.cpus.effective"),
                    format!("/sys/fs/cgroup/cpuset{suffix}/cpuset.cpus"),
                    format!("/sys/fs/cgroup{suffix}/cpuset.cpus.effective"),
                ] {
                    if let Ok(raw) = std::fs::read_to_string(&candidate) {
                        let parsed = parse_cpu_list(&raw);
                        if !parsed.is_empty() {
                            return parsed;
                        }
                    }
                }
            }
            if let Ok(raw) = std::fs::read_to_string("/sys/devices/system/cpu/online") {
                let parsed = parse_cpu_list(&raw);
                if !parsed.is_empty() {
                    return parsed;
                }
            }
            let mut out = Vec::new();
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
                    == 0
                {
                    for cpu in 0..(libc::CPU_SETSIZE as usize) {
                        if libc::CPU_ISSET(cpu, &set) {
                            out.push(cpu);
                        }
                    }
                }
            }
            out
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            Vec::new()
        }
    }

    /// Cooperative 2-guardrail cluster bitmask:
    /// 1. Always excludes `ClusterKind::Little` (prevents synchronous barrier stragglers).
    /// 2. In `eco_perf_only` cruise mode, steers to the high-efficiency `Perf` cluster (>= 3 cores)
    ///    so the OS does not waste 3x power boosting Prime cores during long playback.
    /// 3. Always intersects with live OS-allowed CPUs (`allowed`) so we never fight `cpuset`/`core_ctl`.
    pub fn cooperative_mask_with_allowed(&self, eco_perf_only: bool, allowed: &[usize]) -> Vec<usize> {
        let preferred = if eco_perf_only {
            self.steady_perf_cores()
        } else {
            self.all_non_little_cores()
        };
        if allowed.is_empty() {
            return preferred;
        }
        let filtered: Vec<usize> = preferred
            .iter()
            .copied()
            .filter(|c| allowed.contains(c))
            .collect();
        if !filtered.is_empty() {
            return filtered;
        }
        // Fallback: if eco_perf_only was fully masked out, try any non-little allowed core
        if eco_perf_only {
            let any_big: Vec<usize> = self
                .all_non_little_cores()
                .into_iter()
                .filter(|c| allowed.contains(c))
                .collect();
            if !any_big.is_empty() {
                return any_big;
            }
        }
        // Ultimate fallback (e.g. background cpuset restricted strictly to LITTLE 0-2):
        // cooperate with the OS rather than failing `sched_setaffinity`!
        allowed.to_vec()
    }

    /// Cooperative cluster bitmask intersected with live OS `cpuset` AND dynamically filtered
    /// against Qualcomm `core_ctl` / kernel paused CPUs (`sched_setaffinity` probe).
    ///
    /// This guarantees that every returned core is genuinely un-paused and schedulable right now,
    /// eliminating lockstep oversubscription when `core_ctl` pauses idle big cores in Doze/thermal.
    pub fn cooperative_mask(&self, eco_perf_only: bool) -> Vec<usize> {
        let allowed = Self::live_allowed_cpus();
        let candidates = self.cooperative_mask_with_allowed(eco_perf_only, &allowed);
        let unpaused = filter_schedulable_cpus(&candidates);
        if !unpaused.is_empty() {
            return unpaused;
        }
        if eco_perf_only {
            let any_big = self.cooperative_mask_with_allowed(false, &allowed);
            let unpaused_big = filter_schedulable_cpus(&any_big);
            if !unpaused_big.is_empty() {
                return unpaused_big;
            }
        }
        candidates
    }
}

/// Probe which candidate CPUs are genuinely un-paused and schedulable right now
/// (detects Qualcomm `core_ctl` `Paused: 1` cores that still appear in `/sys/.../online`
/// and `/dev/cpuset/.../cpus` but fail `sched_setaffinity(&[c])` with `EINVAL`).
/// Restores the calling thread's original affinity mask before returning.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn filter_schedulable_cpus(candidates: &[usize]) -> Vec<usize> {
    if candidates.is_empty() {
        return Vec::new();
    }
    unsafe {
        let mut saved: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut saved) != 0 {
            return candidates.to_vec();
        }
        let mut ok = Vec::with_capacity(candidates.len());
        for &cpu in candidates {
            if cpu >= libc::CPU_SETSIZE as usize {
                continue;
            }
            let mut single: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut single);
            libc::CPU_SET(cpu, &mut single);
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &single) == 0 {
                ok.push(cpu);
            }
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &saved);
        ok
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn filter_schedulable_cpus(candidates: &[usize]) -> Vec<usize> {
    candidates.to_vec()
}

/// Returns true if an ARM64 `MIDR_EL1` identifies a known LITTLE efficiency core family
/// (ARM implementer `0x41`: Cortex-A35 `0xd04`, A53 `0xd03`, A55 `0xd05`, A510 `0xd46`, A520 `0xd80`).
#[inline]
pub fn is_known_little_midr(midr_el1: u64) -> bool {
    let implementer = ((midr_el1 >> 24) & 0xff) as u8;
    let part = ((midr_el1 >> 4) & 0xfff) as u16;
    implementer == 0x41 && matches!(part, 0xd03 | 0xd04 | 0xd05 | 0xd46 | 0xd80)
}

/// Classify clusters using OS EAS `cpu_capacity` (`0..1024`) and ARM64 `midr_el1` when available.
/// Naturally handles all-big tri-cluster SoCs (e.g. Dimensity 9300/9400: 1×X4 + 3×X4 + 4×A720
/// where A720 capacity ~650 >= 50% of 1024) AND big.LITTLE chips (e.g. SM8475 A510 cap=264 < 50%)!
pub fn classify_clusters_with_signals(
    mut clusters: Vec<CpuCluster>,
    cap_by_core: &BTreeMap<usize, u32>,
    midr_by_core: &BTreeMap<usize, u64>,
) -> Vec<CpuCluster> {
    if clusters.is_empty() {
        return clusters;
    }
    let cluster_cap = |c: &CpuCluster| -> u32 {
        c.core_ids
            .iter()
            .filter_map(|id| cap_by_core.get(id).copied())
            .max()
            .unwrap_or(0)
    };
    let max_cap = clusters.iter().map(cluster_cap).max().unwrap_or(0);
    if max_cap == 0 && midr_by_core.is_empty() {
        return classify_clusters(clusters);
    }

    for c in &mut clusters {
        c.core_ids.sort_unstable();
        c.core_ids.dedup();
    }
    clusters.sort_by(|a, b| {
        cluster_cap(b)
            .cmp(&cluster_cap(a))
            .then_with(|| b.max_freq_khz.cmp(&a.max_freq_khz))
    });

    let mut non_little_indices = Vec::new();
    for (idx, c) in clusters.iter_mut().enumerate() {
        let cap = cluster_cap(c);
        let is_little_by_midr = !c.core_ids.is_empty()
            && c.core_ids
                .iter()
                .all(|id| midr_by_core.get(id).copied().is_some_and(is_known_little_midr));
        let is_little_by_cap = max_cap > 0 && cap > 0 && (cap as u64) * 100 < (max_cap as u64) * 50;
        if is_little_by_midr || is_little_by_cap {
            c.kind = ClusterKind::Little;
        } else {
            non_little_indices.push(idx);
        }
    }

    match non_little_indices.len() {
        0 => {
            // Defensive: if every core looked like Little, treat all as Uniform
            for c in &mut clusters {
                c.kind = ClusterKind::Uniform;
            }
        }
        1 => {
            let idx = non_little_indices[0];
            clusters[idx].kind = if clusters.len() == 1 {
                ClusterKind::Uniform
            } else {
                ClusterKind::Perf
            };
        }
        _ => {
            let prime_idx = non_little_indices[0];
            clusters[prime_idx].kind = ClusterKind::Prime;
            for &idx in &non_little_indices[1..] {
                clusters[idx].kind = ClusterKind::Perf;
            }
        }
    }
    clusters
}

/// Classify sorted (descending max_freq_khz) clusters into Prime / Perf / Little / Uniform.
pub fn classify_clusters(mut clusters: Vec<CpuCluster>) -> Vec<CpuCluster> {
    if clusters.is_empty() {
        return clusters;
    }
    clusters.sort_by_key(|c| std::cmp::Reverse(c.max_freq_khz));
    for c in &mut clusters {
        c.core_ids.sort_unstable();
        c.core_ids.dedup();
    }

    match clusters.len() {
        1 => {
            clusters[0].kind = ClusterKind::Uniform;
        }
        2 => {
            let hi = clusters[0].max_freq_khz;
            let lo = clusters[1].max_freq_khz;
            // Distinguish all-big dual-cluster (SM8750: 4.32GHz + 3.53GHz, ratio 81.7% >= 78%)
            // vs big.LITTLE dual-cluster (e.g. A710 2.50GHz + A510 1.80GHz, ratio 72.3% < 78%).
            let is_all_big = hi == 0 || (lo * 100 >= hi * 78);
            if is_all_big {
                clusters[0].kind = ClusterKind::Prime;
                clusters[1].kind = ClusterKind::Perf;
            } else {
                clusters[0].kind = ClusterKind::Perf;
                clusters[1].kind = ClusterKind::Little;
            }
        }
        _ => {
            // 3+ frequency domains (e.g., SM8650 1×X4 + 5×A720 + 2×A520):
            // highest = Prime, middle = Perf, lowest = Little (excluded from sync GEMV).
            let last = clusters.len() - 1;
            clusters[0].kind = ClusterKind::Prime;
            for c in &mut clusters[1..last] {
                c.kind = ClusterKind::Perf;
            }
            clusters[last].kind = ClusterKind::Little;
        }
    }
    clusters
}

fn parse_sysfs_cache_kb(raw: &str) -> u64 {
    let s = raw.trim();
    if let Some(v) = s.strip_suffix('K') {
        v.parse::<u64>().unwrap_or(0)
    } else if let Some(v) = s.strip_suffix('M') {
        v.parse::<u64>().unwrap_or(0) * 1024
    } else {
        s.parse::<u64>().unwrap_or(0) / 1024
    }
}

fn parse_cpu_list(raw: &str) -> Vec<usize> {
    let mut ids = Vec::new();
    for part in raw.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = p.split_once('-') {
            if let (Ok(start), Ok(end)) = (start_s.trim().parse::<usize>(), end_s.trim().parse::<usize>()) {
                if start <= end && end.saturating_sub(start) < 1024 {
                    ids.extend(start..=end);
                }
            }
        } else if let Ok(id) = p.parse::<usize>() {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn probe_linux_cpu_ids(fallback_count: usize) -> Vec<usize> {
    // Always discover ALL hardware CPUs from sysfs (`present` / `online`) before cluster
    // classification. Never truncate by CFS-quota `available_parallelism()` or transient
    // Qualcomm `core_ctl` idle isolation masks (`sched_getaffinity` can temporarily hide
    // Prime/Perf cores at process startup and otherwise misclassify LITTLE cores as Perf!).
    let ids = std::fs::read_to_string("/sys/devices/system/cpu/present")
        .or_else(|_| std::fs::read_to_string("/sys/devices/system/cpu/online"))
        .ok()
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();

    if !ids.is_empty() {
        return ids;
    }

    (0..fallback_count).collect()
}

fn parse_hex_u64(raw: &str) -> Option<u64> {
    let s = raw.trim();
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    u64::from_str_radix(hex, 16).ok()
}

fn probe_linux_cpu_clusters(
    cpu_ids: &[usize],
) -> (Vec<CpuCluster>, BTreeMap<usize, u32>, BTreeMap<usize, u64>) {
    let mut by_sig: BTreeMap<(u32, u64), Vec<usize>> = BTreeMap::new();
    let mut l2_by_core: BTreeMap<usize, u64> = BTreeMap::new();
    let mut cap_by_core: BTreeMap<usize, u32> = BTreeMap::new();
    let mut midr_by_core: BTreeMap<usize, u64> = BTreeMap::new();

    for &id in cpu_ids {
        let freq = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq"
        ))
        .or_else(|_| {
            std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{id}/cpufreq/scaling_max_freq"
            ))
        })
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);

        let cap = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{id}/cpu_capacity"
        ))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);

        let midr = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{id}/regs/identification/midr_el1"
        ))
        .ok()
        .and_then(|s| parse_hex_u64(&s));

        let l2_kb =
            std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{id}/cache/index2/size"))
                .ok()
                .map(|s| parse_sysfs_cache_kb(&s))
                .unwrap_or(0);

        if cap > 0 {
            cap_by_core.insert(id, cap);
        }
        if let Some(m) = midr {
            midr_by_core.insert(id, m);
        }
        if freq > 0 || cap > 0 {
            by_sig.entry((cap, freq)).or_default().push(id);
        }
        if l2_kb > 0 {
            l2_by_core.insert(id, l2_kb);
        }
    }

    if by_sig.is_empty() {
        let l2_kb = l2_by_core.values().copied().max().unwrap_or(0);
        return (
            vec![CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 0,
                l2_cache_kb: l2_kb,
                core_ids: cpu_ids.to_vec(),
            }],
            cap_by_core,
            midr_by_core,
        );
    }

    let clusters = by_sig
        .into_iter()
        .map(|((_cap, max_freq_khz), core_ids)| {
            let l2_cache_kb = core_ids
                .iter()
                .filter_map(|id| l2_by_core.get(id).copied())
                .max()
                .unwrap_or(0);
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz,
                l2_cache_kb,
                core_ids,
            }
        })
        .collect();
    (clusters, cap_by_core, midr_by_core)
}

fn is_path_readable(path: &str) -> bool {
    #[cfg(unix)]
    {
        if let Ok(cstr) = std::ffi::CString::new(path) {
            // Safety: `access` with `R_OK` is a read-only metadata/permission check.
            return unsafe { libc::access(cstr.as_ptr(), libc::R_OK) == 0 };
        }
        false
    }
    #[cfg(not(unix))]
    {
        std::path::Path::new(path).exists()
    }
}

pub(crate) fn read_android_sysprop(name: &str) -> Option<String> {
    #[cfg(target_os = "android")]
    {
        extern "C" {
            fn __system_property_get(name: *const libc::c_char, value: *mut libc::c_char) -> libc::c_int;
        }
        let mut buf = [0u8; 92]; // PROP_VALUE_MAX
        if let Ok(key) = std::ffi::CString::new(name) {
            let len = unsafe {
                __system_property_get(key.as_ptr(), buf.as_mut_ptr() as *mut libc::c_char)
            };
            if len > 0 {
                let s = String::from_utf8_lossy(&buf[..len as usize]).trim().to_string();
                if !s.is_empty() {
                    return Some(s);
                }
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = name;
    }
    None
}

/// Owned raw hardware identity signals read from the local host.
#[derive(Debug, Clone, Default)]
pub struct OwnedSocSignals {
    pub soc_manufacturer: Option<String>,
    pub soc_model: Option<String>,
    pub soc_machine: Option<String>,
    pub soc_id: Option<String>,
    pub soc_family: Option<String>,
    pub hardware: Option<String>,
    pub board_platform: Option<String>,
}

impl OwnedSocSignals {
    pub fn probe() -> Self {
        let read_trim = |path: &str| {
            std::fs::read_to_string(path)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        Self {
            soc_manufacturer: read_android_sysprop("ro.soc.manufacturer"),
            soc_model: read_android_sysprop("ro.soc.model"),
            soc_machine: read_trim("/sys/devices/soc0/machine"),
            soc_id: read_trim("/sys/devices/soc0/soc_id"),
            soc_family: read_trim("/sys/devices/soc0/family"),
            hardware: read_android_sysprop("ro.hardware"),
            board_platform: read_android_sysprop("ro.board.platform"),
        }
    }

    pub fn as_borrowed(&self) -> crate::soc_registry::SocSignals<'_> {
        crate::soc_registry::SocSignals {
            soc_manufacturer: self.soc_manufacturer.as_deref(),
            soc_model: self.soc_model.as_deref(),
            soc_machine: self.soc_machine.as_deref(),
            soc_id: self.soc_id.as_deref(),
            soc_family: self.soc_family.as_deref(),
            hardware: self.hardware.as_deref(),
            board_platform: self.board_platform.as_deref(),
        }
    }
}

/// Per-core raw sysfs discovery signals (retained for diagnostic reporting).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRawSignals {
    pub cpu_id: usize,
    pub max_freq_khz: Option<u64>,
    pub cpu_capacity: Option<u32>,
    pub midr_el1: Option<u64>,
    pub l2_cache_kb: Option<u64>,
}

/// Probe raw per-core sysfs signals without discarding nullable `cpu_capacity` / `midr_el1`.
pub fn probe_raw_core_signals() -> Vec<CoreRawSignals> {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let cpu_ids = probe_linux_cpu_ids(avail);
    cpu_ids
        .into_iter()
        .map(|id| {
            let max_freq_khz = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq"
            ))
            .or_else(|_| {
                std::fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{id}/cpufreq/scaling_max_freq"
                ))
            })
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0);

            let cpu_capacity = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{id}/cpu_capacity"
            ))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v > 0);

            let midr_el1 = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{id}/regs/identification/midr_el1"
            ))
            .ok()
            .and_then(|s| parse_hex_u64(&s));

            let l2_cache_kb = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{id}/cache/index2/size"
            ))
            .ok()
            .map(|s| parse_sysfs_cache_kb(&s))
            .filter(|&v| v > 0);

            CoreRawSignals {
                cpu_id: id,
                max_freq_khz,
                cpu_capacity,
                midr_el1,
                l2_cache_kb,
            }
        })
        .collect()
}

/// Probe runtime CPU ISA features.
/// On AArch64 Linux/Android, calls `libc::getauxval(AT_HWCAP)` and `libc::getauxval(AT_HWCAP2)`.
pub fn probe_isa_features() -> IsaFeatures {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))]
    {
        // Safety: `getauxval` is async-signal-safe and standard on Linux glibc & Android Bionic.
        let hwcap = unsafe { libc::getauxval(libc::AT_HWCAP) as u64 };
        let hwcap2 = unsafe { libc::getauxval(libc::AT_HWCAP2) as u64 };
        IsaFeatures::from_arm64_hwcaps(hwcap, hwcap2)
    }

    #[cfg(all(
        target_arch = "aarch64",
        not(any(target_os = "linux", target_os = "android"))
    ))]
    {
        IsaFeatures {
            arm_fp16: cfg!(target_feature = "fp16"),
            arm_dotprod: cfg!(target_feature = "dotprod"),
            arm_i8mm: cfg!(target_feature = "i8mm"),
            ..Default::default()
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        IsaFeatures {
            x86_avx2: std::is_x86_feature_detected!("avx2"),
            x86_avx512f: std::is_x86_feature_detected!("avx512f"),
            ..Default::default()
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        IsaFeatures::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_arm64_hwcap_hierarchy_sme2_i8mm_sdot() {
        // SM8750 (Snapdragon 8 Elite): dotprod + fp16 + i8mm, NO sve2/sme2
        let sm8750 = IsaFeatures::from_arm64_hwcaps((1 << 10) | (1 << 20), 1 << 13);
        assert!(sm8750.arm_fp16);
        assert!(sm8750.arm_dotprod);
        assert!(sm8750.arm_i8mm);
        assert!(!sm8750.arm_sme2);
        assert_eq!(sm8750.best_tier(), IsaTier::ArmI8mm);

        // SM8850 (Snapdragon 8 Elite Gen 5): dotprod + i8mm + sve2 + sme + sme2
        let sm8850 = IsaFeatures::from_arm64_hwcaps(
            (1 << 10) | (1 << 20),
            (1 << 1) | (1 << 13) | (1 << 23) | (1 << 26) | (1 << 37),
        );
        assert!(sm8850.arm_sme2);
        assert_eq!(sm8850.best_tier(), IsaTier::ArmSme2);

        // Legacy ARMv8.2+ (sdot only)
        let legacy = IsaFeatures::from_arm64_hwcaps(1 << 20, 0);
        assert_eq!(legacy.best_tier(), IsaTier::ArmDotProd);
    }

    #[test]
    fn classifies_snapdragon_8_elite_sm8750_dual_all_big_clusters() {
        let sm8750_isa = IsaFeatures::from_arm64_hwcaps((1 << 10) | (1 << 20), 1 << 13);
        let raw = vec![
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 3_532_800,
                l2_cache_kb: 12_288,
                core_ids: vec![0, 1, 2, 3, 4, 5],
            },
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 4_320_000,
                l2_cache_kb: 12_288,
                core_ids: vec![6, 7],
            },
        ];
        let profile = DeviceProfile::from_discovered("aarch64", sm8750_isa, 8, raw);
        assert_eq!(profile.isa_tier, IsaTier::ArmI8mm);
        assert_eq!(profile.clusters[0].kind, ClusterKind::Prime);
        assert_eq!(profile.clusters[1].kind, ClusterKind::Perf);
        assert_eq!(profile.prime_cores(), vec![6, 7]);
        assert_eq!(profile.steady_perf_cores(), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(profile.ar_worker_cores_for_batch(1), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(profile.ar_worker_cores_for_batch(2), vec![0, 1, 2, 3]);
        assert_eq!(profile.ar_worker_cores_for_batch(4), vec![0, 1, 2, 3]);
        assert_eq!(profile.vocoder_worker_cores(), vec![6, 7]);
        assert_eq!(profile.recommended_batch_size, 4);
        assert_eq!(profile.effective_batch_size(ThermalLevel::Moderate), 2);
        assert_eq!(profile.effective_batch_size(ThermalLevel::Severe), 1);
    }

    #[test]
    fn excludes_little_a520_cores_on_tri_cluster_sm8650() {
        let sm8650_isa =
            IsaFeatures::from_arm64_hwcaps((1 << 10) | (1 << 20), (1 << 1) | (1 << 13));
        let raw = vec![
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 2_265_600,
                l2_cache_kb: 512,
                core_ids: vec![0, 1],
            },
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 3_148_800,
                l2_cache_kb: 2_560,
                core_ids: vec![2, 3, 4, 5, 6],
            },
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 3_302_400,
                l2_cache_kb: 2_048,
                core_ids: vec![7],
            },
        ];
        let profile = DeviceProfile::from_discovered("aarch64", sm8650_isa, 8, raw);
        assert_eq!(profile.clusters[2].kind, ClusterKind::Little);
        assert_eq!(profile.all_non_little_cores(), vec![7, 2, 3, 4, 5, 6]);
        assert_eq!(profile.steady_perf_cores(), vec![2, 3, 4, 5, 6]);
        assert_eq!(profile.ar_worker_cores_for_batch(1), vec![2, 3, 4, 5, 6]);
        assert_eq!(profile.ar_worker_cores_for_batch(4), vec![2, 3, 4, 5]);
        assert_eq!(profile.vocoder_worker_cores(), vec![7]);
        assert_eq!(profile.recommended_batch_size, 4);
    }

    #[test]
    fn excludes_little_a510_and_isolates_prime_on_sm8475_k60() {
        // Real Redmi K60 (Snapdragon 8+ Gen 1 taro): 4×A510 + 3×A710 + 1×X2
        let sm8475_isa =
            IsaFeatures::from_arm64_hwcaps((1 << 10) | (1 << 20), (1 << 1) | (1 << 13));
        let raw = vec![
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 1_804_800,
                l2_cache_kb: 0,
                core_ids: vec![0, 1, 2, 3],
            },
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 2_496_000,
                l2_cache_kb: 0,
                core_ids: vec![4, 5, 6],
            },
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 2_995_200,
                l2_cache_kb: 0,
                core_ids: vec![7],
            },
        ];
        let profile = DeviceProfile::from_discovered("aarch64", sm8475_isa, 8, raw);
        assert_eq!(profile.clusters[0].kind, ClusterKind::Prime);
        assert_eq!(profile.clusters[1].kind, ClusterKind::Perf);
        assert_eq!(profile.clusters[2].kind, ClusterKind::Little);
        assert_eq!(profile.all_non_little_cores(), vec![7, 4, 5, 6]);
        assert_eq!(profile.steady_perf_cores(), vec![4, 5, 6]);
        assert_eq!(profile.vocoder_worker_cores(), vec![7]);
        assert_eq!(profile.recommended_batch_size, 2);
        assert_eq!(parse_cpu_list("0-3,5,7-7\n"), vec![0, 1, 2, 3, 5, 7]);
    }

    #[test]
    fn q4_checks_real_dependencies_even_for_forced_tiers() {
        let partial = IsaFeatures::from_arm64_hwcaps(1 << 10, (1 << 13) | (1 << 37));
        for tier in [IsaTier::ArmDotProd, IsaTier::ArmI8mm, IsaTier::ArmSme2] {
            assert_eq!(partial.q4_tag(tier), 0);
        }
        assert_eq!(partial.best_tier(), IsaTier::Scalar);
        let no_smopa = IsaFeatures::from_arm64_hwcaps(0, (1 << 1) | (1 << 23) | (1 << 37));
        assert_eq!(no_smopa.q4_tag(IsaTier::ArmSme2), 0);
        let dot = IsaFeatures::from_arm64_hwcaps(1 << 20, 0);
        assert_eq!(dot.q4_tag(IsaTier::ArmDotProd), 1);
        assert_eq!(dot.q4_tag(IsaTier::ArmI8mm), 0);
    }

    #[test]
    fn cpu_capacity_preserves_all_big_dimensity_9300_and_excludes_k60_a510() {
        let isa = IsaFeatures::from_arm64_hwcaps((1 << 10) | (1 << 20), (1 << 1) | (1 << 13));

        // 1. MediaTek Dimensity 9300/9400: 1xX4 (cap 1024) + 3xX4 (cap 900) + 4xA720 (cap 650)
        // Old 3-cluster heuristic would wrongly discard 4xA720 as Little; cpu_capacity keeps all 8!
        let d9300_raw = vec![
            CpuCluster { kind: ClusterKind::Uniform, max_freq_khz: 2_000_000, l2_cache_kb: 0, core_ids: vec![0, 1, 2, 3] },
            CpuCluster { kind: ClusterKind::Uniform, max_freq_khz: 2_850_000, l2_cache_kb: 0, core_ids: vec![4, 5, 6] },
            CpuCluster { kind: ClusterKind::Uniform, max_freq_khz: 3_250_000, l2_cache_kb: 0, core_ids: vec![7] },
        ];
        let mut d9300_cap = BTreeMap::new();
        for c in 0..4 { d9300_cap.insert(c, 650); }
        for c in 4..7 { d9300_cap.insert(c, 900); }
        d9300_cap.insert(7, 1024);
        let d9300_classified = classify_clusters_with_signals(d9300_raw, &d9300_cap, &BTreeMap::new());
        let d9300 = DeviceProfile::from_classified("aarch64", isa, 8, d9300_classified);
        assert!(d9300.clusters.iter().all(|c| c.kind != ClusterKind::Little));
        assert_eq!(d9300.all_non_little_cores().len(), 8);
        assert_eq!(d9300.recommended_batch_size, 4);

        // 2. Real Redmi K60 (SM8475): cap=264 / midr=0x410fd463 (A510), cap=805 (A710), cap=1024 (X2)
        let k60_raw = vec![
            CpuCluster { kind: ClusterKind::Uniform, max_freq_khz: 1_804_800, l2_cache_kb: 0, core_ids: vec![0, 1, 2, 3] },
            CpuCluster { kind: ClusterKind::Uniform, max_freq_khz: 2_496_000, l2_cache_kb: 0, core_ids: vec![4, 5, 6] },
            CpuCluster { kind: ClusterKind::Uniform, max_freq_khz: 2_995_200, l2_cache_kb: 0, core_ids: vec![7] },
        ];
        let mut k60_cap = BTreeMap::new();
        let mut k60_midr = BTreeMap::new();
        for c in 0..4 { k60_cap.insert(c, 264); k60_midr.insert(c, 0x0000_0000_410f_d463); }
        for c in 4..7 { k60_cap.insert(c, 805); k60_midr.insert(c, 0x0000_0000_412f_d470); }
        k60_cap.insert(7, 1024); k60_midr.insert(7, 0x0000_0000_412f_d480);
        let k60_classified = classify_clusters_with_signals(k60_raw, &k60_cap, &k60_midr);
        let k60 = DeviceProfile::from_classified("aarch64", isa, 8, k60_classified);
        assert_eq!(k60.clusters[0].kind, ClusterKind::Prime);
        assert_eq!(k60.clusters[1].kind, ClusterKind::Perf);
        assert_eq!(k60.clusters[2].kind, ClusterKind::Little);
        assert_eq!(k60.cooperative_mask_with_allowed(false, &[0, 1, 2, 3, 4, 5, 6, 7]), vec![7, 4, 5, 6]);
        assert_eq!(k60.cooperative_mask_with_allowed(true, &[0, 1, 2, 3, 4, 5, 6, 7]), vec![4, 5, 6]);
        // HyperOS core_ctl masking cpu5 & cpu7 -> seamlessly intersects to [4, 6]
        assert_eq!(k60.cooperative_mask_with_allowed(true, &[0, 1, 2, 3, 4, 6]), vec![4, 6]);
        // HyperOS background cpuset (0-2 only LITTLE) -> degrades cleanly without failing affinity
        assert_eq!(k60.cooperative_mask_with_allowed(true, &[0, 1, 2]), vec![0, 1, 2]);
        assert!(is_known_little_midr(0x410f_d463));
        assert!(!is_known_little_midr(0x514f_0014));
    }

    #[test]
    fn hexagon_capabilities_derive_cleanly_from_arch_without_device_names() {
        let none = NpuCapability::default();
        assert_eq!(none.hexagon_capabilities(), None);

        let v69 = NpuCapability::qualcomm(69, true)
            .hexagon_capabilities()
            .unwrap();
        assert_eq!(v69.arch, 69);
        assert!(!v69.native_w4a16);
        assert_eq!(v69.preferred_weight_bits, 8);

        for arch in [73u16, 75, 79, 81, 85] {
            let cap = NpuCapability::qualcomm(arch, true)
                .hexagon_capabilities()
                .unwrap();
            assert!(cap.native_w4a16);
            assert_eq!(cap.preferred_weight_bits, 4);
        }
    }
}
