//! Compile-time generated SoC registry & fail-closed identity/authorization resolver.
//!
//! Single source of truth: `crates/voice-hal/soc_registry.toml` (validated and lowered into
//! `OUT_DIR/soc_registry_gen.rs` by `build.rs` with zero runtime parsing overhead).
//!
//! Security & fail-closed invariants:
//! 1. **Identity vs Authorization separation**: recognizing a chip in `Bellbird-Detect` does NOT
//!    automatically authorize NPU offload (`detect_only` entries always resolve to `Denied`).
//! 2. **Token-boundary matching**: `"SM8750"` matches `"SM8750-AB"` or `"QTI SM8750"`, never
//!    `"XSM87500"`; matching multiple distinct `soc.id` values in one field is a `Conflict`.
//! 3. **Canonical `soc.id` cross-signal comparison**: comparing canonical `soc.id` (never collapsed
//!    `target_tag`) prevents e.g. `SM8635 (detect_only, v73)` + `soc_id 519 (SM8550, compat, v73)`
//!    from silently agreeing.
//! 4. **Vendor-constrained numeric `soc_id`**: without positive Qualcomm vendor evidence, numeric
//!    `soc_id` is reported as `NumericCandidateOnly` and never authorizes Qualcomm NPU.

/// Verification / rollout tier for a registered SoC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocSupportStatus {
    /// End-to-end verified on real silicon (e.g. Xiaomi 15 SM8750, Redmi K60 SM8475).
    Verified,
    /// Preserved Snapdragon 8-series compatibility entry; elevate after real-device report.
    Compat,
    /// Recognized for reporting in `Bellbird-Detect` / `probe-device`, locked to CPU at runtime.
    DetectOnly,
}

impl SocSupportStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Compat => "compat",
            Self::DetectOnly => "detect_only",
        }
    }

    pub const fn authorizes_runtime(self) -> bool {
        matches!(self, Self::Verified | Self::Compat)
    }
}

/// Declarative Qualcomm Hexagon HTP architecture capability bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HexagonArchSpec {
    pub arch: u16,
    pub target_tag: &'static str,
    pub default_qnn_soc_model: u32,
    pub native_w4a16: bool,
    pub preferred_weight_bits: u8,
    pub example_socs: &'static str,
}

/// Declarative SoC identity entry generated from `soc_registry.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SocEntry {
    pub id: &'static str,
    pub vendor: &'static str,
    pub marketing_name: &'static str,
    pub model_tokens: &'static [&'static str],
    pub soc_ids: &'static [u32],
    pub qnn_soc_model: u32,
    pub backend: &'static str,
    pub target_tag: &'static str,
    pub hexagon_arch: u16,
    pub status: SocSupportStatus,
}

include!(concat!(env!("OUT_DIR"), "/soc_registry_gen.rs"));

/// Raw hardware identity signals collected from Android system properties and `/sys/devices/soc0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SocSignals<'a> {
    pub soc_manufacturer: Option<&'a str>,
    pub soc_model: Option<&'a str>,
    pub soc_machine: Option<&'a str>,
    pub soc_id: Option<&'a str>,
    pub soc_family: Option<&'a str>,
    pub hardware: Option<&'a str>,
    pub board_platform: Option<&'a str>,
}

/// Result of resolving hardware signals against `soc_registry.toml` (pure identity, no policy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocIdentityResolution {
    /// All present signals agree on a single registered SoC.
    Matched(&'static SocEntry),
    /// Only numeric `soc_id` matched a Qualcomm entry, with no positive Qualcomm vendor evidence.
    NumericCandidateOnly(&'static SocEntry),
    /// Conflicting signals (within a single field, across fields, or vendor mismatch).
    Conflict { reason: &'static str },
    /// Positive evidence of a known non-Qualcomm vendor with no registered entry.
    KnownNonQualcomm { vendor: &'static str },
    /// No recognizable signals present (missing / restricted / unclassified).
    Unknown,
}

/// Explicit runtime authorization policy derived from [`SocIdentityResolution`].
/// Eliminates the ambiguity of `Option::None` between denial and non-Qualcomm self-probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccelAuthPolicy {
    /// Accelerator offload is explicitly denied; stay on `CpuOnly`.
    Denied { reason: &'static str },
    /// Authoritative HAL target: only the matching backend + exact `target_tag` may activate.
    Authoritative {
        soc_id: &'static str,
        backend_id: &'static str,
        target_tag: &'static str,
        hexagon_arch: u16,
        native_w4a16: bool,
    },
    /// Independent non-Qualcomm device: QNN is skipped before `dlopen`, while non-QNN backends
    /// (e.g. LiteRT / Vulkan) may self-probe and report a valid non-empty target tag.
    AllowSelfProbe { vendor: &'static str },
}

impl AccelAuthPolicy {
    /// Shared single-source-of-truth authorization gate used BOTH before `dlopen` during
    /// candidate discovery and during final `ExecutionProfile` selection.
    ///
    /// - `Denied`: rejects every backend before `dlopen`.
    /// - `Authoritative`: authorizes ONLY the single HAL-authorized `backend_id` (and exact
    ///   `target_tag` once probed); any other backend is rejected before `dlopen`.
    /// - `AllowSelfProbe`: rejects `qnn` before `dlopen` while allowing non-QNN backends to
    ///   self-probe (`Ok(None)`).
    pub fn authorize_backend(
        self,
        backend_id: &str,
        fast_rpc_accessible: bool,
        reported_target_tag: Option<&str>,
    ) -> Result<Option<&'static str>, &'static str> {
        match self {
            Self::Denied { reason } => Err(reason),
            Self::Authoritative {
                backend_id: auth_backend,
                target_tag: auth_tag,
                ..
            } => {
                if backend_id != auth_backend {
                    return Err("backend_not_authorized");
                }
                if backend_id == "qnn" && !fast_rpc_accessible {
                    return Err("fast_rpc_inaccessible");
                }
                if let Some(tag) = reported_target_tag {
                    if tag != auth_tag {
                        return Err("target_conflict");
                    }
                }
                Ok(Some(auth_tag))
            }
            Self::AllowSelfProbe { .. } => {
                if backend_id == "qnn" {
                    return Err("qnn_requires_hal_auth");
                }
                Ok(None)
            }
        }
    }
}

/// Look up a `HexagonArchSpec` by numeric Hexagon generation (e.g. `69`, `73`, `75`, `79`, `81`).
pub fn find_hexagon_arch(arch: u16) -> Option<&'static HexagonArchSpec> {
    HEXAGON_ARCH_SPECS.iter().find(|spec| spec.arch == arch)
}

/// Case-insensitive ASCII token-boundary match.
///
/// Matches `token` inside `raw` only when neither adjacent character is ASCII alphanumeric,
/// so `"SM8750"` matches `"SM8750-AB"` and `"QTI SM8750"` while rejecting `"XSM87500"`.
pub fn matches_model_token(raw: &str, token: &str) -> bool {
    if raw.is_empty() || token.is_empty() {
        return false;
    }
    let hay = raw.as_bytes();
    let needle = token.as_bytes();
    if needle.len() > hay.len() {
        return false;
    }
    for start in 0..=(hay.len() - needle.len()) {
        let eq = hay[start..start + needle.len()]
            .iter()
            .zip(needle.iter())
            .all(|(&a, &b)| a.eq_ignore_ascii_case(&b));
        if !eq {
            continue;
        }
        let left_ok = start == 0 || !hay[start - 1].is_ascii_alphanumeric();
        let end = start + needle.len();
        let right_ok = end == hay.len() || !hay[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenFieldMatch {
    None,
    One(&'static SocEntry),
    Ambiguous,
}

fn match_model_field(raw: &str) -> TokenFieldMatch {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return TokenFieldMatch::None;
    }
    let mut matched: Option<&'static SocEntry> = None;
    for entry in SOC_REGISTRY_ENTRIES {
        if entry
            .model_tokens
            .iter()
            .any(|tok| matches_model_token(trimmed, tok))
        {
            if let Some(prev) = matched {
                if prev.id != entry.id {
                    return TokenFieldMatch::Ambiguous;
                }
            } else {
                matched = Some(entry);
            }
        }
    }
    match matched {
        Some(e) => TokenFieldMatch::One(e),
        None => TokenFieldMatch::None,
    }
}

fn match_vendor_soc_id(vendor: &str, raw: &str) -> Option<&'static SocEntry> {
    let id = raw.trim().parse::<u32>().ok()?;
    if id == 0 {
        return None;
    }
    SOC_REGISTRY_ENTRIES
        .iter()
        .find(|entry| entry.vendor == vendor && entry.soc_ids.contains(&id))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VendorEvidence {
    Qualcomm,
    NonQualcomm(&'static str),
    Unknown,
    Conflict,
}

fn has_word_prefix_token(raw: &str, prefix: &str) -> bool {
    raw.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .any(|w| {
            w.len() > prefix.len()
                && w[..prefix.len()].eq_ignore_ascii_case(prefix)
                && w.as_bytes()[prefix.len()].is_ascii_digit()
        })
}

fn classify_vendor_string(raw: &str) -> Option<VendorEvidence> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut matched: Option<VendorEvidence> = None;
    let mut record = |ev: VendorEvidence| -> bool {
        if let Some(prev) = matched {
            if prev != ev {
                matched = Some(VendorEvidence::Conflict);
                return false;
            }
        } else {
            matched = Some(ev);
        }
        true
    };

    let checks: [(bool, VendorEvidence); 7] = [
        (
            matches_model_token(trimmed, "QCOM")
                || matches_model_token(trimmed, "QTI")
                || matches_model_token(trimmed, "QUALCOMM")
                || matches_model_token(trimmed, "SNAPDRAGON"),
            VendorEvidence::Qualcomm,
        ),
        (
            matches_model_token(trimmed, "MEDIATEK")
                || matches_model_token(trimmed, "MTK")
                || matches_model_token(trimmed, "DIMENSITY")
                || has_word_prefix_token(trimmed, "MT6")
                || has_word_prefix_token(trimmed, "MT8"),
            VendorEvidence::NonQualcomm("mediatek"),
        ),
        (
            matches_model_token(trimmed, "SAMSUNG")
                || matches_model_token(trimmed, "EXYNOS")
                || has_word_prefix_token(trimmed, "S5E"),
            VendorEvidence::NonQualcomm("samsung"),
        ),
        (
            matches_model_token(trimmed, "GOOGLE")
                || matches_model_token(trimmed, "TENSOR")
                || matches_model_token(trimmed, "GS101")
                || matches_model_token(trimmed, "GS201")
                || matches_model_token(trimmed, "ZUMA"),
            VendorEvidence::NonQualcomm("google"),
        ),
        (
            matches_model_token(trimmed, "HISILICON") || matches_model_token(trimmed, "KIRIN"),
            VendorEvidence::NonQualcomm("hisilicon"),
        ),
        (
            matches_model_token(trimmed, "UNISOC")
                || matches_model_token(trimmed, "SPREADTRUM")
                || has_word_prefix_token(trimmed, "UMS"),
            VendorEvidence::NonQualcomm("unisoc"),
        ),
        (
            matches_model_token(trimmed, "ROCKCHIP") || has_word_prefix_token(trimmed, "RK35"),
            VendorEvidence::NonQualcomm("rockchip"),
        ),
    ];

    for (hit, ev) in checks {
        if hit && !record(ev) {
            return matched;
        }
    }

    matched
}

fn infer_vendor_evidence(signals: &SocSignals<'_>) -> VendorEvidence {
    let mut resolved: Option<VendorEvidence> = None;
    for field in [
        signals.soc_manufacturer,
        signals.soc_family,
        signals.hardware,
        signals.board_platform,
        signals.soc_model,
        signals.soc_machine,
    ]
    .into_iter()
    .flatten()
    {
        let Some(ev) = classify_vendor_string(field) else {
            continue;
        };
        if ev == VendorEvidence::Conflict {
            return VendorEvidence::Conflict;
        }
        if let Some(prev) = resolved {
            if prev != ev {
                return VendorEvidence::Conflict;
            }
        } else {
            resolved = Some(ev);
        }
    }
    resolved.unwrap_or(VendorEvidence::Unknown)
}

/// Resolve SoC identity from raw hardware signals with strict canonical-ID conflict detection.
pub fn resolve_soc_identity(signals: &SocSignals<'_>) -> SocIdentityResolution {
    let vendor_ev = infer_vendor_evidence(signals);
    if vendor_ev == VendorEvidence::Conflict {
        return SocIdentityResolution::Conflict {
            reason: "vendor_signal_conflict",
        };
    }

    let mut token_match: Option<&'static SocEntry> = None;
    for field in [signals.soc_model, signals.soc_machine].into_iter().flatten() {
        match match_model_field(field) {
            TokenFieldMatch::None => {}
            TokenFieldMatch::Ambiguous => {
                return SocIdentityResolution::Conflict {
                    reason: "ambiguous_model_field",
                };
            }
            TokenFieldMatch::One(entry) => {
                if let Some(prev) = token_match {
                    if prev.id != entry.id {
                        return SocIdentityResolution::Conflict {
                            reason: "soc_model_machine_conflict",
                        };
                    }
                } else {
                    token_match = Some(entry);
                }
            }
        }
    }

    // Check vendor consistency between explicit vendor signals and token match.
    if let Some(entry) = token_match {
        match vendor_ev {
            VendorEvidence::NonQualcomm(v) if entry.vendor != v => {
                return SocIdentityResolution::Conflict {
                    reason: "soc_vendor_mismatch",
                };
            }
            VendorEvidence::Qualcomm if entry.vendor != "qualcomm" => {
                return SocIdentityResolution::Conflict {
                    reason: "soc_vendor_mismatch",
                };
            }
            _ => {}
        }
    }

    let has_positive_qcom_vendor =
        vendor_ev == VendorEvidence::Qualcomm || token_match.is_some_and(|e| e.vendor == "qualcomm");
    let is_known_non_qcom = matches!(vendor_ev, VendorEvidence::NonQualcomm(_));

    // Only interpret `/sys/devices/soc0/soc_id` against the Qualcomm table when not contradicted
    // by a known non-Qualcomm vendor.
    let qcom_id_match = if !is_known_non_qcom {
        signals
            .soc_id
            .and_then(|raw| match_vendor_soc_id("qualcomm", raw))
    } else {
        None
    };

    match (token_match, qcom_id_match) {
        (Some(tok_entry), Some(id_entry)) => {
            if tok_entry.id != id_entry.id {
                return SocIdentityResolution::Conflict {
                    reason: "soc_id_model_conflict",
                };
            }
            SocIdentityResolution::Matched(tok_entry)
        }
        (Some(tok_entry), None) => SocIdentityResolution::Matched(tok_entry),
        (None, Some(id_entry)) => {
            if has_positive_qcom_vendor {
                SocIdentityResolution::Matched(id_entry)
            } else {
                SocIdentityResolution::NumericCandidateOnly(id_entry)
            }
        }
        (None, None) => match vendor_ev {
            VendorEvidence::NonQualcomm(vendor) => {
                SocIdentityResolution::KnownNonQualcomm { vendor }
            }
            VendorEvidence::Qualcomm | VendorEvidence::Unknown => SocIdentityResolution::Unknown,
            VendorEvidence::Conflict => SocIdentityResolution::Conflict {
                reason: "vendor_signal_conflict",
            },
        },
    }
}

/// Derive explicit runtime authorization policy from a resolved SoC identity.
///
/// Rules:
/// - Any `detect_only` entry (regardless of vendor) immediately resolves to `Denied`.
/// - Any conflict, numeric-only candidate without vendor proof, or unclassified device resolves
///   to `Denied`.
/// - Only `Verified` / `Compat` entries authorize an `Authoritative` target.
/// - Only positively identified non-Qualcomm devices receive `AllowSelfProbe` (non-QNN only).
pub fn authorize_accel(resolution: &SocIdentityResolution) -> AccelAuthPolicy {
    match *resolution {
        SocIdentityResolution::Matched(entry) => {
            if !entry.status.authorizes_runtime() {
                return AccelAuthPolicy::Denied {
                    reason: "soc_detect_only",
                };
            }
            let native_w4a16 = if entry.backend == "qnn" {
                find_hexagon_arch(entry.hexagon_arch)
                    .map(|spec| spec.native_w4a16)
                    .unwrap_or(false)
            } else {
                false
            };
            AccelAuthPolicy::Authoritative {
                soc_id: entry.id,
                backend_id: entry.backend,
                target_tag: entry.target_tag,
                hexagon_arch: entry.hexagon_arch,
                native_w4a16,
            }
        }
        SocIdentityResolution::NumericCandidateOnly(_) => AccelAuthPolicy::Denied {
            reason: "missing_qualcomm_vendor_evidence",
        },
        SocIdentityResolution::Conflict { reason } => AccelAuthPolicy::Denied { reason },
        SocIdentityResolution::KnownNonQualcomm { vendor } => {
            AccelAuthPolicy::AllowSelfProbe { vendor }
        }
        SocIdentityResolution::Unknown => AccelAuthPolicy::Denied {
            reason: "unclassified_soc",
        },
    }
}

/// Convenience helper for token-matching a single Qualcomm model string (returns `Some(arch)` ONLY
/// if the entry is Qualcomm and authorizes runtime offload; `detect_only` returns `None`).
pub fn parse_authorized_qualcomm_model(raw: &str) -> Option<u16> {
    let TokenFieldMatch::One(entry) = match_model_field(raw) else {
        return None;
    };
    if entry.vendor == "qualcomm" && entry.status.authorizes_runtime() {
        Some(entry.hexagon_arch)
    } else {
        None
    }
}

/// Convenience helper for parsing a Qualcomm numeric `soc_id` (returns `Some(arch)` ONLY if the
/// entry is Qualcomm and authorizes runtime offload).
pub fn parse_authorized_qualcomm_soc_id(raw: &str) -> Option<u16> {
    let entry = match_vendor_soc_id("qualcomm", raw)?;
    if entry.status.authorizes_runtime() {
        Some(entry.hexagon_arch)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_boundary_rejects_substring_collisions_and_accepts_suffixes() {
        assert!(matches_model_token("SM8750", "SM8750"));
        assert!(matches_model_token("SM8650-AB", "SM8650"));
        assert!(matches_model_token("Qualcomm Technologies, Inc. SM8750", "SM8750"));
        assert!(!matches_model_token("XSM87500", "SM8750"));
        assert!(!matches_model_token("SM87500", "SM8750"));
        assert!(!matches_model_token("ASM8750", "SM8750"));
    }

    #[test]
    fn single_field_multiple_socs_is_conflict() {
        let res = resolve_soc_identity(&SocSignals {
            soc_model: Some("SM8650 / SM8750"),
            ..Default::default()
        });
        assert_eq!(
            res,
            SocIdentityResolution::Conflict {
                reason: "ambiguous_model_field"
            }
        );
        assert!(matches!(
            authorize_accel(&res),
            AccelAuthPolicy::Denied {
                reason: "ambiguous_model_field"
            }
        ));
    }

    #[test]
    fn same_target_tag_mixed_status_is_still_conflict() {
        // SM8635 (detect_only, qnn:v73) vs soc_id 519 (SM8550, compat, qnn:v73):
        // Both share target_tag "qnn:v73", yet canonical soc.id differs -> MUST conflict!
        let res = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("Qualcomm"),
            soc_model: Some("SM8635"),
            soc_id: Some("519"),
            ..Default::default()
        });
        assert_eq!(
            res,
            SocIdentityResolution::Conflict {
                reason: "soc_id_model_conflict"
            }
        );
        assert_eq!(
            authorize_accel(&res),
            AccelAuthPolicy::Denied {
                reason: "soc_id_model_conflict"
            }
        );

        // Order invariance: machine vs model swapped produces conflict either way.
        let swapped = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("Qualcomm"),
            soc_model: Some("SM8550"),
            soc_machine: Some("SM8635"),
            ..Default::default()
        });
        assert_eq!(
            swapped,
            SocIdentityResolution::Conflict {
                reason: "soc_model_machine_conflict"
            }
        );
    }

    #[test]
    fn xiaomi_18_matches_v85_without_aliasing_other_snapdragon_targets() {
        let signals = SocSignals {
            soc_manufacturer: Some("QTI"),
            soc_model: Some("SM8950"),
            soc_machine: Some("PEBBLE"),
            soc_id: Some("735"),
            board_platform: Some("art"),
            ..Default::default()
        };
        let resolution = resolve_soc_identity(&signals);
        let SocIdentityResolution::Matched(soc) = resolution else {
            panic!("expected Xiaomi 18, got {resolution:?}");
        };
        assert_eq!(soc.id, "sm8950");
        assert_eq!(soc.hexagon_arch, 85);
        assert_eq!(soc.target_tag, "qnn:v85");
        assert_eq!(soc.qnn_soc_model, 113);
        assert_eq!(soc.status, SocSupportStatus::Verified);
        assert_eq!(parse_authorized_qualcomm_model("SM8950"), Some(85));
        assert_eq!(
            authorize_accel(&resolution),
            AccelAuthPolicy::Authoritative {
                soc_id: "sm8950",
                backend_id: "qnn",
                target_tag: "qnn:v85",
                hexagon_arch: 85,
                native_w4a16: true,
            }
        );
        assert!(matches!(
            resolve_soc_identity(&SocSignals {
                soc_id: Some("660"),
                ..signals
            }),
            SocIdentityResolution::Conflict { .. }
        ));
        assert!(matches!(
            resolve_soc_identity(&SocSignals {
                soc_id: Some("735"),
                ..Default::default()
            }),
            SocIdentityResolution::NumericCandidateOnly(_)
        ));
        assert_eq!(parse_authorized_qualcomm_model("SM8975"), None);
    }

    #[test]
    fn detect_only_soc_identifies_cleanly_but_denies_runtime_auth() {
        let res = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("Qualcomm"),
            soc_model: Some("SM8635"),
            ..Default::default()
        });
        match res {
            SocIdentityResolution::Matched(e) => {
                assert_eq!(e.id, "sm8635");
                assert_eq!(e.status, SocSupportStatus::DetectOnly);
                assert_eq!(e.target_tag, "qnn:v73");
            }
            other => panic!("expected Matched(sm8635), got {other:?}"),
        }
        assert_eq!(
            authorize_accel(&res),
            AccelAuthPolicy::Denied {
                reason: "soc_detect_only"
            }
        );
    }

    #[test]
    fn numeric_only_soc_id_without_vendor_proof_is_candidate_only_and_denied() {
        let res = resolve_soc_identity(&SocSignals {
            soc_id: Some("639"),
            ..Default::default()
        });
        match res {
            SocIdentityResolution::NumericCandidateOnly(e) => assert_eq!(e.id, "sm8750"),
            other => panic!("expected NumericCandidateOnly(sm8750), got {other:?}"),
        }
        assert_eq!(
            authorize_accel(&res),
            AccelAuthPolicy::Denied {
                reason: "missing_qualcomm_vendor_evidence"
            }
        );

        // With positive Qualcomm vendor evidence, numeric soc_id resolves and authorizes.
        let with_vendor = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("Qualcomm"),
            soc_id: Some("639"),
            ..Default::default()
        });
        assert!(matches!(
            authorize_accel(&with_vendor),
            AccelAuthPolicy::Authoritative {
                soc_id: "sm8750",
                backend_id: "qnn",
                target_tag: "qnn:v79",
                hexagon_arch: 79,
                native_w4a16: true,
            }
        ));
    }

    #[test]
    fn non_qualcomm_numeric_collision_never_matches_qualcomm_and_allows_self_probe() {
        let res = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("MediaTek"),
            soc_model: Some("MT6989"),
            soc_id: Some("618"),
            ..Default::default()
        });
        assert_eq!(
            res,
            SocIdentityResolution::KnownNonQualcomm { vendor: "mediatek" }
        );
        assert_eq!(
            authorize_accel(&res),
            AccelAuthPolicy::AllowSelfProbe { vendor: "mediatek" }
        );
    }

    #[test]
    fn unclassified_signals_default_to_denied() {
        let res = resolve_soc_identity(&SocSignals::default());
        assert_eq!(res, SocIdentityResolution::Unknown);
        assert_eq!(
            authorize_accel(&res),
            AccelAuthPolicy::Denied {
                reason: "unclassified_soc"
            }
        );
    }

    #[test]
    fn fake_vendor_substring_and_multi_vendor_conflict_are_rejected() {
        // "NotQualcomm" MUST NOT count as positive Qualcomm vendor proof.
        let fake = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("NotQualcomm"),
            soc_id: Some("618"),
            ..Default::default()
        });
        assert!(matches!(fake, SocIdentityResolution::NumericCandidateOnly(_)));
        assert_eq!(
            authorize_accel(&fake),
            AccelAuthPolicy::Denied {
                reason: "missing_qualcomm_vendor_evidence"
            }
        );

        // Two non-Qualcomm vendors in one field must conflict rather than picking the first.
        let multi = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("MediaTek Samsung"),
            ..Default::default()
        });
        assert_eq!(
            multi,
            SocIdentityResolution::Conflict {
                reason: "vendor_signal_conflict"
            }
        );
        assert!(matches!(authorize_accel(&multi), AccelAuthPolicy::Denied { .. }));

        // SM8750 model + SM7635 (detect_only, soc_id=636) -> canonical soc.id conflict!
        let cross = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("Qualcomm"),
            soc_model: Some("SM8750"),
            soc_id: Some("636"),
            ..Default::default()
        });
        assert_eq!(
            cross,
            SocIdentityResolution::Conflict {
                reason: "soc_id_model_conflict"
            }
        );
        assert!(matches!(authorize_accel(&cross), AccelAuthPolicy::Denied { .. }));
    }

    #[test]
    fn sm8650q_lenovo_tb710fu_matches_sm8650_qnn_v75_without_conflict() {
        // Real-device Bellbird-Detect v0.2.0 signals from Lenovo Xiaoxin Pad Pro GT (TB710FU, Issue #17).
        let full = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("QTI"),
            soc_model: Some("SM8650Q"),
            soc_machine: None,
            soc_id: Some("696"),
            soc_family: Some("Snapdragon"),
            hardware: Some("qcom"),
            board_platform: Some("pineapple"),
        });
        match full {
            SocIdentityResolution::Matched(e) => {
                assert_eq!(e.id, "sm8650");
                assert_eq!(e.vendor, "qualcomm");
                assert_eq!(e.backend, "qnn");
                assert_eq!(e.target_tag, "qnn:v75");
                assert_eq!(e.hexagon_arch, 75);
                assert_eq!(e.status, SocSupportStatus::Compat);
            }
            other => panic!("expected Matched(sm8650), got {other:?}"),
        }
        assert_eq!(
            authorize_accel(&full),
            AccelAuthPolicy::Authoritative {
                soc_id: "sm8650",
                backend_id: "qnn",
                target_tag: "qnn:v75",
                hexagon_arch: 75,
                native_w4a16: true,
            }
        );

        // Model token alone and combined with base SM8650 machine token agree on canonical `sm8650`.
        assert_eq!(parse_authorized_qualcomm_model("SM8650Q"), Some(75));
        assert_eq!(parse_authorized_qualcomm_model("SM8650Q-AB"), Some(75));
        assert_eq!(parse_authorized_qualcomm_soc_id("696"), Some(75));
        assert_eq!(parse_authorized_qualcomm_model("SM8650QQ"), None);
        assert_eq!(parse_authorized_qualcomm_model("XSM8650Q"), None);

        let same_family = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("QTI"),
            soc_model: Some("SM8650Q"),
            soc_machine: Some("SM8650"),
            soc_id: Some("696"),
            ..Default::default()
        });
        assert!(matches!(same_family, SocIdentityResolution::Matched(e) if e.id == "sm8650"));

        // Numeric soc_id 696 without vendor proof stays fail-closed (NumericCandidateOnly -> Denied).
        let numeric_only = resolve_soc_identity(&SocSignals {
            soc_id: Some("696"),
            ..Default::default()
        });
        assert!(matches!(
            numeric_only,
            SocIdentityResolution::NumericCandidateOnly(e) if e.id == "sm8650"
        ));
        assert_eq!(
            authorize_accel(&numeric_only),
            AccelAuthPolicy::Denied {
                reason: "missing_qualcomm_vendor_evidence"
            }
        );

        // Numeric soc_id 696 with positive QTI vendor proof resolves and authorizes qnn:v75.
        let id_with_vendor = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("QTI"),
            soc_id: Some("696"),
            ..Default::default()
        });
        assert_eq!(
            authorize_accel(&id_with_vendor),
            AccelAuthPolicy::Authoritative {
                soc_id: "sm8650",
                backend_id: "qnn",
                target_tag: "qnn:v75",
                hexagon_arch: 75,
                native_w4a16: true,
            }
        );

        // Cross-SoC conflict (SM8650Q model vs SM8750 soc_id 618) is still rejected.
        let conflict = resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("QTI"),
            soc_model: Some("SM8650Q"),
            soc_id: Some("618"),
            ..Default::default()
        });
        assert_eq!(
            conflict,
            SocIdentityResolution::Conflict {
                reason: "soc_id_model_conflict"
            }
        );
        assert_eq!(
            authorize_accel(&conflict),
            AccelAuthPolicy::Denied {
                reason: "soc_id_model_conflict"
            }
        );
    }

    #[test]
    fn generated_c_header_matches_soc_registry_arches() {
        let header_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("include/voice_soc_arches.h");
        let header = std::fs::read_to_string(&header_path)
            .expect("include/voice_soc_arches.h must exist and be readable");
        assert!(header.contains(&format!(
            "#define VOICE_QNN_KNOWN_ARCH_COUNT {}u",
            HEXAGON_ARCH_SPECS.len()
        )));
        for spec in HEXAGON_ARCH_SPECS {
            assert!(
                header.contains(&format!("case {}u:", spec.arch)),
                "voice_soc_arches.h missing arch {}",
                spec.arch
            );
        }
    }
}
