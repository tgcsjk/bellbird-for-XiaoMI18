#!/usr/bin/env python3
"""Config-driven Bellbird Android APK builder (Human-friendly & AI-friendly).

Drives the full Bellbird NPU / Shell APK pipeline from declarative TOML profiles
(`build/profiles/*.toml`) plus optional gitignored machine-local overrides
(`build/local.toml`):

  1. Preflight `--doctor` (human or `--json` for AI agents) with exact fix hints
  2. Native Rust `libvoice_engine.so` + C `libvoice_jni.so` (16 KB aligned)
  3. ABI v3 accelerator plugin build (`plugins/voice-plugin-qnn/build.sh`) +
     `voice-cli verify-plugin` static ELF64 / 16 KB / v3 symbol audit
  4. Automatic `.qtts` fingerprint & encoder detection + offline HTP graph
     IR verification + `accel_bundle_manifest.json` generation
  5. Fail-closed asset/jniLib staging with guaranteed `finally:` cleanup
  6. Flutter Release APK build (`--build-name` / `--build-number`)
  7. Hard release gates: `zipalign -c -P 16 4`, `apksigner verify` (rejects debug
     signing by default), `aapt2` permission audit (`QUERY_ALL_PACKAGES` forbidden;
     per-profile `forbid_permissions`), `SHA256SUMS.txt`
     & `build-receipt.json`
  8. Optional safe `--push` (+ `--with-prosody`) to `/sdcard/Download/` on target phone

Zero third-party Python dependencies (Python 3.11+ stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import release_catalog

QNN_TOOLS_DIR = str(REPO_ROOT / "tools" / "qnn-locdit-export")
if QNN_TOOLS_DIR not in sys.path:
    sys.path.insert(0, QNN_TOOLS_DIR)
import qnn_targets
import model_recipe
import voxcpm_layout as layout

PROFILES_DIR = REPO_ROOT / "build" / "profiles"
SOC_REGISTRY_PATH = qnn_targets.SOC_REGISTRY_PATH
DEFAULT_LOCAL_CONFIG = REPO_ROOT / "build" / "local.toml"
DEFAULT_PROFILE_ID = "voxcpm2-npu-v79"
BUILD_MODES = ("all-in-one", "core", "bbpack")
HOST_PACKAGE_NAME = "io.bellbird.tts"
MAX_PROFILE_EXTENDS_DEPTH = 4
PROFILE_STEM_REGEX = re.compile(r"^[A-Za-z0-9_-]+$")
HEXAGON_ARCH_REGEX = re.compile(r"^[vV]?([0-9]+)$")
UNIVERSAL_HEXAGON_ARCH = "universal"
UNIVERSAL_QNN_TARGET_TAG = "qnn:universal"
QNN_ARCH_LIB_REGEX = re.compile(r"^libQnnHtpV([0-9]+)(Skel|Stub)\.so$")
COMMON_QNN_RUNTIME_LIBS = (
    "libonnxruntime.so",
    "libQnnHtp.so",
    "libQnnSystem.so",
)
BACKEND_ID_REGEX = re.compile(r"^[a-z0-9_]{1,23}$")
SAFE_BASENAME_REGEX = re.compile(r"^[A-Za-z0-9._-]+$")
SO_BASENAME_REGEX = re.compile(r"^[A-Za-z0-9._-]+\.so$")
DEFAULT_FORBID_PERMISSIONS = (
    "android.permission.QUERY_ALL_PACKAGES",
)

QTTS_MAGIC = b"QTTS0001"
QTTS_FLAG_ENCODER_STRIPPED = 1 << 0
SUPPORTED_SCHEMA_VERSION = 1


@dataclass
class QttsInfo:
    path: Path
    size_bytes: int
    version: int
    flags: int
    model_fp: str
    has_encoder: bool
    model_arch: str
    model_id: str


@dataclass
class CheckItem:
    id: str
    status: str  # "ok" | "warn" | "fail"
    summary: str
    detail: Dict[str, Any] = field(default_factory=dict)
    fix: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "summary": self.summary,
        }
        if self.detail:
            d["detail"] = self.detail
        if self.fix:
            d["fix"] = self.fix
        return d


@dataclass
class RuntimeLibDiscovery:
    required_present: List[str]
    required_missing: List[str]
    optional_present: List[str]
    optional_missing: List[str]
    detected_hexagon_arches: List[str]
    incomplete_arch_pairs: List[str]
    staged_libs: List[str]


@dataclass
class ResolvedPlan:
    profile_path: Path
    local_config_path: Optional[Path]
    profile_id: str
    profile_name: str
    description: str
    mode: str
    package_name: str
    version_tag: str
    build_name: str
    build_number: int
    artifact_name: str
    release_naming: bool
    release_slug: str
    out_dir: Path
    out_apk: Path
    voice_backend: str
    android_api: int
    model_qtts: Optional[Path]
    model_asset_name: str
    voices_dir: Optional[Path]
    require_voice_cloning: bool
    slim_npu: bool
    quantize_embed_q8: bool
    accel_backend: str
    target_tag: str
    hexagon_arch: str
    is_universal_core: bool
    graph_dirs: List[Path]
    subgraphs: List[str]
    runtime_libs_dir: Optional[Path]
    required_runtime_libs: List[str]
    optional_arch_runtime_libs: List[str]
    plugin_mode: str
    prebuilt_plugin_so: Optional[Path]
    ort_aar_version: str
    opt_mode: str
    max_ir_version: int
    require_release_keystore: bool
    require_16kb_align: bool
    forbid_permissions: List[str]
    prosody_qtts: Optional[Path]
    # Toolchains
    android_sdk: Optional[Path]
    android_ndk: Optional[Path]
    flutter_cmd: Optional[Path]
    java_home: Optional[Path]
    cargo_target_dir: Path
    cargo_build_jobs: int
    ort_headers_dir: Optional[Path]
    python_onnx: Optional[Path]
    # Execution options
    adb_serial: str
    auto_cap_ir: bool
    fetch_ort_headers: bool
    allow_debug_sign: bool
    skip_native: bool
    push: bool
    with_prosody: bool
    bundle_prosody: bool
    allow_downgrade: bool
    keep_gradle_apk: bool
    recipe: Optional[str] = None
    quantization_plan: Optional[Dict[str, Any]] = None
    bbpack_signing_key: Optional[Path] = None
    min_app_version_code: int = 0
    model_id: str = ""


def _resolve_path(raw: Optional[str], base: Optional[Path] = None) -> Optional[Path]:
    if not raw or not str(raw).strip():
        return None
    effective_base = REPO_ROOT if base is None else base
    p = Path(os.path.expanduser(str(raw).strip()))
    if not p.is_absolute():
        p = (effective_base / p).resolve()
    return p


def _resolve_lexical_path(raw: Optional[str], base: Optional[Path] = None) -> Optional[Path]:
    """Join relative paths against `base` lexically WITHOUT `.resolve()` so symlinks remain visible to `lstat`."""
    if not raw or not str(raw).strip():
        return None
    effective_base = REPO_ROOT if base is None else base
    p = Path(os.path.expanduser(str(raw).strip()))
    if not p.is_absolute():
        return Path(os.path.normpath(str(effective_base / p)))
    return Path(os.path.normpath(str(p)))


def _assert_no_symlink_in_path(
    path: Optional[Path],
    *,
    stop_at: Optional[Path] = None,
    label: str = "path",
    redact_path: bool = False,
) -> None:
    """Reject a symlink at `path` itself OR at ANY ancestor component (both inside `stop_at` and for external paths)."""
    if path is None:
        return
    path_norm = Path(os.path.normpath(str(path)))
    walk_root: Optional[Path] = None
    rel_parts: Tuple[str, ...] = ()
    if stop_at is not None:
        stop_norm = Path(os.path.normpath(str(stop_at)))
        try:
            rel = path_norm.relative_to(stop_norm)
            walk_root = stop_norm
            rel_parts = rel.parts
        except ValueError:
            walk_root = None
    if walk_root is None:
        if path_norm.is_absolute():
            walk_root = Path(path_norm.anchor)
            rel_parts = path_norm.parts[1:]
        else:
            walk_root = Path(".")
            rel_parts = path_norm.parts

    cur = walk_root
    for part in rel_parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        except OSError:
            if redact_path:
                raise ValueError(f"Invalid or inaccessible {label} component (<redacted>)") from None
            raise
        if stat.S_ISLNK(st.st_mode):
            if redact_path:
                raise ValueError(f"Refusing symlink {label} component (<redacted>)") from None
            raise ValueError(f"Refusing symlink {label} component: {cur}")

    try:
        st = os.lstat(path_norm)
    except FileNotFoundError:
        return
    except OSError:
        if redact_path:
            raise ValueError(f"Invalid or inaccessible {label} (<redacted>)") from None
        raise
    if stat.S_ISLNK(st.st_mode):
        if redact_path:
            raise ValueError(f"Refusing symlink {label} (<redacted>)") from None
        raise ValueError(f"Refusing symlink {label}: {path_norm}")


def _load_toml(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge TOML tables: child overrides parent keys; lists replace parent lists."""
    merged: Dict[str, Any] = {}
    for k, v in base.items():
        if isinstance(v, dict):
            merged[k] = _deep_merge_dicts(v, {})
        elif isinstance(v, list):
            merged[k] = list(v)
        else:
            merged[k] = v
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        elif isinstance(v, dict):
            merged[k] = _deep_merge_dicts(v, {})
        elif isinstance(v, list):
            merged[k] = list(v)
        else:
            merged[k] = v
    return merged


def _validate_profile_stem(stem: str, *, label: str = "profile") -> str:
    if (
        not isinstance(stem, str)
        or not stem
        or "/" in stem
        or "\\" in stem
        or ".." in stem
        or "\x00" in stem
        or not PROFILE_STEM_REGEX.fullmatch(stem)
    ):
        raise ValueError(
            f"Invalid {label} name {stem!r}: must be a single stem matching ^[A-Za-z0-9_-]+$"
        )
    return stem


def _load_profile_with_extends(
    profile_path: Path,
    *,
    profiles_dir: Optional[Path] = None,
    _seen: Optional[Tuple[Path, ...]] = None,
    _depth: int = 0,
) -> Dict[str, Any]:
    """Safely load a profile TOML with recursive `extends` inheritance strictly inside `profiles_dir`."""
    if _depth > MAX_PROFILE_EXTENDS_DEPTH:
        raise ValueError(
            f"Profile extends depth exceeds maximum ({MAX_PROFILE_EXTENDS_DEPTH}) at {profile_path}"
        )
    effective_profiles_dir = PROFILES_DIR if profiles_dir is None else profiles_dir
    _assert_no_symlink_in_path(profile_path, stop_at=REPO_ROOT, label="profile")
    _assert_direct_regular_file(profile_path)
    resolved = profile_path.resolve()
    seen = () if _seen is None else _seen
    if resolved in seen:
        chain = " -> ".join(p.name for p in (*seen, resolved))
        raise ValueError(f"Profile inheritance cycle detected: {chain}")

    raw = _load_toml(profile_path)
    if "extends" not in raw:
        return raw

    extends_raw = raw.get("extends")
    if not isinstance(extends_raw, str):
        raise ValueError(f"Profile 'extends' must be a string stem in {profile_path}")
    parent_stem = _validate_profile_stem(extends_raw.strip(), label="extends profile")
    _assert_no_symlink_in_path(effective_profiles_dir, stop_at=REPO_ROOT, label="profiles dir")
    _assert_non_symlink_dir(effective_profiles_dir)
    parent_path = effective_profiles_dir / f"{parent_stem}.toml"
    _assert_no_symlink_in_path(parent_path, stop_at=REPO_ROOT, label="extends profile")
    if not parent_path.exists():
        raise FileNotFoundError(
            f"Parent profile '{parent_stem}' referenced by {profile_path.name} not found at {parent_path}"
        )
    if parent_path.resolve().parent != effective_profiles_dir.resolve():
        raise ValueError(f"Parent profile '{parent_stem}' escapes {effective_profiles_dir}")

    parent_cfg = _load_profile_with_extends(
        parent_path,
        profiles_dir=effective_profiles_dir,
        _seen=(*seen, resolved),
        _depth=_depth + 1,
    )
    child_cfg = {k: v for k, v in raw.items() if k != "extends"}
    return _deep_merge_dicts(parent_cfg, child_cfg)


def _load_soc_registry_hexagon_arches(
    registry_path: Optional[Path] = None,
) -> Dict[int, Dict[str, Any]]:
    """Parse `[[hexagon_arch]]` entries from `crates/voice-hal/soc_registry.toml`."""
    path = registry_path if registry_path is not None else SOC_REGISTRY_PATH
    _assert_direct_regular_file(path)
    targets = (
        qnn_targets.HEXAGON_TARGETS
        if registry_path is None and path == qnn_targets.SOC_REGISTRY_PATH
        else qnn_targets.load_hexagon_targets(path)
    )
    return {
        int(target.htp_arch): {
            "arch": int(target.htp_arch),
            "target_tag": target.target_tag,
            "native_w4a16": target.native_w4a16,
            "preferred_weight_bits": target.preferred_weight_bits,
            "default_qnn_soc_model": int(target.soc_model),
        }
        for target in targets.values()
    }


def _parse_hexagon_arch_num(raw: str) -> int:
    m = HEXAGON_ARCH_REGEX.fullmatch(raw.strip())
    if not m:
        raise ValueError(f"Invalid hexagon_arch {raw!r}: expected e.g. 'v69', 'v75', 'v79', 'v81', 'v85'")
    return int(m.group(1))


def _default_qnn_runtime_libs(arch_num: int) -> List[str]:
    return [
        "libonnxruntime.so",
        "libQnnHtp.so",
        f"libQnnHtpV{arch_num}Skel.so",
        f"libQnnHtpV{arch_num}Stub.so",
        "libQnnSystem.so",
    ]


def _check_unique_so_list(libs: Sequence[Any], *, label: str) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for raw_lib in libs:
        lib = validate_so_basename(str(raw_lib))
        if lib in seen:
            raise ValueError(f"Duplicate shared library {lib!r} in {label}")
        seen.add(lib)
        out.append(lib)
    return out


def _default_universal_optional_arch_libs(
    arches: Dict[int, Dict[str, Any]],
    *,
    excluded: Sequence[str] = (),
) -> List[str]:
    excluded_set = set(excluded)
    out: List[str] = []
    for arch_num in sorted(arches):
        for role in ("Stub", "Skel"):
            lib = f"libQnnHtpV{arch_num}{role}.so"
            if lib not in excluded_set:
                out.append(lib)
    return out


def _resolve_qnn_soc_fields(
    accel: Dict[str, Any],
    *,
    registry_path: Optional[Path] = None,
) -> Tuple[str, List[str], List[str], Dict[str, Any], str]:
    """Validate & auto-derive QNN `target_tag`, `required_runtime_libs`, and `optional_arch_runtime_libs` from `soc_registry.toml`."""
    hexagon_arch = str(accel.get("hexagon_arch", "")).strip()
    explicit_tag = str(accel.get("target_tag", "")).strip()
    has_explicit_libs = "required_runtime_libs" in accel
    explicit_libs = _check_unique_so_list(
        accel.get("required_runtime_libs", []),
        label="accel.required_runtime_libs",
    )
    has_explicit_optional = "optional_arch_runtime_libs" in accel
    explicit_optional = _check_unique_so_list(
        accel.get("optional_arch_runtime_libs", []),
        label="accel.optional_arch_runtime_libs",
    )

    if not hexagon_arch:
        raise ValueError(
            "accel.backend='qnn' requires a registered accel.hexagon_arch "
            "(e.g. 'v69', 'v75', 'v79', 'v81', 'v85', or 'universal') from crates/voice-hal/soc_registry.toml"
        )

    arches = _load_soc_registry_hexagon_arches(registry_path)
    known = ", ".join(f"v{k}" for k in sorted(arches))

    if hexagon_arch.lower() == UNIVERSAL_HEXAGON_ARCH:
        if explicit_tag and explicit_tag != UNIVERSAL_QNN_TARGET_TAG:
            raise ValueError(
                f"Conflicting accel.target_tag={explicit_tag!r} for hexagon_arch='universal' "
                f"(expected {UNIVERSAL_QNN_TARGET_TAG!r})"
            )
        target_tag = explicit_tag or UNIVERSAL_QNN_TARGET_TAG
        if has_explicit_libs:
            missing_common = [lib for lib in COMMON_QNN_RUNTIME_LIBS if lib not in explicit_libs]
            if missing_common:
                raise ValueError(
                    "accel.required_runtime_libs for hexagon_arch='universal' is missing "
                    f"baseline common QNN runtime library(s): {missing_common}"
                )
            for lib in explicit_libs:
                m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
                if m and int(m.group(1)) not in arches:
                    raise ValueError(
                        f"accel.required_runtime_libs contains unregistered Hexagon arch library {lib!r} "
                        f"(known: {known})"
                    )
            runtime_libs = explicit_libs
        else:
            runtime_libs = list(COMMON_QNN_RUNTIME_LIBS)

        if has_explicit_optional:
            overlap = [lib for lib in explicit_optional if lib in runtime_libs]
            if overlap:
                raise ValueError(
                    f"Library(s) {overlap} cannot appear in both accel.required_runtime_libs "
                    "and accel.optional_arch_runtime_libs"
                )
            roles_by_arch: Dict[int, set[str]] = {}
            for lib in explicit_optional:
                m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
                if not m:
                    raise ValueError(
                        f"accel.optional_arch_runtime_libs entry {lib!r} must match "
                        "libQnnHtpV<N>Stub.so or libQnnHtpV<N>Skel.so"
                    )
                arch_num = int(m.group(1))
                if arch_num not in arches:
                    raise ValueError(
                        f"accel.optional_arch_runtime_libs contains unregistered Hexagon arch library {lib!r} "
                        f"(known: {known})"
                    )
                roles_by_arch.setdefault(arch_num, set()).add(m.group(2))
            for lib in runtime_libs:
                m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
                if m:
                    roles_by_arch.setdefault(int(m.group(1)), set()).add(m.group(2))
            unpaired = [
                f"v{a} (only {sorted(roles)})"
                for a, roles in sorted(roles_by_arch.items())
                if roles != {"Stub", "Skel"}
            ]
            if unpaired:
                raise ValueError(
                    "accel.optional_arch_runtime_libs must declare complete Stub+Skel pairs for every "
                    f"Hexagon arch; unpaired: {unpaired}"
                )
            optional_libs = explicit_optional
        else:
            optional_libs = _default_universal_optional_arch_libs(arches, excluded=runtime_libs)

        has_any_arch_lib = any(
            QNN_ARCH_LIB_REGEX.fullmatch(lib) for lib in (*runtime_libs, *optional_libs)
        )
        if not has_any_arch_lib:
            raise ValueError(
                "hexagon_arch='universal' requires at least one registered Hexagon Stub+Skel arch pair "
                "in accel.optional_arch_runtime_libs or accel.required_runtime_libs"
            )

        universal_info: Dict[str, Any] = {
            "universal": True,
            "arches": sorted(arches.keys()),
            "target_tag": target_tag,
            "native_w4a16": False,
        }
        return target_tag, runtime_libs, optional_libs, universal_info, UNIVERSAL_HEXAGON_ARCH

    arch_num = _parse_hexagon_arch_num(hexagon_arch)
    arch_info = arches.get(arch_num)
    if arch_info is None:
        raise ValueError(
            f"Unknown hexagon_arch {hexagon_arch!r}: not registered in crates/voice-hal/soc_registry.toml (known: {known})"
        )
    derived_tag = str(arch_info["target_tag"])
    if explicit_tag and explicit_tag != derived_tag:
        raise ValueError(
            f"Conflicting accel.target_tag={explicit_tag!r} for hexagon_arch={hexagon_arch!r} "
            f"(soc_registry.toml specifies {derived_tag!r})"
        )
    target_tag = explicit_tag or derived_tag
    baseline_libs = _default_qnn_runtime_libs(arch_num)
    if has_explicit_libs:
        wrong_arch_libs = []
        for lib in explicit_libs:
            m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
            if m and int(m.group(1)) != arch_num:
                wrong_arch_libs.append(lib)
        if wrong_arch_libs:
            raise ValueError(
                f"accel.required_runtime_libs contains wrong-generation QNN library(s) "
                f"{wrong_arch_libs} for hexagon_arch='v{arch_num}'"
            )
        missing_libs = [lib for lib in baseline_libs if lib not in explicit_libs]
        if missing_libs:
            raise ValueError(
                f"accel.required_runtime_libs for hexagon_arch='v{arch_num}' is missing "
                f"baseline QNN runtime library(s): {missing_libs}"
            )
        runtime_libs = explicit_libs
    else:
        runtime_libs = baseline_libs

    if has_explicit_optional and explicit_optional:
        raise ValueError(
            f"accel.optional_arch_runtime_libs is only supported with hexagon_arch='universal' "
            f"(profile has hexagon_arch='v{arch_num}')"
        )

    return target_tag, runtime_libs, [], arch_info, f"v{arch_num}"


def list_profiles(profiles_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    effective_dir = PROFILES_DIR if profiles_dir is None else profiles_dir
    _assert_no_symlink_in_path(effective_dir, stop_at=REPO_ROOT, label="profiles dir")
    if not effective_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(effective_dir.glob("*.toml")):
        if p.stem.startswith("_"):
            continue
        try:
            data = _load_profile_with_extends(p, profiles_dir=effective_dir)
            prof = data.get("profile", {})
            accel = data.get("accel", {})
            backend = str(accel.get("backend", "none"))
            if backend == "qnn":
                target_tag, _, _, _, _ = _resolve_qnn_soc_fields(accel)
            else:
                target_tag = str(accel.get("target_tag", ""))
            out.append(
                {
                    "id": str(prof.get("id", p.stem)),
                    "name": str(prof.get("name", p.stem)),
                    "description": str(prof.get("description", "")),
                    "backend": backend,
                    "target_tag": target_tag,
                    "default_mode": str(prof.get("default_mode", "all-in-one")),
                    "path": str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p),
                }
            )
        except Exception as exc:
            out.append({"id": p.stem, "name": p.stem, "error": str(exc), "path": str(p)})
    return out


def inspect_qtts_header(path: Path) -> QttsInfo:
    """Zero-copy header + JSON metadata reader for QTTS0001 files (stdlib only)."""
    _assert_direct_regular_file(path)
    st = os.lstat(path)
    if st.st_size < 128:
        raise ValueError(f"QTTS file too small ({st.st_size} bytes): {path}")
    with path.open("rb") as f:
        hdr = f.read(128)
        magic = hdr[:8]
        if magic != QTTS_MAGIC:
            raise ValueError(f"Invalid QTTS magic {magic!r} (expected {QTTS_MAGIC!r}): {path}")
        version, flags = struct.unpack_from("<II", hdr, 8)
        model_fp = hdr[16:32].hex()
        meta_off, meta_len = struct.unpack_from("<QQ", hdr, 32)
        model_arch = ""
        model_id = ""
        if 128 <= meta_off < st.st_size and 0 < meta_len <= 16 * 1024 * 1024:
            f.seek(meta_off)
            meta = json.loads(f.read(meta_len).decode("utf-8"))
            model_arch = str(meta.get("model_arch", ""))
            model_id = str(meta.get("model_id", ""))
    return QttsInfo(
        path=path,
        size_bytes=st.st_size,
        version=version,
        flags=flags,
        model_fp=model_fp,
        has_encoder=not bool(flags & QTTS_FLAG_ENCODER_STRIPPED),
        model_arch=model_arch,
        model_id=model_id,
    )


def validate_safe_basename(name: str, *, label: str = "filename") -> str:
    """Reject path separators, `..`, NUL, control characters, and unsafe filenames."""
    if (
        not name
        or name in (".", "..")
        or ".." in name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or not SAFE_BASENAME_REGEX.fullmatch(name)
    ):
        raise ValueError(f"Invalid {label}: {name!r}")
    return name


def validate_so_basename(name: str) -> str:
    """Validate a shared library basename (`*.so`, zero path separators or traversal)."""
    validate_safe_basename(name, label="shared library name")
    if not SO_BASENAME_REGEX.fullmatch(name):
        raise ValueError(f"Shared library name must end with '.so': {name!r}")
    return name


def validate_accel_backend_id(backend: str) -> str:
    """Validate accelerator backend ID (`none` or strict `^[a-z0-9_]{1,23}$` matching Kotlin)."""
    cleaned = backend.strip()
    if cleaned == "none":
        return "none"
    if not BACKEND_ID_REGEX.fullmatch(cleaned):
        raise ValueError(
            f"Invalid accel backend ID {backend!r}: must be 'none' or match ^[a-z0-9_]{{1,23}}$"
        )
    return cleaned


def _assert_non_symlink_dir(path: Path) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(f"Directory not found: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlink directory: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"Expected regular directory: {path}")


def _assert_direct_regular_file(path: Path) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(f"File not found: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlink file: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected regular file (not dir/fifo/device): {path}")


def _iter_direct_regular_files(directory: Path, *, suffix: Optional[str] = None) -> List[Path]:
    """List direct regular files in `directory`, explicitly rejecting any symlink directory or entry."""
    _assert_non_symlink_dir(directory)
    out: List[Path] = []
    for item in sorted(directory.iterdir()):
        st = os.lstat(item)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink entry inside {directory}: {item.name}")
        if not stat.S_ISREG(st.st_mode):
            continue
        if suffix is not None and not item.name.endswith(suffix):
            continue
        out.append(item)
    return out


BUILTIN_VOICE_ANCHOR_FILES: Tuple[str, ...] = ("voxcpm_default.wav",)


def _collect_builtin_voice_anchors(voices_dir: Path) -> List[Path]:
    """Collect only explicitly allowlisted built-in anchor WAVs (never sweep arbitrary or custom_*.wav)."""
    _assert_non_symlink_dir(voices_dir)
    out: List[Path] = []
    for name in BUILTIN_VOICE_ANCHOR_FILES:
        item = voices_dir / name
        try:
            os.lstat(item)
        except FileNotFoundError:
            continue
        _assert_direct_regular_file(item)
        out.append(item)
    return out


def sanitize_bbpack_id(raw: str) -> str:
    """Convert a profile ID or slug into a safe `.bbpack` packId matching `^[a-z0-9][a-z0-9_-]{0,63}$`."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower()).strip("-_")
    if not cleaned:
        cleaned = "default"
    if not cleaned[0].isalnum():
        cleaned = f"p-{cleaned}"
    cleaned = cleaned[:64].rstrip("-_") or "default"
    if cleaned.endswith(".qtts") or cleaned.endswith(".bbpack"):
        cleaned = cleaned.rsplit(".", 1)[0]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", cleaned):
        raise ValueError(f"Unable to derive valid .bbpack packId from {raw!r}: {cleaned!r}")
    return cleaned


def sanitize_release_slug(raw: str) -> str:
    """Normalize a profile ID or slug into a safe lowercase hyphenated release token."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    if not cleaned:
        raise ValueError(f"Invalid empty release slug from {raw!r}")
    validate_safe_basename(cleaned, label="release slug")
    return cleaned


def sanitize_release_version(version_tag: str) -> str:
    """Normalize a SemVer version tag for lowercase hyphenated release artifact naming."""
    cleaned = version_tag.strip().lower()
    validate_safe_basename(cleaned, label="version tag")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", cleaned):
        raise ValueError(f"Invalid version tag for release naming: {version_tag!r}")
    return cleaned


def discover_runtime_libs(
    runtime_libs_dir: Path,
    required_runtime_libs: Sequence[str],
    optional_arch_runtime_libs: Sequence[str] = (),
    *,
    stop_at: Optional[Path] = None,
) -> RuntimeLibDiscovery:
    """Safely discover required and optional multi-arch runtime `.so` files in `runtime_libs_dir`.

    Enforces no-follow symlink checks on `runtime_libs_dir` and every candidate `.so` file,
    validates basenames, and ensures any configured Stub+Skel Hexagon arch pair is complete
    (rejecting half-pairs such as Stub without Skel).
    """
    _assert_no_symlink_in_path(runtime_libs_dir, stop_at=stop_at, label="runtime_libs_dir")
    _assert_non_symlink_dir(runtime_libs_dir)

    required_list = _check_unique_so_list(required_runtime_libs, label="required_runtime_libs")
    optional_list = _check_unique_so_list(optional_arch_runtime_libs, label="optional_arch_runtime_libs")
    overlap = [lib for lib in optional_list if lib in required_list]
    if overlap:
        raise ValueError(f"Duplicate library(s) across required and optional runtime libs: {overlap}")

    def _probe(lib_name: str) -> bool:
        p = runtime_libs_dir / lib_name
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink runtime library: {p}")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file (not dir/fifo/device): {p}")
        return True

    required_present: List[str] = []
    required_missing: List[str] = []
    for lib in required_list:
        if _probe(lib):
            required_present.append(lib)
        else:
            required_missing.append(lib)

    optional_present: List[str] = []
    optional_missing: List[str] = []
    for lib in optional_list:
        if _probe(lib):
            optional_present.append(lib)
        else:
            optional_missing.append(lib)

    configured_roles: Dict[int, set[str]] = {}
    for lib in (*required_list, *optional_list):
        m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
        if m:
            configured_roles.setdefault(int(m.group(1)), set()).add(m.group(2))

    present_roles: Dict[int, set[str]] = {}
    for lib in (*required_present, *optional_present):
        m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
        if m:
            present_roles.setdefault(int(m.group(1)), set()).add(m.group(2))

    detected_arches: List[str] = []
    incomplete_pairs: List[str] = []
    for arch_num in sorted(present_roles):
        roles = present_roles[arch_num]
        if roles == {"Stub", "Skel"}:
            detected_arches.append(f"v{arch_num}")
        elif configured_roles.get(arch_num) == {"Stub", "Skel"}:
            missing_role = "Skel" if "Stub" in roles else "Stub"
            incomplete_pairs.append(f"v{arch_num} (missing libQnnHtpV{arch_num}{missing_role}.so)")

    return RuntimeLibDiscovery(
        required_present=required_present,
        required_missing=required_missing,
        optional_present=optional_present,
        optional_missing=optional_missing,
        detected_hexagon_arches=detected_arches,
        incomplete_arch_pairs=incomplete_pairs,
        staged_libs=[*required_present, *optional_present],
    )


def _find_android_jar(android_sdk: Optional[Path], preferred_api: int = 35) -> Optional[Path]:
    if not android_sdk:
        return None
    platforms_root = android_sdk / "platforms"
    if not platforms_root.is_dir():
        return None
    preferred = platforms_root / f"android-{preferred_api}" / "android.jar"
    if preferred.is_file():
        return preferred
    candidates: List[Tuple[int, Path]] = []
    for d in platforms_root.iterdir():
        jar = d / "android.jar"
        if d.is_dir() and jar.is_file():
            m = re.search(r"(\d+)", d.name)
            api = int(m.group(1)) if m else 0
            candidates.append((api, jar))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _find_build_tools(android_sdk: Optional[Path]) -> Optional[Path]:
    if not android_sdk:
        return None
    bt_root = android_sdk / "build-tools"
    if not bt_root.is_dir():
        return None
    dirs = [d for d in bt_root.iterdir() if d.is_dir()]
    if not dirs:
        return None

    def _ver_key(p: Path) -> Tuple[int, ...]:
        nums = [int(x) for x in re.findall(r"\d+", p.name)]
        return tuple(nums) if nums else (0,)

    return sorted(dirs, key=_ver_key)[-1]


def _resolve_flutter_cmd(flutter_override: Optional[str]) -> Optional[Path]:
    candidates: List[str] = []
    if flutter_override:
        candidates.append(flutter_override)
    env_fb = os.environ.get("FLUTTER_BIN", "")
    if env_fb:
        candidates.append(env_fb)
    for raw in candidates:
        p = Path(os.path.expanduser(raw))
        if p.is_dir():
            p = p / "flutter"
        if p.is_file() and os.access(p, os.X_OK):
            return p
    found = shutil.which("flutter")
    return Path(found) if found else None


def _resolve_java_home(java_override: Optional[str]) -> Optional[Path]:
    for raw in (java_override, os.environ.get("JAVA_HOME")):
        if raw:
            p = Path(os.path.expanduser(raw))
            if (p / "bin" / "java").is_file():
                return p
    javac = shutil.which("java")
    if javac:
        return Path(javac).resolve().parent.parent
    return None


def resolve_plan(args: argparse.Namespace) -> ResolvedPlan:
    # 1. Locate profile TOML (defaults to Full-NPU v79 profile when omitted)
    if args.config:
        raw_profile_path = _resolve_lexical_path(args.config, base=Path.cwd())
        assert raw_profile_path is not None
        _assert_no_symlink_in_path(raw_profile_path, stop_at=REPO_ROOT, label="profile")
        profile_path = raw_profile_path.resolve()
        cfg = _load_profile_with_extends(profile_path, profiles_dir=PROFILES_DIR)
    else:
        prof_name = _validate_profile_stem(args.profile or DEFAULT_PROFILE_ID, label="profile")
        if prof_name.startswith("_"):
            avail = ", ".join(p["id"] for p in list_profiles())
            raise ValueError(
                f"Profile '{prof_name}' is an internal template and cannot be selected directly. "
                f"Available profiles: {avail or '(none)'}"
            )
        _assert_no_symlink_in_path(PROFILES_DIR, stop_at=REPO_ROOT, label="profiles dir")
        cand = PROFILES_DIR / f"{prof_name}.toml"
        _assert_no_symlink_in_path(cand, stop_at=REPO_ROOT, label="profile")
        if not cand.is_file():
            avail = ", ".join(p["id"] for p in list_profiles())
            raise FileNotFoundError(
                f"Profile '{prof_name}' not found at {cand}. Available profiles: {avail or '(none)'}"
            )
        profile_path = cand.resolve()
        cfg = _load_profile_with_extends(profile_path, profiles_dir=PROFILES_DIR)

    if cfg.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported profile schema_version={cfg.get('schema_version')!r} in {profile_path}"
        )

    # 2. Optional local overrides (`build/local.toml`)
    local_path: Optional[Path] = None
    local_cfg: Dict[str, Any] = {}
    if not args.no_local_config:
        cand_local = (
            Path(os.path.expanduser(args.local_config)).resolve()
            if args.local_config
            else DEFAULT_LOCAL_CONFIG
        )
        if cand_local.is_file():
            local_path = cand_local
            local_cfg = _load_toml(cand_local)
        elif args.local_config:
            raise FileNotFoundError(f"Explicit --local-config not found: {cand_local}")

    prof = cfg.get("profile", {})
    native = cfg.get("native", {})
    model = cfg.get("model", {})
    accel = cfg.get("accel", {})
    signing = cfg.get("signing", {})
    audit = cfg.get("audit", {})
    companion = cfg.get("companion", {})

    profile_id = str(prof.get("id", profile_path.stem))
    local_tc = local_cfg.get("toolchains", {})
    local_paths = local_cfg.get("paths", {})
    local_by_prof = local_paths.get("by_profile", {}).get(profile_id, {})
    local_dev = local_cfg.get("device", {})

    raw_mode = getattr(args, "mode", None)
    mode = str(raw_mode if raw_mode is not None else prof.get("default_mode", "all-in-one")).strip().lower()
    if mode not in BUILD_MODES:
        raise ValueError(f"Unsupported --mode {mode!r}; expected one of {BUILD_MODES}")

    version_tag = args.version or str(prof.get("default_version", "v1.0.0-beta.7"))
    validate_safe_basename(version_tag, label="version tag")
    derived_version_code = release_catalog.derive_version_code_from_tag(version_tag)
    if args.build_number is not None:
        build_number = int(args.build_number)
    elif derived_version_code is not None:
        build_number = derived_version_code
    else:
        build_number = int(prof.get("default_build_number", 1))
    if build_number <= 0:
        raise ValueError(f"--build-number must be >= 1 (got {build_number})")

    # Accel backend & SoC / multi-arch validation (resolved early so Universal Core rules apply to mode & naming)
    accel_backend = validate_accel_backend_id(str(accel.get("backend", "none")))
    if accel_backend == "qnn":
        (
            target_tag,
            required_runtime_libs,
            optional_arch_runtime_libs,
            qnn_arch_info,
            normalized_hexagon_arch,
        ) = _resolve_qnn_soc_fields(accel)
    else:
        target_tag = str(accel.get("target_tag", "")).strip()
        required_runtime_libs = _check_unique_so_list(
            accel.get("required_runtime_libs", []),
            label="accel.required_runtime_libs",
        )
        optional_arch_runtime_libs = _check_unique_so_list(
            accel.get("optional_arch_runtime_libs", []),
            label="accel.optional_arch_runtime_libs",
        )
        qnn_arch_info = None
        normalized_hexagon_arch = str(accel.get("hexagon_arch", "")).strip()

    is_universal_core = (
        accel_backend == "qnn" and normalized_hexagon_arch == UNIVERSAL_HEXAGON_ARCH
    )
    if is_universal_core and mode != "core":
        raise ValueError(
            f"Universal Core profile '{profile_id}' (hexagon_arch='universal') only supports --mode core "
            f"(got --mode '{mode}'). Use a target-specific profile (e.g. 'voxcpm2-npu-v79') for '{mode}' builds."
        )

    ver_clean = version_tag.lstrip("v")
    version_suffix = str(prof.get("version_suffix", profile_id)).strip()
    bundle_prosody = (
        bool(args.bundle_prosody)
        if args.bundle_prosody is not None
        else bool(companion.get("bundle_prosody", False))
    )
    if mode == "core":
        # Core App APK intentionally skips heavy prosody / model assets.
        bundle_prosody = False
    if bundle_prosody and "director" not in version_suffix.lower():
        version_suffix = f"{version_suffix}-director" if version_suffix else "director"

    release_naming = (
        bool(args.release_naming)
        if getattr(args, "release_naming", None) is not None
        else bool(prof.get("release_naming", False))
    )
    raw_vendor_slug = str(prof.get("release_vendor_slug", "")).strip()
    if not raw_vendor_slug and is_universal_core:
        raw_vendor_slug = "qcom"
    is_vendor_core = bool(raw_vendor_slug)

    cli_release_slug = getattr(args, "release_slug", None)
    if mode == "core" and is_vendor_core:
        raw_release_slug = cli_release_slug or raw_vendor_slug
    else:
        raw_release_slug = (
            cli_release_slug
            or str(prof.get("release_chip_slug", "")).strip()
            or str(prof.get("release_slug", "")).strip()
            or profile_id
        )
    release_slug = sanitize_release_slug(raw_release_slug)
    if bundle_prosody and "director" not in release_slug.split("-"):
        release_slug = f"{release_slug}-director"

    if mode == "core":
        core_suffix = f"{version_suffix}-core" if version_suffix else "core"
        build_name = f"{ver_clean}-{core_suffix}"
        if release_naming:
            ver_rel = sanitize_release_version(version_tag)
            if is_vendor_core:
                artifact_name = f"bellbird-{ver_rel}-{release_slug}-arm64.apk"
            else:
                artifact_name = f"bellbird-core-{ver_rel}-{release_slug}-arm64.apk"
        else:
            artifact_name = f"Bellbird-Core-{profile_id}-{version_tag}.apk"
        package_name = HOST_PACKAGE_NAME
        default_out_dir = REPO_ROOT / "dist" / "release" / f"{version_tag}-{profile_id}-core"
    elif mode == "bbpack":
        pack_suffix = f"{version_suffix}-pack" if version_suffix else "pack"
        build_name = f"{ver_clean}-{pack_suffix}"
        if release_naming:
            ver_rel = sanitize_release_version(version_tag)
            artifact_name = f"bellbird-model-{ver_rel}-{release_slug}.bbpack"
        else:
            artifact_name = f"Bellbird-ModelPack-{profile_id}-{version_tag}.bbpack"
        package_name = sanitize_bbpack_id(profile_id)
        default_out_dir = REPO_ROOT / "dist" / "release" / f"{version_tag}-{profile_id}-bbpack"
    else:
        build_name = f"{ver_clean}-{version_suffix}" if version_suffix else ver_clean
        if release_naming:
            ver_rel = sanitize_release_version(version_tag)
            artifact_name = f"bellbird-{ver_rel}-{release_slug}-arm64.apk"
        else:
            artifact_stem = str(prof.get("artifact_stem", profile_id)).strip()
            if bundle_prosody and "director" not in artifact_stem.lower():
                artifact_stem = f"{artifact_stem}-Director"
            artifact_name = f"Bellbird-{version_tag}-{artifact_stem}-arm64.apk"
        package_name = HOST_PACKAGE_NAME
        default_out_dir = REPO_ROOT / "dist" / "release" / f"{version_tag}-{profile_id}"

    # Model path: CLI > local by_profile > local global > profile default
    model_raw = args.model
    if model_raw is None:
        if "qtts" in local_by_prof:
            model_raw = local_by_prof["qtts"]
        elif model.get("qtts") and "qtts" in local_paths:
            model_raw = local_paths["qtts"]
        else:
            model_raw = model.get("qtts", "")
    model_qtts = _resolve_lexical_path(model_raw)
    _assert_no_symlink_in_path(model_qtts, stop_at=REPO_ROOT, label="model_qtts")
    model_asset_name = str(model.get("asset_name", "")).strip()
    if model_qtts and not model_asset_name:
        model_asset_name = model_qtts.name
    if model_asset_name:
        validate_safe_basename(model_asset_name, label="model asset name")
    voices_raw = (
        getattr(args, "voices_dir", None)
        or local_by_prof.get("voices_dir")
        or local_paths.get("voices_dir")
        or model.get("voices_dir", "")
    )
    voices_dir = _resolve_lexical_path(voices_raw)
    _assert_no_symlink_in_path(voices_dir, stop_at=REPO_ROOT, label="voices_dir")
    slim_npu = (
        bool(args.slim_npu)
        if args.slim_npu is not None
        else bool(model.get("slim_npu", False))
    )
    quantize_embed_q8 = (
        bool(args.quantize_embed_q8)
        if args.quantize_embed_q8 is not None
        else bool(model.get("quantize_embed_q8", False))
    )

    # Accel graph paths & subgraphs
    raw_graph_dirs: List[str]
    if args.graph_dir:
        raw_graph_dirs = list(args.graph_dir)
    elif "graph_dirs" in local_by_prof:
        raw_graph_dirs = list(local_by_prof["graph_dirs"])
    else:
        raw_graph_dirs = list(accel.get("graph_dirs", []))
    graph_dirs = [p for p in (_resolve_lexical_path(d) for d in raw_graph_dirs) if p is not None]
    for gd in graph_dirs:
        _assert_no_symlink_in_path(gd, stop_at=REPO_ROOT, label="graph_dir")

    subgraphs = [validate_safe_basename(str(sg), label="subgraph id") for sg in accel.get("subgraphs", [])]

    recipe = getattr(args, "recipe", None)
    if recipe is not None and not recipe.strip():
        raise ValueError("--recipe cannot be empty")
    full_b4 = getattr(args, "full_npu_b4", False) or any(
        sg in layout.LM_B4 for sg in subgraphs
    )
    if mode == "bbpack" and full_b4 and recipe is None:
        recipe = "voxcpm2-v3"
    rebuild = getattr(args, "rebuild_recipe", False)
    if rebuild and not recipe:
        raise ValueError("--rebuild-recipe requires a bbpack recipe")
    quantization_plan = None
    if recipe or full_b4:
        if not slim_npu or accel_backend != "qnn" or not qnn_arch_info or not qnn_arch_info["native_w4a16"]:
            raise ValueError("Full-NPU B4 requires a slim QNN profile with native W4A16")
        subgraphs.extend(sg for sg in layout.B4 if sg not in subgraphs)
    if recipe:
        if mode != "bbpack" or not quantize_embed_q8 or len(graph_dirs) != 1:
            raise ValueError("Recipe requires --mode bbpack, slim Q8 and exactly one --graph-dir")
        quantization_plan = model_recipe.build_plan(recipe, profile_id, normalized_hexagon_arch, rebuild=rebuild)
        if not quantization_plan["archive"]:
            validate_safe_basename(profile_id, label="profile id")
            key = f"{recipe}-{quantization_plan['policy_sha256'][:12]}-{build_number}"
            ext = ".bbpack" if mode == "bbpack" else ".apk"
            artifact_name = f"{Path(artifact_name).stem}-candidate-{key}{ext}"
            default_out_dir = REPO_ROOT / "dist" / "candidates"

    validate_safe_basename(artifact_name, label="artifact name")
    out_dir = _resolve_path(args.out_dir) if args.out_dir else default_out_dir
    assert out_dir is not None
    if quantization_plan and not quantization_plan["archive"]:
        out_dir = out_dir / profile_id / version_tag / key
    out_apk = out_dir / artifact_name

    if slim_npu:
        if accel_backend == "none":
            raise ValueError(
                f"slim_npu=true requires a Full-NPU accel backend (profile '{profile_id}' has backend='none')"
            )
        if accel_backend == "qnn":
            if qnn_arch_info is None or not bool(qnn_arch_info.get("native_w4a16", False)):
                raise ValueError(
                    f"slim_npu=true is incompatible with hexagon_arch={normalized_hexagon_arch!r}: "
                    f"crates/voice-hal/soc_registry.toml declares native_w4a16=false"
                )
        missing_full = [sg for sg in layout.PRIMARY if sg not in subgraphs]
        if missing_full:
            raise ValueError(
                f"slim_npu=true requires all 5 Full-NPU subgraphs {list(layout.PRIMARY)}; "
                f"missing {missing_full} in profile '{profile_id}'"
            )

    runtime_libs_raw = (
        args.runtime_libs_dir
        or local_by_prof.get("runtime_libs_dir")
        or accel.get("runtime_libs_dir")
    )
    runtime_libs_dir = _resolve_lexical_path(runtime_libs_raw) if accel_backend != "none" else None
    _assert_no_symlink_in_path(runtime_libs_dir, stop_at=REPO_ROOT, label="runtime_libs_dir")

    prebuilt_plugin_raw = (
        args.plugin_so
        or local_by_prof.get("plugin_so")
        or accel.get("plugin_so")
    )
    prebuilt_plugin_so = _resolve_lexical_path(prebuilt_plugin_raw)
    _assert_no_symlink_in_path(prebuilt_plugin_so, stop_at=REPO_ROOT, label="plugin_so")

    # Prosody companion path
    prosody_raw = (
        args.prosody_model
        or local_by_prof.get("prosody_qtts")
        or local_paths.get("prosody_qtts")
        or companion.get("prosody_qtts", "")
    )
    prosody_qtts = _resolve_lexical_path(prosody_raw)
    _assert_no_symlink_in_path(prosody_qtts, stop_at=REPO_ROOT, label="prosody_qtts")

    # Toolchains: CLI/env > local.toml > sensible defaults
    sdk_raw = (
        args.android_sdk
        or os.environ.get("ANDROID_HOME")
        or os.environ.get("ANDROID_SDK_ROOT")
        or local_tc.get("android_sdk")
    )
    ndk_raw = (
        args.android_ndk
        or os.environ.get("ANDROID_NDK_HOME")
        or local_tc.get("android_ndk")
        or "/opt/android-ndk-r29"
    )
    cargo_target_raw = (
        os.environ.get("CARGO_TARGET_DIR")
        or local_tc.get("cargo_target_dir")
        or "/tmp/bellbird-android-target"
    )
    cargo_jobs = int(
        os.environ.get("CARGO_BUILD_JOBS")
        or local_tc.get("cargo_build_jobs")
        or 2
    )
    ort_headers_raw = (
        args.ort_headers_dir
        or os.environ.get("ORT_HEADERS_DIR")
        or local_tc.get("ort_headers_dir")
    )
    python_onnx_raw = (
        args.python_onnx
        or local_tc.get("python_onnx")
        or sys.executable
    )
    adb_serial = (
        args.device
        or local_dev.get("adb_serial")
        or ""
    ).strip()

    profile_forbid = list(audit.get("forbid_permissions", []))
    forbid_permissions: List[str] = []
    for perm in (*DEFAULT_FORBID_PERMISSIONS, *profile_forbid):
        if perm and perm not in forbid_permissions:
            forbid_permissions.append(perm)

    local_signing = local_cfg.get("signing", {})
    bbpack_key_raw = (
        getattr(args, "bbpack_signing_key", None)
        or os.environ.get("BELLBIRD_BBPACK_SIGNING_KEY")
        or local_signing.get("bbpack_signing_key")
        or signing.get("bbpack_signing_key")
    )
    bbpack_signing_key = _resolve_lexical_path(bbpack_key_raw)
    _assert_no_symlink_in_path(
        bbpack_signing_key,
        stop_at=REPO_ROOT,
        label="bbpack_signing_key",
        redact_path=True,
    )

    cli_min_app_vc = getattr(args, "min_app_version_code", None)
    if cli_min_app_vc is not None:
        if cli_min_app_vc < 0:
            raise ValueError(f"--min-app-version-code must be >= 0 (got {cli_min_app_vc})")
        min_app_version_code = int(cli_min_app_vc)
    else:
        min_app_version_code = int(build_number)

    model_id = str(model.get("id", "")).strip() or "voxcpm2"

    return ResolvedPlan(
        profile_path=profile_path,
        local_config_path=local_path,
        profile_id=profile_id,
        profile_name=str(prof.get("name", profile_id)),
        description=str(prof.get("description", "")),
        mode=mode,
        package_name=package_name,
        version_tag=version_tag,
        build_name=build_name,
        build_number=build_number,
        artifact_name=artifact_name,
        release_naming=release_naming,
        release_slug=release_slug,
        out_dir=out_dir,
        out_apk=out_apk,
        voice_backend=str(native.get("voice_backend", "kleidiai-backend")),
        android_api=int(native.get("android_api", 31)),
        model_qtts=model_qtts,
        model_asset_name=model_asset_name,
        voices_dir=voices_dir,
        require_voice_cloning=bool(model.get("require_voice_cloning", False)),
        slim_npu=slim_npu,
        quantize_embed_q8=quantize_embed_q8,
        accel_backend=accel_backend,
        target_tag=target_tag,
        hexagon_arch=normalized_hexagon_arch,
        is_universal_core=is_universal_core,
        graph_dirs=graph_dirs,
        subgraphs=subgraphs,
        runtime_libs_dir=runtime_libs_dir,
        required_runtime_libs=required_runtime_libs,
        optional_arch_runtime_libs=optional_arch_runtime_libs,
        plugin_mode=str(accel.get("plugin_mode", "auto")),
        prebuilt_plugin_so=prebuilt_plugin_so,
        ort_aar_version=str(accel.get("ort_aar_version", "1.29.0")),
        opt_mode=str(accel.get("opt_mode", "3")),
        max_ir_version=int(accel.get("max_ir_version", 10)),
        require_release_keystore=bool(signing.get("require_release_keystore", True)),
        require_16kb_align=bool(audit.get("require_16kb_align", True)),
        forbid_permissions=forbid_permissions,
        prosody_qtts=prosody_qtts,
        android_sdk=_resolve_path(sdk_raw),
        android_ndk=_resolve_path(ndk_raw),
        flutter_cmd=_resolve_flutter_cmd(local_tc.get("flutter_bin")),
        java_home=_resolve_java_home(local_tc.get("java_home")),
        cargo_target_dir=Path(os.path.expanduser(str(cargo_target_raw))),
        cargo_build_jobs=max(1, cargo_jobs),
        ort_headers_dir=_resolve_path(ort_headers_raw),
        python_onnx=_resolve_path(python_onnx_raw),
        adb_serial=adb_serial,
        auto_cap_ir=bool(args.auto_cap_ir),
        fetch_ort_headers=bool(args.fetch_ort_headers),
        allow_debug_sign=bool(args.allow_debug_sign),
        skip_native=bool(args.skip_native),
        push=bool(args.push),
        with_prosody=bool(args.with_prosody),
        bundle_prosody=bundle_prosody,
        allow_downgrade=bool(args.allow_downgrade),
        keep_gradle_apk=bool(args.keep_gradle_apk),
        recipe=recipe,
        quantization_plan=quantization_plan,
        bbpack_signing_key=bbpack_signing_key,
        min_app_version_code=min_app_version_code,
        model_id=model_id,
    )


def find_subgraph_artifacts(
    graph_dirs: Sequence[Path], subgraphs: Sequence[str]
) -> Tuple[Dict[str, List[Path]], List[str]]:
    """Locate `.ctx.onnx`, optional `.pf16.ctx.onnx`, and `.ctx_*.bin` for every subgraph.

    Enforces no-follow symlink checks on every graph directory and matched artifact entry, plus
    strict safe basename validation before inspection or staging.
    """
    valid_dirs: List[Path] = []
    for d in graph_dirs:
        try:
            st = os.lstat(d)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink graph directory: {d}")
        if not stat.S_ISDIR(st.st_mode):
            continue
        valid_dirs.append(d)

    found: Dict[str, List[Path]] = {}
    missing: List[str] = []
    for sg in subgraphs:
        validate_safe_basename(sg, label="subgraph id")
        matched_dir: Optional[Path] = None
        for d in valid_dirs:
            ctx_path = d / f"{sg}.ctx.onnx"
            try:
                st = os.lstat(ctx_path)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Refusing symlink graph artifact: {ctx_path}")
            if stat.S_ISREG(st.st_mode):
                matched_dir = d
                break
        if matched_dir is None:
            missing.append(sg)
            continue

        ctx_file = matched_dir / f"{sg}.ctx.onnx"
        validate_safe_basename(ctx_file.name, label="graph artifact")
        _assert_direct_regular_file(ctx_file)
        files: List[Path] = [ctx_file]

        pf16 = matched_dir / f"{sg}.pf16.ctx.onnx"
        try:
            pf16_st = os.lstat(pf16)
        except FileNotFoundError:
            pf16_st = None
        if pf16_st is not None:
            if stat.S_ISLNK(pf16_st.st_mode):
                raise ValueError(f"Refusing symlink graph artifact: {pf16}")
            if stat.S_ISREG(pf16_st.st_mode):
                validate_safe_basename(pf16.name, label="graph artifact")
                files.append(pf16)

        bin_prefix = f"{sg}.ctx_"
        for cand in sorted(matched_dir.iterdir()):
            if not (cand.name.startswith(bin_prefix) and cand.name.endswith(".bin")):
                continue
            st = os.lstat(cand)
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Refusing symlink graph weight blob: {cand}")
            if stat.S_ISREG(st.st_mode):
                validate_safe_basename(cand.name, label="graph weight blob")
                files.append(cand)
        found[sg] = files
    return found, missing


def _verify_recipe_inputs(plan: Dict[str, Any], qtts: Optional[Path], graphs: Dict[str, List[Path]]) -> None:
    paths = [p for group in graphs.values() for p in group]
    roots = {p.parent for p in paths}
    if len(roots) != 1:
        raise ValueError("Expected one recipe artifact directory")
    lock = model_recipe.pack_metadata(plan["id"], roots.pop(), plan)["lock"]
    model_recipe.verify_files(lock["files"], {p.name: p for p in paths})
    if not qtts or model_recipe.digest(qtts) not in (lock["source_qtts_sha256"], lock["slim_sha256"]):
        raise ValueError("Recipe source .qtts mismatch")


def _import_compile_htp_offline():
    import compile_htp_offline  # type: ignore

    return compile_htp_offline


def _read_key_properties(key_props: Path) -> Dict[str, str]:
    props: Dict[str, str] = {}
    for line in key_props.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        props[k.strip()] = v.strip()
    return props


def _expected_keystore_sha256(key_props: Path, java_home: Optional[Path]) -> Optional[str]:
    props = _read_key_properties(key_props)
    store_file = props.get("storeFile", "")
    store_pass = props.get("storePassword", "")
    key_alias = props.get("keyAlias", "")
    if not store_file or not store_pass or not key_alias:
        return None
    sf = Path(store_file)
    if not sf.is_absolute():
        sf = key_props.parent / sf
    if not sf.is_file():
        return None
    keytool = (java_home / "bin" / "keytool") if java_home and (java_home / "bin" / "keytool").is_file() else Path(shutil.which("keytool") or "")
    if not keytool or not keytool.is_file():
        return None
    env = os.environ.copy()
    env["KEYTOOL_STOREPASS"] = store_pass
    res = subprocess.run(
        [str(keytool), "-list", "-v", "-keystore", str(sf), "-alias", key_alias, "-storepass:env", "KEYTOOL_STOREPASS"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        if "SHA256:" in line:
            digest = line.split("SHA256:", 1)[1].strip().replace(":", "").lower()
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                return digest
    return None


def list_online_adb_devices() -> List[Dict[str, str]]:
    adb = shutil.which("adb")
    if not adb:
        return []
    res = subprocess.run([adb, "devices", "-l"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    devices: List[Dict[str, str]] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            serial = parts[0]
            meta = {"serial": serial}
            for tok in parts[2:]:
                if ":" in tok:
                    k, v = tok.split(":", 1)
                    meta[k] = v
            devices.append(meta)
    return devices


def resolve_adb_serial(requested_serial: str, online_devices: Sequence[Dict[str, str]]) -> Tuple[Optional[str], Optional[str]]:
    """Return `(serial, error_message)`. Never guesses when >= 2 devices are attached."""
    if requested_serial:
        for d in online_devices:
            if d["serial"] == requested_serial:
                return requested_serial, None
        avail = ", ".join(f"{d['serial']} ({d.get('model', '?')})" for d in online_devices) or "(none)"
        return None, f"Requested ADB device '{requested_serial}' is not online. Online devices: {avail}"
    if len(online_devices) == 1:
        return online_devices[0]["serial"], None
    if len(online_devices) == 0:
        return None, "No online ADB devices detected. Connect phone or check `adb devices`."
    avail = ", ".join(f"{d['serial']} ({d.get('model', '?')})" for d in online_devices)
    return None, (
        f"Multiple ADB devices are online ({avail}). "
        f"Refusing to guess — pass `--device <serial>` or set `[device].adb_serial` in `build/local.toml`."
    )


def query_installed_version_code(serial: str, package_name: str = HOST_PACKAGE_NAME) -> Optional[int]:
    adb = shutil.which("adb")
    if not adb:
        return None
    res = subprocess.run(
        [adb, "-s", serial, "shell", "dumpsys", "package", package_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    m = re.search(r"versionCode=(\d+)", res.stdout)
    return int(m.group(1)) if m else None


def run_doctor(plan: ResolvedPlan) -> Tuple[bool, List[CheckItem], Optional[QttsInfo]]:
    checks: List[CheckItem] = []
    qtts_info: Optional[QttsInfo] = None
    is_core = plan.mode == "core"
    is_bbpack = plan.mode == "bbpack"

    # 1. Android SDK & build-tools
    if is_bbpack:
        checks.append(CheckItem("android_sdk", "ok", "bbpack mode (Android SDK not required)"))
    else:
        bt = _find_build_tools(plan.android_sdk)
        sdk_tools_ok = bool(
            bt and (bt / "zipalign").is_file() and (bt / "apksigner").is_file() and (bt / "aapt2").is_file()
        )
        if sdk_tools_ok:
            checks.append(
                CheckItem(
                    "android_sdk",
                    "ok",
                    f"Android SDK ready ({bt.name})",
                    {"sdk": str(plan.android_sdk), "build_tools": str(bt)},
                )
            )
        else:
            checks.append(
                CheckItem(
                    "android_sdk",
                    "fail",
                    "Android SDK build-tools (zipalign/apksigner/aapt2) not found",
                    {"sdk": str(plan.android_sdk) if plan.android_sdk else None},
                    fix="Set ANDROID_HOME / ANDROID_SDK_ROOT or `[toolchains].android_sdk` in `build/local.toml`.",
                )
            )

    # 2. Android NDK
    if is_bbpack:
        checks.append(CheckItem("android_ndk", "ok", "bbpack mode (NDK not required)"))
    else:
        clang = (
            plan.android_ndk
            / "toolchains"
            / "llvm"
            / "prebuilt"
            / "linux-x86_64"
            / "bin"
            / f"aarch64-linux-android{plan.android_api}-clang"
            if plan.android_ndk
            else None
        )
        if clang and clang.is_file():
            checks.append(
                CheckItem("android_ndk", "ok", f"Android NDK ready (API {plan.android_api})", {"ndk": str(plan.android_ndk)})
            )
        else:
            checks.append(
                CheckItem(
                    "android_ndk",
                    "fail",
                    f"Android NDK clang not found for API {plan.android_api}",
                    {"ndk": str(plan.android_ndk) if plan.android_ndk else None},
                    fix="Install Android NDK r29+ and set ANDROID_NDK_HOME or `[toolchains].android_ndk` in `build/local.toml`.",
                )
            )

    # 3. Flutter & JDK
    if is_bbpack:
        checks.append(CheckItem("flutter", "ok", "bbpack mode (Flutter not required)"))
        checks.append(CheckItem("jdk", "ok", "bbpack mode (JDK not required)"))
    else:
        if plan.flutter_cmd and plan.flutter_cmd.is_file():
            checks.append(CheckItem("flutter", "ok", f"Flutter found ({plan.flutter_cmd})"))
        else:
            checks.append(
                CheckItem(
                    "flutter",
                    "fail",
                    "Flutter executable not found",
                    fix="Add flutter to PATH or set `[toolchains].flutter_bin` in `build/local.toml`.",
                )
            )

        if plan.java_home and (plan.java_home / "bin" / "java").is_file():
            checks.append(CheckItem("jdk", "ok", f"JDK found ({plan.java_home})"))
        else:
            checks.append(
                CheckItem(
                    "jdk",
                    "fail",
                    "JDK 17 not found",
                    fix="Set JAVA_HOME or `[toolchains].java_home` in `build/local.toml`.",
                )
            )

    # 4. Signing (Ed25519 key for bbpack, Android release keystore for APK)
    key_props = REPO_ROOT / "app" / "android" / "key.properties"
    if is_bbpack:
        if plan.bbpack_signing_key and plan.bbpack_signing_key.is_file():
            checks.append(
                CheckItem(
                    "signing",
                    "ok",
                    "Ed25519 bbpack signing key configured",
                    {"bbpack_signing_key_configured": True},
                )
            )
        elif plan.accel_backend != "none":
            checks.append(
                CheckItem(
                    "signing",
                    "fail",
                    "Ed25519 signing key required for .bbpack with accelerator artifacts",
                    {"bbpack_signing_key_configured": False},
                    fix="Pass `--bbpack-signing-key <key.pem>`, set `BELLBIRD_BBPACK_SIGNING_KEY`, or configure `[signing].bbpack_signing_key` in `build/local.toml`.",
                )
            )
        else:
            checks.append(
                CheckItem(
                    "signing",
                    "ok",
                    "bbpack CPU-only mode (Ed25519 signing key optional)",
                    {"bbpack_signing_key_configured": False},
                )
            )
    elif key_props.is_file():
        cert_sha = _expected_keystore_sha256(key_props, plan.java_home)
        if cert_sha:
            checks.append(
                CheckItem(
                    "signing",
                    "ok",
                    f"Release keystore verified ({cert_sha[:12]}...)",
                    {"key_properties": str(key_props), "cert_sha256": cert_sha},
                )
            )
        else:
            checks.append(
                CheckItem(
                    "signing",
                    "fail",
                    "key.properties exists but keystore/alias/keytool verification failed",
                    {"key_properties": str(key_props)},
                    fix="Verify storeFile/storePassword/keyAlias in `app/android/key.properties`.",
                )
            )
    elif plan.require_release_keystore and not plan.allow_debug_sign:
        checks.append(
            CheckItem(
                "signing",
                "fail",
                "Release signing config missing (app/android/key.properties)",
                fix="Run `./scripts/gen-release-keystore.sh` (or pass `--allow-debug-sign` for local test builds).",
            )
        )
    else:
        checks.append(
            CheckItem("signing", "warn", "No release keystore; debug signing allowed by flag")
        )

    # 5. Clean staging slots in app/android/app/src/main/assets
    if is_bbpack:
        checks.append(CheckItem("staging_clean", "ok", "bbpack mode (isolated temp staging; app/ untouched)"))
    else:
        assets_dir = REPO_ROOT / "app" / "android" / "app" / "src" / "main" / "assets"
        dirty_assets: List[str] = []
        if assets_dir.is_dir():
            for p in sorted(assets_dir.iterdir()):
                if p.name.endswith(".qtts") or p.name in ("accel", "htp"):
                    dirty_assets.append(p.name)
        if dirty_assets:
            checks.append(
                CheckItem(
                    "staging_clean",
                    "fail",
                    f"Pre-existing staged assets in app assets/: {dirty_assets}",
                    {"dirty_assets": dirty_assets},
                    fix=f"Move or delete {dirty_assets} inside `{assets_dir}` before running build-apk.py.",
                )
            )
        else:
            checks.append(CheckItem("staging_clean", "ok", "App assets/ staging directory is clean"))

    # 6. Model .qtts
    if is_core:
        checks.append(
            CheckItem(
                "model_qtts",
                "ok",
                "Core APK mode (no bundled .qtts; uses .bbpack or local storage)",
            )
        )
    elif plan.model_qtts:
        if plan.model_qtts.is_file():
            try:
                qtts_info = inspect_qtts_header(plan.model_qtts)
                if plan.require_voice_cloning and not qtts_info.has_encoder:
                    checks.append(
                        CheckItem(
                            "model_qtts",
                            "fail",
                            f"Model {plan.model_qtts.name} has encoder stripped, but profile requires voice cloning",
                            {
                                "path": str(plan.model_qtts),
                                "model_fp": qtts_info.model_fp,
                                "has_encoder": False,
                            },
                            fix="Repack with `qtts_packer.cli pack --keep-encoder` or pass `--model /path/to/voxcpm2_with_enc.qtts`.",
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "model_qtts",
                            "ok",
                            f"{plan.model_qtts.name} ({qtts_info.size_bytes / (1024**3):.2f} GiB, fp={qtts_info.model_fp[:12]}..., cloning={'yes' if qtts_info.has_encoder else 'no'})",
                            {
                                "path": str(plan.model_qtts),
                                "size_bytes": qtts_info.size_bytes,
                                "model_fp": qtts_info.model_fp,
                                "model_arch": qtts_info.model_arch,
                                "has_encoder": qtts_info.has_encoder,
                            },
                        )
                    )
            except Exception as exc:
                checks.append(
                    CheckItem(
                        "model_qtts",
                        "fail",
                        f"Invalid .qtts file {plan.model_qtts}: {exc}",
                        fix="Verify the .qtts file was packed with `tools/qtts-packer`.",
                    )
                )
        else:
            checks.append(
                CheckItem(
                    "model_qtts",
                    "fail",
                    f"Model .qtts not found: {plan.model_qtts}",
                    fix="Pass `--model /path/to/voxcpm2_with_enc.qtts` or set `[paths.by_profile.<id>].qtts` in `build/local.toml`.",
                )
            )
    elif is_bbpack:
        checks.append(
            CheckItem(
                "model_qtts",
                "fail",
                f"bbpack mode requires a .qtts model, but profile '{plan.profile_id}' has none configured",
                fix="Pass `--model /path/to/model.qtts` or choose a model profile (e.g. `voxcpm2-npu-v79`).",
            )
        )
    else:
        checks.append(CheckItem("model_qtts", "ok", "Shell profile (no bundled .qtts)"))

    # 7. Accelerator plugin, runtime libs, and HTP graphs
    if plan.accel_backend != "none":
        # 7a. Runtime libs (Core + All-in-One only; bbpack is pure data)
        if is_bbpack:
            checks.append(
                CheckItem(
                    "accel_runtime_libs",
                    "ok",
                    "bbpack mode (runtime .so bundled in Core APK)",
                )
            )
        elif plan.runtime_libs_dir and (plan.runtime_libs_dir.exists() or plan.runtime_libs_dir.is_symlink()):
            try:
                disc = discover_runtime_libs(
                    plan.runtime_libs_dir,
                    plan.required_runtime_libs,
                    plan.optional_arch_runtime_libs,
                    stop_at=REPO_ROOT,
                )
            except Exception as exc:
                checks.append(
                    CheckItem(
                        "accel_runtime_libs",
                        "fail",
                        f"Unsafe runtime libs directory {plan.runtime_libs_dir}: {exc}",
                        {"dir": str(plan.runtime_libs_dir)},
                        fix="Ensure runtime_libs_dir and all .so files are direct regular files (no symlinks).",
                    )
                )
            else:
                if disc.required_missing:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "fail",
                            f"Missing runtime libs in {plan.runtime_libs_dir}: {disc.required_missing}",
                            {"dir": str(plan.runtime_libs_dir), "missing": disc.required_missing},
                            fix=f"Place {disc.required_missing} into `{plan.runtime_libs_dir}` or pass `--runtime-libs-dir`.",
                        )
                    )
                elif disc.incomplete_arch_pairs:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "fail",
                            f"Incomplete Hexagon Stub/Skel pair(s) in {plan.runtime_libs_dir}: {disc.incomplete_arch_pairs}",
                            {
                                "dir": str(plan.runtime_libs_dir),
                                "incomplete_arch_pairs": disc.incomplete_arch_pairs,
                            },
                            fix="Provide both libQnnHtpV<N>Stub.so and libQnnHtpV<N>Skel.so for every bundled Hexagon arch.",
                        )
                    )
                elif plan.optional_arch_runtime_libs and not disc.detected_hexagon_arches:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "fail",
                            f"No Hexagon Stub/Skel arch pair found in {plan.runtime_libs_dir}",
                            {
                                "dir": str(plan.runtime_libs_dir),
                                "required_libs": disc.required_present,
                                "optional_libs_absent": disc.optional_missing,
                            },
                            fix=(
                                f"Place at least one Hexagon Stub+Skel pair (e.g. libQnnHtpV79Stub.so + "
                                f"libQnnHtpV79Skel.so) into `{plan.runtime_libs_dir}` or pass `--runtime-libs-dir`."
                            ),
                        )
                    )
                elif plan.optional_arch_runtime_libs:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "ok",
                            (
                                f"Universal QNN runtime ready: {len(disc.required_present)} common + "
                                f"{len(disc.optional_present)} arch libs ({', '.join(disc.detected_hexagon_arches)})"
                            ),
                            {
                                "dir": str(plan.runtime_libs_dir),
                                "required_libs": disc.required_present,
                                "optional_libs_present": disc.optional_present,
                                "optional_libs_absent": disc.optional_missing,
                                "detected_hexagon_arches": disc.detected_hexagon_arches,
                                "libs": disc.staged_libs,
                            },
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "ok",
                            f"All {len(disc.required_present)} QNN/ORT runtime libs present",
                            {"dir": str(plan.runtime_libs_dir), "libs": disc.staged_libs},
                        )
                    )
        else:
            checks.append(
                CheckItem(
                    "accel_runtime_libs",
                    "fail",
                    f"Runtime libs dir not found: {plan.runtime_libs_dir}",
                    fix="Pass `--runtime-libs-dir /path/to/qnn-libs` or configure `build/local.toml`.",
                )
            )

        # 7b. Plugin build capability / prebuilt (Core + All-in-One only)
        if is_bbpack:
            checks.append(
                CheckItem(
                    "accel_plugin",
                    "ok",
                    "bbpack mode (plugin .so bundled in Core APK)",
                )
            )
        elif plan.plugin_mode == "prebuilt":
            if plan.prebuilt_plugin_so and plan.prebuilt_plugin_so.is_file():
                checks.append(
                    CheckItem("accel_plugin", "ok", f"Prebuilt plugin: {plan.prebuilt_plugin_so}")
                )
            else:
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "fail",
                        "plugin_mode=prebuilt but plugin .so not found",
                        fix="Pass `--plugin-so /path/to/libvoice_plugin_qnn.so` or use `plugin_mode = \"auto\"`.",
                    )
                )
        else:
            ort_hdr = plan.ort_headers_dir / "onnxruntime_cxx_api.h" if plan.ort_headers_dir else None
            if ort_hdr and ort_hdr.is_file():
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "ok",
                        f"Will compile ABI v3 libvoice_plugin_qnn.so using headers at {plan.ort_headers_dir}",
                        {"ort_headers_dir": str(plan.ort_headers_dir)},
                    )
                )
            elif plan.fetch_ort_headers:
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "ok",
                        f"Will fetch ORT {plan.ort_aar_version} headers from Maven Central and compile ABI v3 plugin",
                    )
                )
            else:
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "fail",
                        "ONNX Runtime C/C++ headers (onnxruntime_cxx_api.h) not configured",
                        fix="Pass `--ort-headers-dir <dir>`, set `[toolchains].ort_headers_dir` in `build/local.toml`, or pass `--fetch-ort-headers`.",
                    )
                )

        # 7c. HTP graphs + IR version inspection (bbpack + All-in-One only; Core skips graphs)
        if is_core:
            checks.append(
                CheckItem(
                    "accel_graphs",
                    "ok",
                    "Core APK mode (NPU graphs provided by .bbpack archive)",
                )
            )
        else:
            found_graphs, missing_sgs = find_subgraph_artifacts(plan.graph_dirs, plan.subgraphs)
            if plan.quantization_plan and not missing_sgs:
                try:
                    _verify_recipe_inputs(plan.quantization_plan, plan.model_qtts, found_graphs)
                    checks.append(CheckItem("recipe", "ok", f"Verified locked inputs for {plan.recipe}"))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    checks.append(CheckItem("recipe", "fail", str(exc)))
            if missing_sgs:
                checks.append(
                    CheckItem(
                        "accel_graphs",
                        "fail",
                        f"Missing compiled HTP subgraphs: {missing_sgs}",
                        {"searched_dirs": [str(d) for d in plan.graph_dirs], "missing": missing_sgs},
                        fix="Compile via `tools/qnn-locdit-export/compile_htp_offline.py` or pass `--graph-dir <dir>` (repeatable).",
                    )
                )
            else:
                compiler = _import_compile_htp_offline()
                ir_over: List[str] = []
                sg_summary: Dict[str, Any] = {}
                total_graph_bytes = 0
                for sg, paths in found_graphs.items():
                    sg_meta = []
                    for p in paths:
                        total_graph_bytes += p.stat().st_size
                        if p.name.endswith(".ctx.onnx"):
                            meta = compiler.inspect_onnx_ctx_file(p)
                            sg_meta.append({"file": p.name, "ir": meta.ir_version, "ep_sdk": list(meta.ep_sdk_versions)})
                            if meta.ir_version > plan.max_ir_version:
                                ir_over.append(f"{p.name}(ir={meta.ir_version})")
                    sg_summary[sg] = sg_meta
                if ir_over and not plan.auto_cap_ir:
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "fail",
                            f"Compiled graph(s) exceed ABI v3 max_ir_version={plan.max_ir_version}: {ir_over}",
                            {"subgraphs": sg_summary},
                            fix="Pass `--auto-cap-ir` (caps staged copies without modifying originals) or re-export with `--ir-version 10`.",
                        )
                    )
                elif ir_over and plan.auto_cap_ir:
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "warn",
                            f"All {len(found_graphs)} subgraphs found ({total_graph_bytes / (1024**3):.2f} GiB); will cap IR<=10 on staged copies for {ir_over}",
                            {"subgraphs": sg_summary},
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "ok",
                            f"All {len(found_graphs)} subgraphs verified IR<={plan.max_ir_version} ({total_graph_bytes / (1024**3):.2f} GiB)",
                            {"subgraphs": sg_summary},
                        )
                    )

    # 8. Optional companion or bundled prosody director model
    if plan.with_prosody or plan.bundle_prosody:
        mode_lbl = "Bundled" if plan.bundle_prosody else "Companion"
        if plan.prosody_qtts and plan.prosody_qtts.is_file():
            pinfo = inspect_qtts_header(plan.prosody_qtts)
            checks.append(
                CheckItem(
                    "prosody_model",
                    "ok",
                    f"{mode_lbl} prosody ready: {plan.prosody_qtts.name} ({pinfo.size_bytes / (1024**2):.1f} MiB, fp={pinfo.model_fp[:12]}...)",
                    {"path": str(plan.prosody_qtts), "model_fp": pinfo.model_fp, "bundled": plan.bundle_prosody},
                )
            )
        else:
            flag_lbl = "--bundle-prosody" if plan.bundle_prosody else "--with-prosody"
            checks.append(
                CheckItem(
                    "prosody_model",
                    "fail",
                    f"{flag_lbl} requested but file not found: {plan.prosody_qtts}",
                    fix="Pass `--prosody-model /path/to/qwen3_0.6b_prosody_q8_prod.qtts` or set `[paths].prosody_qtts` in `build/local.toml`.",
                )
            )

    # 9. Optional ADB device check
    if plan.push:
        online = list_online_adb_devices()
        serial, err = resolve_adb_serial(plan.adb_serial, online)
        if err or not serial:
            checks.append(
                CheckItem(
                    "adb_device",
                    "fail",
                    err or "ADB device unavailable",
                    {"online_devices": online},
                    fix="Pass `--device <serial>` or set `[device].adb_serial` in `build/local.toml`.",
                )
            )
        else:
            installed_vc = query_installed_version_code(serial, plan.package_name)
            if installed_vc is not None and plan.build_number < installed_vc and not plan.allow_downgrade:
                checks.append(
                    CheckItem(
                        "adb_device",
                        "fail",
                        f"Target {serial} has {plan.package_name} versionCode={installed_vc}, but build_number={plan.build_number} would downgrade",
                        {"serial": serial, "installed_version_code": installed_vc},
                        fix=f"Pass `--build-number {installed_vc + 1}` (or `--allow-downgrade` if you intend to uninstall first).",
                    )
                )
            else:
                checks.append(
                    CheckItem(
                        "adb_device",
                        "ok",
                        f"ADB target ready: {serial}" + (f" (installed {plan.package_name} versionCode={installed_vc} -> {plan.build_number})" if installed_vc else ""),
                        {"serial": serial, "installed_version_code": installed_vc},
                    )
                )

    # 6b. Release versionCode canonical & monotonicity check against build/release-manifest.json
    if not is_bbpack:
        derived_vc = release_catalog.derive_version_code_from_tag(plan.version_tag)
        if derived_vc is not None:
            manifest_err: Optional[str] = None
            max_published_vc: Optional[int] = None
            if not release_catalog.MANIFEST.is_file():
                manifest_err = f"Release manifest not found: {release_catalog.MANIFEST}"
            else:
                try:
                    manifest_data = release_catalog._loads_strict_json(
                        release_catalog.MANIFEST.read_text(encoding="utf-8")
                    )
                    max_published_vc = release_catalog.max_published_core_version_code(manifest_data)
                except Exception as exc:
                    manifest_err = f"Failed to parse release manifest {release_catalog.MANIFEST}: {exc}"

            if manifest_err is not None or max_published_vc is None:
                checks.append(
                    CheckItem(
                        "release_version_code",
                        "fail",
                        manifest_err or f"Unable to determine published Core versionCode from {release_catalog.MANIFEST}",
                        {
                            "version_code": plan.build_number,
                            "canonical_version_code": derived_vc,
                            "manifest_path": str(release_catalog.MANIFEST),
                        },
                        fix="Restore a valid `build/release-manifest.json` and run `python3 scripts/release_catalog.py --check`.",
                    )
                )
            else:
                min_required_vc = max(derived_vc, max_published_vc)
                if plan.build_number < min_required_vc and not plan.allow_downgrade:
                    checks.append(
                        CheckItem(
                            "release_version_code",
                            "fail",
                            f"versionCode={plan.build_number} for {plan.version_tag} is lower than required {min_required_vc} "
                            f"(canonical={derived_vc}, published max={max_published_vc})",
                            {
                                "version_code": plan.build_number,
                                "canonical_version_code": derived_vc,
                                "max_published_version_code": max_published_vc,
                            },
                            fix=f"Omit --build-number to auto-derive {derived_vc} (or pass --build-number >= {min_required_vc} / --allow-downgrade).",
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "release_version_code",
                            "ok",
                            f"Release versionCode={plan.build_number} for {plan.version_tag} (canonical={derived_vc}, published max={max_published_vc})",
                            {
                                "version_code": plan.build_number,
                                "canonical_version_code": derived_vc,
                                "max_published_version_code": max_published_vc,
                            },
                        )
                    )

    ok = all(c.status != "fail" for c in checks)
    return ok, checks, qtts_info


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_file_exclusive_nofollow(src: Path, dst: Path) -> None:
    """Copy a direct regular file `src` to `dst` using `O_CREAT | O_EXCL | O_NOFOLLOW`.

    Guarantees that any pre-existing regular file or symlink (including a broken symlink) at `dst`
    causes an immediate `FileExistsError` without modifying, following, or deleting the target.
    """
    _assert_direct_regular_file(src)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(dst), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as out_f:
            fd = -1
            with src.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, 1024 * 1024)
    except Exception:
        if fd >= 0:
            os.close(fd)
        dst.unlink(missing_ok=True)
        raise


def _link_or_copy(src: Path, dst: Path) -> None:
    _assert_direct_regular_file(src)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing staged file: {dst}")
    try:
        os.link(src, dst)
    except OSError:
        _copy_file_exclusive_nofollow(src, dst)


def stage_jni_libraries(
    jnilibs_dir: Path,
    plugin_so: Path,
    runtime_libs_dir: Path,
    required_runtime_libs: Sequence[str],
    *,
    optional_arch_runtime_libs: Sequence[str] = (),
    stop_at: Optional[Path] = None,
) -> List[Path]:
    """Exclusively stage accelerator plugin and runtime `.so` files into `jnilibs_dir`.

    Validates all basenames, rejects symlinks on source/destination paths and ancestor dirs,
    resolves present `optional_arch_runtime_libs` (enforcing Stub+Skel pair completeness),
    uses atomic `O_CREAT | O_EXCL | O_NOFOLLOW`, and rolls back ONLY files exclusively created
    by this call if any later file fails (never modifying or deleting pre-existing files or symlinks).
    """
    _assert_no_symlink_in_path(jnilibs_dir, stop_at=stop_at, label="jniLibs directory")
    validate_so_basename(plugin_so.name)
    _assert_direct_regular_file(plugin_so)

    disc = discover_runtime_libs(
        runtime_libs_dir,
        required_runtime_libs,
        optional_arch_runtime_libs,
        stop_at=stop_at,
    )
    if disc.required_missing:
        raise FileNotFoundError(
            f"Missing required runtime library(s) in {runtime_libs_dir}: {disc.required_missing}"
        )
    if disc.incomplete_arch_pairs:
        raise ValueError(
            f"Incomplete Hexagon Stub/Skel pair(s) in {runtime_libs_dir}: {disc.incomplete_arch_pairs}"
        )
    if optional_arch_runtime_libs and not disc.detected_hexagon_arches:
        raise FileNotFoundError(
            f"No complete Hexagon Stub/Skel arch pair found in {runtime_libs_dir}"
        )

    validated_libs: List[Tuple[str, Path]] = []
    seen_names: set[str] = {plugin_so.name}
    for lib_name in disc.staged_libs:
        validate_so_basename(lib_name)
        if lib_name in seen_names:
            raise ValueError(f"Duplicate JNI library basename: {lib_name!r}")
        seen_names.add(lib_name)
        src_lib = runtime_libs_dir / lib_name
        _assert_direct_regular_file(src_lib)
        validated_libs.append((lib_name, src_lib))

    jnilibs_dir.mkdir(parents=True, exist_ok=True)
    _assert_non_symlink_dir(jnilibs_dir)

    owned_created: List[Path] = []
    try:
        dst_plugin = jnilibs_dir / plugin_so.name
        _copy_file_exclusive_nofollow(plugin_so, dst_plugin)
        owned_created.append(dst_plugin)

        for lib_name, src_lib in validated_libs:
            dst_lib = jnilibs_dir / lib_name
            _copy_file_exclusive_nofollow(src_lib, dst_lib)
            owned_created.append(dst_lib)
    except Exception:
        for created in reversed(owned_created):
            created.unlink(missing_ok=True)
        raise

    return owned_created


def audit_core_apk_zip(
    apk_path: Path,
    *,
    accel_backend: str = "none",
    required_runtime_libs: Sequence[str] = (),
) -> None:
    """Audit a final signed `--mode core` APK ZIP to guarantee zero model/graph contamination and
    presence of expected lightweight accelerator `.so` runtime/plugin libraries."""
    validated_backend = validate_accel_backend_id(accel_backend)
    with zipfile.ZipFile(apk_path, "r") as zf:
        entries = zf.namelist()
    contaminated: List[str] = []
    for name in entries:
        low = name.lower()
        if (
            low.endswith(".qtts")
            or low.endswith(".qtts.bin")
            or low.endswith(".ctx.onnx")
            or (".ctx_" in low and low.endswith(".bin"))
            or low.startswith("assets/accel/")
            or low.startswith("assets/htp/")
            or low.startswith("assets/voices/")
            or low.startswith("assets/prosody/")
        ):
            contaminated.append(name)
    if contaminated:
        raise RuntimeError(
            f"Release gate FAILED: Core APK contains forbidden heavy model/accel assets: {contaminated}"
        )

    if validated_backend != "none":
        entry_set = set(entries)
        expected_libs = [f"lib/arm64-v8a/libvoice_plugin_{validated_backend}.so"] + [
            f"lib/arm64-v8a/{lib}" for lib in required_runtime_libs
        ]
        missing_libs = [lib for lib in expected_libs if lib not in entry_set]
        if missing_libs:
            raise RuntimeError(
                f"Release gate FAILED: Core APK missing expected accelerator libraries: {missing_libs}"
            )


def _fetch_ort_headers(version: str, cache_dir: Path) -> Path:
    hdr_dir = cache_dir / "headers"
    if (hdr_dir / "onnxruntime_cxx_api.h").is_file():
        return hdr_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    aar_path = cache_dir / f"onnxruntime-android-qnn-{version}.aar"
    url = (
        f"https://repo1.maven.org/maven2/com/microsoft/onnxruntime/"
        f"onnxruntime-android-qnn/{version}/onnxruntime-android-qnn-{version}.aar"
    )
    print(f"==> Downloading ORT Android QNN {version} headers from Maven Central...", flush=True)
    urllib.request.urlretrieve(url, aar_path)
    with zipfile.ZipFile(aar_path, "r") as zf:
        for member in zf.namelist():
            if member.startswith("headers/") and not member.endswith("/"):
                rel = Path(member)
                if ".." in rel.parts:
                    continue
                target = cache_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
    if not (hdr_dir / "onnxruntime_cxx_api.h").is_file():
        raise RuntimeError(f"Extracted AAR missing headers/onnxruntime_cxx_api.h: {aar_path}")
    return hdr_dir


def _run(cmd: Sequence[str], *, cwd: Path = REPO_ROOT, env: Optional[Dict[str, str]] = None, label: str = "") -> None:
    if label:
        print(f"==> {label}", flush=True)
    subprocess.run(list(cmd), cwd=str(cwd), env=env, check=True)


def _verify_apk_release_gates(
    *,
    apk_path: Path,
    zipalign: Path,
    apksigner: Path,
    aapt2: Path,
    base_env: Dict[str, str],
    key_props: Optional[Path],
    java_home: Optional[Path],
    require_16kb_align: bool,
    allow_debug_sign: bool,
    forbid_permissions: Sequence[str],
    expected_version_code: Optional[int] = None,
    expected_version_name: Optional[str] = None,
) -> Tuple[str, List[str]]:
    if require_16kb_align:
        _run([str(zipalign), "-c", "-P", "16", "4", str(apk_path)], env=base_env)

    sig_res = subprocess.run(
        [str(apksigner), "verify", "--print-certs", str(apk_path)],
        capture_output=True,
        text=True,
        env=base_env,
        check=True,
    )
    cert_out = sig_res.stdout
    if "CN=Android Debug" in cert_out and not allow_debug_sign:
        raise RuntimeError(
            "Refusing debug-signed APK (CN=Android Debug). Configure key.properties or pass --allow-debug-sign."
        )
    m_sha = re.search(
        r"^(?:V\d+(?:\.\d+)?\s+)?Signer(?:\s+(?:#1|\([^)\n]*\))|:)\s+certificate SHA-256 digest:\s*([0-9a-fA-F:]{64,95})\s*$",
        cert_out,
        flags=re.MULTILINE,
    )
    raw_sha = m_sha.group(1).replace(":", "").lower() if m_sha else ""
    actual_cert_sha = raw_sha if len(raw_sha) == 64 else ""
    if key_props and key_props.is_file() and not allow_debug_sign:
        expected_sha = _expected_keystore_sha256(key_props, java_home)
        if expected_sha and actual_cert_sha != expected_sha:
            raise RuntimeError(
                f"APK signer SHA-256 mismatch: expected={expected_sha}, actual={actual_cert_sha} "
                f"(apksigner stdout={cert_out.strip()!r})"
            )

    perm_dump = subprocess.run(
        [str(aapt2), "dump", "permissions", str(apk_path)],
        capture_output=True,
        text=True,
        env=base_env,
        check=True,
    ).stdout
    declared_perms = re.findall(r"uses-permission(?:-[a-z0-9-]+)?:\s+name='([^']+)'", perm_dump)
    for forbidden in forbid_permissions:
        if forbidden in declared_perms:
            raise RuntimeError(f"Release gate FAILED: forbidden permission '{forbidden}' present in APK!")

    if expected_version_code is not None or expected_version_name is not None:
        badging = subprocess.run(
            [str(aapt2), "dump", "badging", str(apk_path)],
            capture_output=True,
            text=True,
            env=base_env,
            check=True,
        ).stdout
        m_vc = re.search(r"versionCode='(\d+)'", badging)
        m_vn = re.search(r"versionName='([^']*)'", badging)
        actual_vc = int(m_vc.group(1)) if m_vc else None
        actual_vn = m_vn.group(1) if m_vn else None
        if expected_version_code is not None and actual_vc != expected_version_code:
            raise RuntimeError(
                f"Release gate FAILED: APK versionCode mismatch (expected={expected_version_code}, actual={actual_vc})"
            )
        if expected_version_name is not None and actual_vn != expected_version_name:
            raise RuntimeError(
                f"Release gate FAILED: APK versionName mismatch (expected={expected_version_name!r}, actual={actual_vn!r})"
            )

    return actual_cert_sha, declared_perms


def build_bbpack_archive(
    *,
    pack_id: str,
    model_id: str,
    pack_version: str,
    target_arch: str,
    min_app_version_code: int,
    out_bbpack: Path,
    model_qtts: Path,
    model_asset_name: str,
    accel_backend: str = "none",
    accel_bundle_dir: Optional[Path] = None,
    qnn_sdk_version: str = "",
    voices_dir: Optional[Path] = None,
    prosody_qtts: Optional[Path] = None,
    signing_key: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build and optionally Ed25519-sign a `.bbpack` archive via `scripts/bbpack.py`."""
    accel_backend = validate_accel_backend_id(accel_backend)
    _assert_direct_regular_file(model_qtts)
    if accel_backend != "none" and (signing_key is None or not signing_key.is_file()):
        raise ValueError(
            "Ed25519 signing key is required to build a .bbpack with accelerator artifacts"
        )
    if not model_asset_name or "/" in model_asset_name or "\\" in model_asset_name or not model_asset_name.endswith(".qtts"):
        raise ValueError(f"Invalid model_asset_name for .bbpack: {model_asset_name!r}")

    stage_root = Path(tempfile.mkdtemp(prefix="bellbird-bbpack-stage-"))
    try:
        cmd: List[str] = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bbpack.py"),
            "pack",
            "--output",
            str(out_bbpack),
            "--pack-id",
            pack_id,
            "--model-id",
            model_id,
            "--pack-version",
            pack_version,
            "--target-arch",
            target_arch,
            "--accel-backend",
            accel_backend,
            "--qnn-sdk-version",
            qnn_sdk_version,
            "--min-app-version-code",
            str(min_app_version_code),
            "--model",
            str(model_qtts),
            "--model-file",
            model_asset_name,
        ]
        if accel_backend != "none" and accel_bundle_dir is not None:
            cmd.extend(["--accel-dir", str(accel_bundle_dir)])

        if voices_dir is not None and (voices_dir.exists() or voices_dir.is_symlink()):
            anchors = _collect_builtin_voice_anchors(voices_dir)
            if anchors:
                voices_stage = stage_root / "voices"
                voices_stage.mkdir(parents=True, exist_ok=True)
                for p in anchors:
                    _link_or_copy(p, voices_stage / p.name)
                cmd.extend(["--voices-dir", str(voices_stage)])

        if prosody_qtts is not None and (prosody_qtts.exists() or prosody_qtts.is_symlink()):
            _assert_direct_regular_file(prosody_qtts)
            prosody_stage = stage_root / "prosody"
            prosody_stage.mkdir(parents=True, exist_ok=True)
            bundled_name = (
                prosody_qtts.name if prosody_qtts.name.endswith(".qtts.bin") else f"{prosody_qtts.stem}.qtts.bin"
            )
            _link_or_copy(prosody_qtts, prosody_stage / bundled_name)
            cmd.extend(["--prosody-dir", str(prosody_stage)])

        pack_env = os.environ.copy()
        if signing_key is not None and signing_key.is_file():
            # Pass signing key via environment so the private key path never enters argv/logs.
            pack_env["BELLBIRD_BBPACK_SIGNING_KEY"] = str(signing_key)
        else:
            pack_env.pop("BELLBIRD_BBPACK_SIGNING_KEY", None)

        out_bbpack.parent.mkdir(parents=True, exist_ok=True)
        _run(cmd, env=pack_env, label=f"Packing .bbpack archive ({out_bbpack.name})")

        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import bbpack as bbpack_mod  # type: ignore

        pub_hex: Optional[str] = None
        if signing_key is not None and signing_key.is_file():
            pub_hex = bbpack_mod.public_key_hex_from_private_key(signing_key)

        verify_info = bbpack_mod.verify_bbpack(
            out_bbpack,
            public_key_hex=pub_hex,
            require_signature=(accel_backend != "none"),
        )
        return {
            "pack_id": verify_info["packId"],
            "model_id": verify_info["modelId"],
            "model_file": verify_info["modelFile"],
            "min_app_version_code": verify_info["minAppVersionCode"],
            "signed": verify_info["signed"],
            "file_count": verify_info["fileCount"],
            "apk_sha256": _sha256_file(out_bbpack),
            "apk_size_bytes": out_bbpack.stat().st_size,
        }
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def execute_build(plan: ResolvedPlan, qtts_info: Optional[QttsInfo]) -> Dict[str, Any]:
    is_core = plan.mode == "core"
    is_bbpack = plan.mode == "bbpack"

    base_env = os.environ.copy()
    bt: Optional[Path] = None
    zipalign: Optional[Path] = None
    apksigner: Optional[Path] = None
    aapt2: Optional[Path] = None
    if not is_bbpack:
        assert plan.android_sdk is not None
        assert plan.java_home is not None
        assert plan.android_ndk is not None
        assert plan.flutter_cmd is not None
        bt = _find_build_tools(plan.android_sdk)
        assert bt is not None
        zipalign = bt / "zipalign"
        apksigner = bt / "apksigner"
        aapt2 = bt / "aapt2"
        base_env["ANDROID_HOME"] = str(plan.android_sdk)
        base_env["ANDROID_SDK_ROOT"] = str(plan.android_sdk)
        base_env["ANDROID_NDK_HOME"] = str(plan.android_ndk)
        base_env["ANDROID_API"] = str(plan.android_api)
        base_env["JAVA_HOME"] = str(plan.java_home)
        path_parts = [str(plan.flutter_cmd.parent), str(plan.java_home / "bin")]
        base_env["PATH"] = f"{':'.join(path_parts)}:{base_env.get('PATH', '')}"
        base_env["RUSTC_WRAPPER"] = ""
        base_env["CARGO_TARGET_DIR"] = str(plan.cargo_target_dir)
        base_env["CARGO_BUILD_JOBS"] = str(plan.cargo_build_jobs)
        base_env["RAYON_NUM_THREADS"] = str(plan.cargo_build_jobs)
        base_env["VOICE_BACKEND"] = plan.voice_backend

    assets_dir = REPO_ROOT / "app" / "android" / "app" / "src" / "main" / "assets"
    jnilibs_dir = REPO_ROOT / "app" / "android" / "app" / "src" / "main" / "jniLibs" / "arm64-v8a"
    built_apk = REPO_ROOT / "app" / "build" / "app" / "outputs" / "flutter-apk" / "app-release.apk"

    staged_files: List[Path] = []
    staged_dirs: List[Path] = []
    work_dir = Path(tempfile.mkdtemp(prefix=f"bellbird-build-{plan.profile_id}-"))

    try:
        # Step 1: Build core native engine + JNI bridge (All-in-One & Core only; bbpack is pure data)
        if is_bbpack:
            print("==> [1/6] Skipping native Rust/JNI build (--mode bbpack)", flush=True)
        elif not plan.skip_native:
            _run(
                [str(REPO_ROOT / "app" / "scripts" / "build_native.sh")],
                env=base_env,
                label=f"[1/6] Building libvoice_engine.so + libvoice_jni.so ({plan.voice_backend})",
            )
        else:
            print("==> [1/6] Skipping native rebuild (--skip-native)", flush=True)

        # Step 2: Prepare ABI v3 accelerator plugin & verify compliance (All-in-One & Core only)
        plugin_so: Optional[Path] = None
        if plan.accel_backend != "none" and not is_bbpack:
            if plan.plugin_mode == "prebuilt":
                assert plan.prebuilt_plugin_so is not None
                plugin_so = plan.prebuilt_plugin_so
            else:
                assert plan.runtime_libs_dir is not None
                ort_hdrs = plan.ort_headers_dir
                if not ort_hdrs or not (ort_hdrs / "onnxruntime_cxx_api.h").is_file():
                    if not plan.fetch_ort_headers:
                        raise RuntimeError("Missing ORT headers; pass --ort-headers-dir or --fetch-ort-headers")
                    ort_hdrs = _fetch_ort_headers(
                        plan.ort_aar_version,
                        Path(tempfile.gettempdir()) / f"bellbird-ort-android-{plan.ort_aar_version}",
                    )
                plugin_out_dir = work_dir / "plugins" / "arm64-v8a"
                plugin_env = base_env.copy()
                plugin_env["ORT_HEADERS_DIR"] = str(ort_hdrs)
                plugin_env["ORT_LIBS_DIR"] = str(plan.runtime_libs_dir)
                plugin_env["OUT_DIR"] = str(plugin_out_dir)
                _run(
                    [str(REPO_ROOT / "plugins" / f"voice-plugin-{plan.accel_backend}" / "build.sh")],
                    env=plugin_env,
                    label=f"[2/6] Building ABI v3 libvoice_plugin_{plan.accel_backend}.so",
                )
                plugin_so = plugin_out_dir / f"libvoice_plugin_{plan.accel_backend}.so"

            _run(
                ["cargo", "run", "-p", "voice-cli", "--", "verify-plugin", str(plugin_so)],
                env={**base_env, "CARGO_TARGET_DIR": str(REPO_ROOT / "target")},
                label=f"[2/6] Auditing {plugin_so.name} with voice-cli verify-plugin",
            )

        # Step 2.5: Optional Full-NPU slim .qtts pruning (All-in-One & bbpack only; Core has no .qtts)
        effective_model_qtts = None if is_core else plan.model_qtts
        if is_core:
            qtts_info = None
        elif plan.recipe and plan.model_qtts and (
            _sha256_file(plan.model_qtts) == model_recipe.resolve(plan.recipe)[1]["slim_sha256"]
        ):
            # Exact reference asset, already pruned. Re-verified before packaging.
            _assert_direct_regular_file(plan.model_qtts)
        elif plan.slim_npu and plan.model_qtts is not None:
            if plan.accel_backend == "none":
                raise ValueError("slim_npu=true requires a Full-NPU accel backend")
            _assert_direct_regular_file(plan.model_qtts)
            packer_dir = str(REPO_ROOT / "tools" / "qtts-packer")
            if packer_dir not in sys.path:
                sys.path.insert(0, packer_dir)
            from prune_npu_slim import prune_qtts_for_full_npu  # type: ignore

            slim_dst = work_dir / f"{plan.model_qtts.stem}.npu_slim.qtts"
            print(
                f"==> [2.5/6] Pruning redundant CPU weights for Full-NPU slim .qtts ({plan.model_qtts.name})...",
                flush=True,
            )
            prune_res = prune_qtts_for_full_npu(
                plan.model_qtts,
                slim_dst,
                quantize_embed_q8=plan.quantize_embed_q8,
            )
            print(
                f"    Pruned {prune_res['pruned_tensors']}/{prune_res['src_tensors']} tensors: "
                f"{prune_res['src_bytes'] / (1024**2):.1f} MiB -> {prune_res['dst_bytes'] / (1024**2):.1f} MiB "
                f"(saved {prune_res['saved_bytes'] / (1024**2):.1f} MiB, fp={prune_res['fingerprint'][:12]}...)",
                flush=True,
            )
            effective_model_qtts = slim_dst
            qtts_info = inspect_qtts_header(effective_model_qtts)

        recipe_receipt = None
        # Step 3: Prepare accel bundle & emit accel_bundle_manifest.json (All-in-One & bbpack only)
        bundle_stage_dir = work_dir / "accel-bundle"
        if plan.accel_backend != "none" and not is_core:
            assert qtts_info is not None
            bundle_stage_dir.mkdir(parents=True, exist_ok=True)
            found_graphs, missing_sgs = find_subgraph_artifacts(plan.graph_dirs, plan.subgraphs)
            if missing_sgs:
                raise FileNotFoundError(f"Missing HTP subgraphs: {missing_sgs}")
            compiler = _import_compile_htp_offline()
            need_cap: List[Path] = []
            for sg, paths in found_graphs.items():
                for src in paths:
                    dst = bundle_stage_dir / src.name
                    if src.name.endswith(".ctx.onnx"):
                        meta = compiler.inspect_onnx_ctx_file(src)
                        if meta.ir_version > plan.max_ir_version:
                            if not plan.auto_cap_ir:
                                raise ValueError(
                                    f"{src.name} has ir_version={meta.ir_version} > {plan.max_ir_version}; pass --auto-cap-ir"
                                )
                            _copy_file_exclusive_nofollow(src, dst)
                            need_cap.append(dst)
                            continue
                    _link_or_copy(src, dst)

            if need_cap:
                py_onnx = str(plan.python_onnx or sys.executable)
                cap_code = (
                    "import pathlib, sys; "
                    f"sys.path.insert(0, {str(REPO_ROOT / 'tools' / 'qnn-locdit-export')!r}); "
                    "import compile_htp_offline as c; "
                    f"paths = {[str(p) for p in need_cap]!r}; "
                    f"max_ir = {plan.max_ir_version}; "
                    "[print(p, 'capped=', c.cap_ir_version(pathlib.Path(p), max_ir)) for p in paths]"
                )
                _run(
                    [py_onnx, "-c", cap_code],
                    env=base_env,
                    label=f"[3/6] Capping ONNX header ir_version <= {plan.max_ir_version} on staged copies",
                )

            _run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "qnn-locdit-export" / "compile_htp_offline.py"),
                    "--arch",
                    plan.hexagon_arch,
                    *(["--profile", plan.profile_id] if plan.recipe else []),
                    "--out-dir",
                    str(bundle_stage_dir),
                    "--model-fp",
                    qtts_info.model_fp,
                    "--opt-mode",
                    plan.opt_mode,
                    "--ir-version",
                    str(plan.max_ir_version),
                    "--subgraphs",
                    *plan.subgraphs,
                    "--emit-bundle-manifest-only",
                ],
                env=base_env,
                label=f"[3/6] Emitting accel_bundle_manifest.json (fp={qtts_info.model_fp[:12]}...)",
            )

            if plan.recipe:
                recipe_receipt = model_recipe.pack_metadata(plan.recipe, plan.graph_dirs[0], plan.quantization_plan)
                spec, lock = recipe_receipt["recipe"], recipe_receipt["lock"]
                manifest = json.loads((bundle_stage_dir / "accel_bundle_manifest.json").read_text())
                model_recipe.verify_files(lock["files"], {
                    p.name: p for p in bundle_stage_dir.iterdir() if p.suffix in (".bin", ".onnx")
                })
                if (qtts_info.model_fp != lock["model_fp"]
                        or model_recipe.digest(effective_model_qtts) != lock["slim_sha256"]
                        or manifest["compile_options"]["lm_max_seq"] != spec["kv_length"]
                        or manifest["runtime_compat"]["qnn_sdk_version"] != lock["qnn_sdk_version"]):
                    raise ValueError("Staged model or QNN settings do not match the recipe")

        prosody_bundled_fp: Optional[str] = None
        effective_runtime_libs: List[str] = []
        bundled_hexagon_arches: List[str] = []
        key_props = REPO_ROOT / "app" / "android" / "key.properties"

        if is_bbpack:
            assert effective_model_qtts is not None
            if plan.bundle_prosody and plan.prosody_qtts is not None:
                prosody_bundled_fp = inspect_qtts_header(plan.prosody_qtts).model_fp
            qnn_sdk_version = ""
            manifest_path = bundle_stage_dir / "accel_bundle_manifest.json"
            if plan.accel_backend != "none" and manifest_path.is_file():
                try:
                    m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                    qnn_sdk_version = str(m_data.get("runtime_compat", {}).get("qnn_sdk_version", "")).strip()
                except (OSError, ValueError, TypeError):
                    qnn_sdk_version = ""
            plan.out_dir.mkdir(parents=True, exist_ok=True)
            pack_res = build_bbpack_archive(
                pack_id=plan.package_name,
                model_id=plan.model_id or (qtts_info.model_id if qtts_info else "voxcpm2") or "voxcpm2",
                pack_version=plan.version_tag,
                target_arch=plan.hexagon_arch or "cpu",
                min_app_version_code=plan.min_app_version_code,
                out_bbpack=plan.out_apk,
                model_qtts=effective_model_qtts,
                model_asset_name=plan.model_asset_name,
                accel_backend=plan.accel_backend,
                accel_bundle_dir=bundle_stage_dir if plan.accel_backend != "none" else None,
                qnn_sdk_version=qnn_sdk_version,
                voices_dir=plan.voices_dir,
                prosody_qtts=plan.prosody_qtts if plan.bundle_prosody else None,
                signing_key=plan.bbpack_signing_key,
            )
            actual_cert_sha = ""
            declared_perms = []
            apk_sha256 = pack_res["apk_sha256"]
            apk_size = pack_res["apk_size_bytes"]
            bbpack_signed = bool(pack_res["signed"])
        else:
            # Step 4: Atomically stage assets + jniLibs into app/
            print("==> [4/6] Staging APK assets and native accelerator libraries...", flush=True)
            _assert_no_symlink_in_path(assets_dir, stop_at=REPO_ROOT, label="assets directory")
            _assert_no_symlink_in_path(jnilibs_dir, stop_at=REPO_ROOT, label="jniLibs directory")
            assets_dir.mkdir(parents=True, exist_ok=True)
            jnilibs_dir.mkdir(parents=True, exist_ok=True)

            if effective_model_qtts and not is_core:
                dst_qtts = assets_dir / plan.model_asset_name
                _link_or_copy(effective_model_qtts, dst_qtts)
                staged_files.append(dst_qtts)

            if not is_core and plan.voices_dir is not None and (plan.voices_dir.exists() or plan.voices_dir.is_symlink()):
                anchors = _collect_builtin_voice_anchors(plan.voices_dir)
                if anchors:
                    voices_dst = assets_dir / "voices"
                    if voices_dst.exists():
                        raise FileExistsError(f"Refusing to overwrite pre-existing {voices_dst}")
                    voices_dst.mkdir(parents=True, exist_ok=True)
                    staged_dirs.append(voices_dst)
                    for p in anchors:
                        _link_or_copy(p, voices_dst / p.name)

            if plan.bundle_prosody and not is_core:
                assert plan.prosody_qtts is not None
                prosody_dir = assets_dir / "prosody"
                if prosody_dir.exists():
                    raise FileExistsError(f"Refusing to overwrite pre-existing {prosody_dir}")
                prosody_dir.mkdir(parents=True, exist_ok=True)
                staged_dirs.append(prosody_dir)
                # Store as `.qtts.bin` so Gradle Deflate-compresses it inside the APK (~44 MiB smaller)
                # while ProsodyModelManager streams & validates it once into filesDir/prosody_models/.
                bundled_name = (
                    plan.prosody_qtts.name
                    if plan.prosody_qtts.name.endswith(".qtts.bin")
                    else f"{plan.prosody_qtts.stem}.qtts.bin"
                )
                _link_or_copy(plan.prosody_qtts, prosody_dir / bundled_name)
                prosody_bundled_fp = inspect_qtts_header(plan.prosody_qtts).model_fp

            if plan.accel_backend != "none":
                assert plan.runtime_libs_dir is not None
                assert plugin_so is not None
                if not is_core:
                    accel_root = assets_dir / "accel"
                    accel_dst = accel_root / plan.accel_backend
                    if accel_root.exists():
                        raise FileExistsError(f"Refusing to overwrite pre-existing {accel_root}")
                    accel_dst.mkdir(parents=True, exist_ok=True)
                    staged_dirs.append(accel_root)
                    for item in _iter_direct_regular_files(bundle_stage_dir):
                        _link_or_copy(item, accel_dst / item.name)

                disc = discover_runtime_libs(
                    plan.runtime_libs_dir,
                    plan.required_runtime_libs,
                    plan.optional_arch_runtime_libs,
                    stop_at=REPO_ROOT,
                )
                effective_runtime_libs = disc.staged_libs
                bundled_hexagon_arches = disc.detected_hexagon_arches
                staged_files.extend(
                    stage_jni_libraries(
                        jnilibs_dir=jnilibs_dir,
                        plugin_so=plugin_so,
                        runtime_libs_dir=plan.runtime_libs_dir,
                        required_runtime_libs=plan.required_runtime_libs,
                        optional_arch_runtime_libs=plan.optional_arch_runtime_libs,
                        stop_at=REPO_ROOT,
                    )
                )

            # Step 5: Flutter Release APK build
            assert plan.flutter_cmd is not None
            _run(
                [
                    str(plan.flutter_cmd),
                    "build",
                    "apk",
                    "--release",
                    "--target-platform",
                    "android-arm64",
                    f"--build-name={plan.build_name}",
                    f"--build-number={plan.build_number}",
                    f"--dart-define=BELLBIRD_VERSION={plan.version_tag}",
                ],
                cwd=REPO_ROOT / "app",
                env=base_env,
                label=f"[5/6] Building Release APK ({plan.build_name}, versionCode={plan.build_number})",
            )
            if not built_apk.is_file():
                raise FileNotFoundError(f"Expected Gradle APK not found: {built_apk}")

            plan.out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_apk, plan.out_apk)
            if not plan.keep_gradle_apk:
                built_apk.unlink(missing_ok=True)

            # Step 6: Hard Release Gates (16 KB alignment, signing, QUERY_ALL_PACKAGES / per-profile
            # forbid_permissions, Core ZIP contamination audit, SHA-256)
            print(f"==> [6/6] Running release gates on {plan.out_apk.name}...", flush=True)
            if is_core:
                audit_core_apk_zip(
                    plan.out_apk,
                    accel_backend=plan.accel_backend,
                    required_runtime_libs=effective_runtime_libs,
                )
            assert zipalign is not None and apksigner is not None and aapt2 is not None
            actual_cert_sha, declared_perms = _verify_apk_release_gates(
                apk_path=plan.out_apk,
                zipalign=zipalign,
                apksigner=apksigner,
                aapt2=aapt2,
                base_env=base_env,
                key_props=key_props if key_props.is_file() else None,
                java_home=plan.java_home,
                require_16kb_align=plan.require_16kb_align,
                allow_debug_sign=plan.allow_debug_sign,
                forbid_permissions=plan.forbid_permissions,
                expected_version_code=plan.build_number,
                expected_version_name=plan.build_name,
            )
            apk_sha256 = _sha256_file(plan.out_apk)
            apk_size = plan.out_apk.stat().st_size
            bbpack_signed = False

        (plan.out_dir / "SHA256SUMS.txt").write_text(
            f"{apk_sha256}  {plan.out_apk.name}\n", encoding="utf-8"
        )

        git_rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

        pushed_paths: List[str] = []
        if plan.push:
            online = list_online_adb_devices()
            serial, err = resolve_adb_serial(plan.adb_serial, online)
            if err or not serial:
                raise RuntimeError(err or "No ADB device available for --push")
            remote_apk = f"/sdcard/Download/{plan.out_apk.name}"
            _run(
                ["adb", "-s", serial, "push", str(plan.out_apk), remote_apk],
                env=base_env,
                label=f"Pushing APK to {serial}:{remote_apk}",
            )
            pushed_paths.append(f"{serial}:{remote_apk}")
            if plan.with_prosody:
                assert plan.prosody_qtts is not None
                remote_prosody = f"/sdcard/Download/{plan.prosody_qtts.name}"
                _run(
                    ["adb", "-s", serial, "push", str(plan.prosody_qtts), remote_prosody],
                    env=base_env,
                    label=f"Pushing prosody model to {serial}:{remote_prosody}",
                )
                pushed_paths.append(f"{serial}:{remote_prosody}")

        receipt = {
            "quantization": recipe_receipt,
            "quantization_plan": plan.quantization_plan,
            "git_rev": git_rev,
            "mode": plan.mode,
            "package_name": plan.package_name,
            "profile_id": plan.profile_id,
            "version_tag": plan.version_tag,
            "version_name": plan.build_name,
            "version_code": plan.build_number,
            "release_naming": plan.release_naming,
            "is_universal_core": plan.is_universal_core,
            "apk_path": str(plan.out_apk),
            "apk_size_bytes": apk_size,
            "apk_sha256": apk_sha256,
            **({"bbpack_path": str(plan.out_apk), "pack_id": plan.package_name, "min_app_version_code": plan.min_app_version_code, "signed": bbpack_signed, "bbpack_signing_key_configured": bool(plan.bbpack_signing_key)} if is_bbpack else {}),
            "signer_cert_sha256": actual_cert_sha,
            "permissions": declared_perms,
            "accel_backend": plan.accel_backend,
            "target_tag": plan.target_tag,
            "bundled_runtime_libs": effective_runtime_libs,
            "bundled_hexagon_arches": bundled_hexagon_arches,
            "subgraphs": [] if is_core else plan.subgraphs,
            "model_qtts": None if is_core else (str(plan.model_qtts) if plan.model_qtts else None),
            "model_fp": qtts_info.model_fp if qtts_info else None,
            "model_bytes": qtts_info.size_bytes if qtts_info else 0,
            "slim_npu": False if is_core else plan.slim_npu,
            "quantize_embed_q8": False if is_core else plan.quantize_embed_q8,
            "bundle_prosody": plan.bundle_prosody,
            "prosody_fp": prosody_bundled_fp,
            "voice_cloning": qtts_info.has_encoder if qtts_info else False,
            "pushed": pushed_paths,
        }
        (plan.out_dir / "build-receipt.json").write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return receipt
    finally:
        for f in staged_files:
            f.unlink(missing_ok=True)
        for d in staged_dirs:
            shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)


def plan_to_dict(plan: ResolvedPlan) -> Dict[str, Any]:
    return {
        "recipe": plan.recipe,
        "quantization_plan": plan.quantization_plan,
        "mode": plan.mode,
        "package_name": plan.package_name,
        "profile_id": plan.profile_id,
        "profile_name": plan.profile_name,
        "profile_path": str(plan.profile_path),
        "local_config_path": str(plan.local_config_path) if plan.local_config_path else None,
        "version_tag": plan.version_tag,
        "version_name": plan.build_name,
        "version_code": plan.build_number,
        "artifact_name": plan.artifact_name,
        "release_naming": plan.release_naming,
        "release_slug": plan.release_slug,
        "out_apk": str(plan.out_apk),
        "voice_backend": plan.voice_backend,
        "model_qtts": None if plan.mode == "core" else (str(plan.model_qtts) if plan.model_qtts else None),
        "model_asset_name": "" if plan.mode == "core" else plan.model_asset_name,
        "voices_dir": None if plan.mode == "core" else (str(plan.voices_dir) if plan.voices_dir else None),
        "require_voice_cloning": plan.require_voice_cloning,
        "slim_npu": False if plan.mode == "core" else plan.slim_npu,
        "quantize_embed_q8": False if plan.mode == "core" else plan.quantize_embed_q8,
        "accel_backend": plan.accel_backend,
        "target_tag": plan.target_tag,
        "hexagon_arch": plan.hexagon_arch,
        "is_universal_core": plan.is_universal_core,
        "graph_dirs": [] if plan.mode == "core" else [str(d) for d in plan.graph_dirs],
        "subgraphs": [] if plan.mode == "core" else plan.subgraphs,
        "runtime_libs_dir": None if plan.mode == "bbpack" else (str(plan.runtime_libs_dir) if plan.runtime_libs_dir else None),
        "required_runtime_libs": [] if plan.mode == "bbpack" else plan.required_runtime_libs,
        "optional_arch_runtime_libs": [] if plan.mode == "bbpack" else plan.optional_arch_runtime_libs,
        "bbpack_signing_key_configured": bool(plan.bbpack_signing_key),
        "min_app_version_code": plan.min_app_version_code,
        "plugin_mode": plan.plugin_mode,
        "max_ir_version": plan.max_ir_version,
        "auto_cap_ir": plan.auto_cap_ir,
        "fetch_ort_headers": plan.fetch_ort_headers,
        "push": plan.push,
        "adb_serial": plan.adb_serial or None,
        "with_prosody": plan.with_prosody,
        "bundle_prosody": plan.bundle_prosody,
        "prosody_qtts": str(plan.prosody_qtts) if plan.prosody_qtts else None,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Config-driven Bellbird Android APK builder (Human-friendly & AI-friendly)."
    )
    p.add_argument("--list-profiles", action="store_true", help="List available build profiles and exit.")
    p.add_argument(
        "--profile",
        "-p",
        default=None,
        help=f"Profile ID under build/profiles/ (default: {DEFAULT_PROFILE_ID}; e.g. voxcpm2-npu-v79, shell).",
    )
    p.add_argument(
        "--mode",
        choices=list(BUILD_MODES),
        default=None,
        help="Packaging mode: all-in-one (default for chip profiles), core (default for voxcpm2-core-qcom), or bbpack (signed .bbpack model archive).",
    )
    p.add_argument(
        "--release-naming",
        dest="release_naming",
        action="store_true",
        default=None,
        help="Use standardized lowercase hyphenated release artifact naming (bellbird-<ver>-qcom-arm64.apk / bellbird-model-<ver>-<chip>-<arch>.bbpack).",
    )
    p.add_argument(
        "--no-release-naming",
        dest="release_naming",
        action="store_false",
        help="Use legacy PascalCase artifact naming even if the profile enables release_naming=true.",
    )
    p.add_argument(
        "--release-slug",
        default=None,
        help="Override lowercase hyphenated vendor/chip slug used with --release-naming (e.g. qcom, cpu, mtk, sd8elite-v79, sd8gen2-v73).",
    )
    p.add_argument("--config", "-c", default=None, help="Explicit path to a profile TOML file.")
    p.add_argument("--local-config", default=None, help="Override path to local TOML (default: build/local.toml).")
    p.add_argument("--no-local-config", action="store_true", help="Ignore build/local.toml overrides.")
    p.add_argument("--version", default=None, help="Release version tag (e.g. v1.0.0-beta.7).")
    p.add_argument("--build-number", type=int, default=None, help="Android versionCode (must exceed installed versionCode to upgrade).")
    p.add_argument("--out-dir", default=None, help="Output directory for signed APK, SHA256SUMS.txt, and build-receipt.json.")
    # Path overrides
    p.add_argument("--model", default=None, help="Override path to packed .qtts model.")
    p.add_argument("--voices-dir", default=None, help="Optional directory containing built-in *.wav voice anchors to bundle.")
    p.add_argument("--rebuild-recipe", action="store_true", help="Require fresh compiler evidence even for an archived target")
    p.add_argument("--recipe", help="Use reviewed bbpack recipe in build/recipes (implies B4)")
    p.add_argument("--bbpack-signing-key", default=None, help="Path to Ed25519 PKCS8 PEM private key for signing .bbpack archives (or BELLBIRD_BBPACK_SIGNING_KEY / [signing].bbpack_signing_key).")
    p.add_argument("--min-app-version-code", type=int, default=None, help="Minimum Android versionCode recorded in .bbpack pack_manifest.json (defaults to --build-number).")
    p.add_argument("--full-npu-b4", action="store_true", help="Include shared v79 B4 decode and acoustic graphs")
    p.add_argument("--graph-dir", action="append", default=None, help="Override HTP graph directory (repeatable).")
    p.add_argument("--runtime-libs-dir", default=None, help="Override directory containing QNN/ORT arm64-v8a .so files.")
    p.add_argument("--plugin-so", default=None, help="Path to prebuilt ABI v3 plugin .so (with plugin_mode=prebuilt).")
    p.add_argument("--ort-headers-dir", default=None, help="Directory containing onnxruntime_cxx_api.h.")
    p.add_argument("--python-onnx", default=None, help="Python executable with `onnx` installed (for --auto-cap-ir).")
    p.add_argument("--prosody-model", default=None, help="Path to companion prosody .qtts model (for --with-prosody).")
    # Toolchain overrides
    p.add_argument("--android-sdk", default=None, help="Override Android SDK root.")
    p.add_argument("--android-ndk", default=None, help="Override Android NDK root.")
    # Modes & flags
    p.add_argument("--doctor", action="store_true", help="Run zero-side-effect preflight checks and exit.")
    p.add_argument("--plan", action="store_true", help="Print resolved build plan without executing.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output (ideal for AI agents).")
    p.add_argument("--auto-cap-ir", action="store_true", help="Cap staged .ctx.onnx copies with ir_version > max_ir_version to max_ir_version.")
    p.add_argument("--fetch-ort-headers", action="store_true", help="Download ORT Android AAR headers from Maven Central if not locally cached.")
    p.add_argument("--allow-debug-sign", action="store_true", help="Allow debug signing if key.properties is absent (local tests only).")
    p.add_argument("--skip-native", action="store_true", help="Reuse existing jniLibs/arm64-v8a/libvoice_engine.so + libvoice_jni.so.")
    p.add_argument("--push", action="store_true", help="Push built APK to /sdcard/Download/ on target ADB phone.")
    p.add_argument("--device", default=None, help="Explicit ADB device serial for --push.")
    p.add_argument(
        "--slim-npu",
        dest="slim_npu",
        action="store_true",
        default=None,
        help="Strip Full-NPU-duplicated CPU weights (~1.41 GiB) from bundled .qtts before staging.",
    )
    p.add_argument(
        "--no-slim-npu",
        dest="slim_npu",
        action="store_false",
        help="Keep full CPU fallback weights inside bundled .qtts even on Full-NPU profiles.",
    )
    p.add_argument(
        "--quantize-embed-q8",
        dest="quantize_embed_q8",
        action="store_true",
        default=None,
        help="Quantize base_lm.embed_tokens F16 -> Q8_0_G32 (~134 MiB savings) when --slim-npu is enabled.",
    )
    p.add_argument(
        "--no-quantize-embed-q8",
        dest="quantize_embed_q8",
        action="store_false",
        help="Keep base_lm.embed_tokens in F16 when --slim-npu is enabled.",
    )
    p.add_argument(
        "--bundle-prosody",
        dest="bundle_prosody",
        action="store_true",
        default=None,
        help="Bundle compressed System 1 prosody director (.qtts.bin) directly inside the APK for out-of-the-box auto-seeding.",
    )
    p.add_argument(
        "--no-bundle-prosody",
        dest="bundle_prosody",
        action="store_false",
        help="Do not bundle prosody director inside the APK.",
    )
    p.add_argument("--with-prosody", action="store_true", help="Also push companion prosody .qtts to /sdcard/Download/ when --push is set.")
    p.add_argument("--allow-downgrade", action="store_true", help="Allow --build-number lower than currently installed versionCode.")
    p.add_argument("--keep-gradle-apk", action="store_true", help="Keep duplicate app/build/.../app-release.apk after copying to out-dir.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.list_profiles:
        profs = list_profiles()
        if args.json:
            print(json.dumps({"profiles": profs}, indent=2, ensure_ascii=False))
        else:
            print("Available Bellbird APK build profiles:")
            for item in profs:
                tag = f" [{item.get('target_tag') or item.get('backend')}]"
                print(f"  - {item['id']:24s}{tag:16s}  {item['name']}")
                if item.get("description"):
                    print(f"    {item['description']}")
        return 0

    if not args.profile and not args.config:
        print("ERROR: Specify --profile <id>, --config <file.toml>, or --list-profiles.", file=sys.stderr)
        return 2

    plan = resolve_plan(args)

    if args.plan and not args.doctor:
        payload = plan_to_dict(plan)
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"Bellbird APK Plan: {plan.profile_name} ({plan.profile_id})")
            for k, v in payload.items():
                print(f"  {k:26s}: {v}")
        return 0

    ok, checks, qtts_info = run_doctor(plan)
    if args.doctor:
        if args.json:
            print(
                json.dumps(
                    {
                        "ready": ok,
                        "plan": plan_to_dict(plan),
                        "checks": [c.to_dict() for c in checks],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(f"Bellbird APK Doctor: {plan.profile_name} ({plan.profile_id})")
            for c in checks:
                icon = {"ok": "PASS", "warn": "WARN", "fail": "FAIL"}[c.status]
                print(f"  [{icon}] {c.id:20s}: {c.summary}")
                if c.fix:
                    print(f"         fix: {c.fix}")
            print(f"\nOverall: {'READY' if ok else 'BLOCKED'}")
        return 0 if ok else 1

    if not ok:
        if args.json:
            print(
                json.dumps(
                    {"ok": False, "error": "preflight_failed", "checks": [c.to_dict() for c in checks]},
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print("ERROR: Preflight checks failed. Fix these issues first:\n", file=sys.stderr)
            for c in checks:
                if c.status == "fail":
                    print(f"  [FAIL] {c.id}: {c.summary}", file=sys.stderr)
                    if c.fix:
                        print(f"         fix: {c.fix}", file=sys.stderr)
        return 1

    receipt = execute_build(plan, qtts_info)
    if args.json:
        print(json.dumps({"ok": True, "receipt": receipt}, indent=2, ensure_ascii=False))
    else:
        print("\n==> Bellbird APK Ready!")
        print(f"    APK       : {receipt['apk_path']} ({receipt['apk_size_bytes'] / (1024**2):.1f} MiB)")
        print(f"    Version   : {receipt['version_name']} (versionCode={receipt['version_code']})")
        print(f"    SHA-256   : {receipt['apk_sha256']}")
        print(f"    Receipt   : {plan.out_dir / 'build-receipt.json'}")
        for p_dst in receipt["pushed"]:
            print(f"    Pushed    : {p_dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
