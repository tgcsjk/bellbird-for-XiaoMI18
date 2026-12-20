"""Unit tests for `scripts/build-apk.py` (config-driven APK builder)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "build-apk.py"


def _load_build_apk():
    spec = importlib.util.spec_from_file_location("bellbird_build_apk", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_build_apk()


def _make_fake_qtts(path: Path, fp_hex: str, *, encoder_stripped: bool = False, arch: str = "voxcpm2") -> None:
    meta = json.dumps({"model_arch": arch, "model_id": "test/model"}).encode("utf-8")
    flags = MOD.QTTS_FLAG_ENCODER_STRIPPED if encoder_stripped else 0
    hdr = bytearray(128)
    hdr[0:8] = MOD.QTTS_MAGIC
    struct.pack_into("<II", hdr, 8, 1, flags)
    hdr[16:32] = bytes.fromhex(fp_hex)
    struct.pack_into("<QQ", hdr, 32, 128, len(meta))
    path.write_bytes(bytes(hdr) + meta)


def test_list_profiles_includes_npu_buckets_and_shell():
    profs = MOD.list_profiles()
    ids = {p["id"] for p in profs}
    assert {"voxcpm2-npu-v79", "voxcpm2-npu-v75", "voxcpm2-npu-v81", "voxcpm2-npu-v69", "shell"} <= ids
    for p in profs:
        assert "error" not in p


def test_inspect_qtts_header_reads_fp_and_encoder_flag(tmp_path: Path):
    fp = "0123456789abcdef0123456789abcdef"
    p_enc = tmp_path / "with_enc.qtts"
    p_no_enc = tmp_path / "stripped.qtts"
    _make_fake_qtts(p_enc, fp, encoder_stripped=False)
    _make_fake_qtts(p_no_enc, fp, encoder_stripped=True)

    info_enc = MOD.inspect_qtts_header(p_enc)
    assert info_enc.model_fp == fp
    assert info_enc.has_encoder is True
    assert info_enc.model_arch == "voxcpm2"

    info_no = MOD.inspect_qtts_header(p_no_enc)
    assert info_no.model_fp == fp
    assert info_no.has_encoder is False


def test_local_config_precedence_and_cli_override(tmp_path: Path):
    local_toml = tmp_path / "local.toml"
    local_toml.write_text(
        """
[toolchains]
android_sdk = "/opt/fake-sdk"
android_ndk = "/opt/fake-ndk"
cargo_build_jobs = 4

[paths]
qtts = "/data/global.qtts"
prosody_qtts = "/data/prosody.qtts"

[paths.by_profile.voxcpm2-npu-v79]
qtts = "/data/v79.qtts"
graph_dirs = ["/data/lm", "/data/loc"]
runtime_libs_dir = "/data/qnn-v79"

[device]
adb_serial = "DEV-123"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    args = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--local-config",
            str(local_toml),
            "--version",
            "v1.2.3",
            "--build-number",
            "42",
        ]
    )
    plan = MOD.resolve_plan(args)
    assert plan.profile_id == "voxcpm2-npu-v79"
    assert plan.build_name == "1.2.3-voxcpm2-fullnpu-v79"
    assert plan.build_number == 42
    assert plan.model_qtts == Path("/data/v79.qtts")
    assert plan.graph_dirs == [Path("/data/lm"), Path("/data/loc")]
    assert plan.runtime_libs_dir == Path("/data/qnn-v79")
    assert plan.prosody_qtts == Path("/data/prosody.qtts")
    assert plan.adb_serial == "DEV-123"
    assert plan.cargo_build_jobs == 4

    # CLI flags must override local.toml
    args_cli = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--local-config",
            str(local_toml),
            "--model",
            "/override/model.qtts",
            "--graph-dir",
            "/override/g1",
            "--device",
            "CLI-999",
        ]
    )
    plan_cli = MOD.resolve_plan(args_cli)
    assert plan_cli.model_qtts == Path("/override/model.qtts")
    assert plan_cli.graph_dirs == [Path("/override/g1")]
    assert plan_cli.adb_serial == "CLI-999"


def test_resolve_adb_serial_refuses_ambiguous_multi_device():
    devices = [
        {"serial": "dev-a", "model": "Mi15"},
        {"serial": "dev-b", "model": "K60"},
    ]
    serial, err = MOD.resolve_adb_serial("", devices)
    assert serial is None
    assert err is not None and "Refusing to guess" in err

    serial_ok, err_ok = MOD.resolve_adb_serial("dev-a", devices)
    assert serial_ok == "dev-a"
    assert err_ok is None

    serial_one, err_one = MOD.resolve_adb_serial("", [devices[0]])
    assert serial_one == "dev-a"
    assert err_one is None


def test_find_subgraph_artifacts_across_multiple_dirs(tmp_path: Path):
    d1 = tmp_path / "lm"
    d2 = tmp_path / "loc"
    d1.mkdir()
    d2.mkdir()
    (d1 / "voxcpm2.base_lm.p0.ctx.onnx").write_bytes(b"a")
    (d1 / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(b"b")
    (d1 / "voxcpm2.base_lm.p0.ctx_qnn.bin").write_bytes(b"c")
    (d2 / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(b"d")

    found, missing = MOD.find_subgraph_artifacts(
        [d1, d2], ["voxcpm2.base_lm.p0", "voxcpm2.locdit.b1", "voxcpm2.locenc.b1"]
    )
    assert missing == ["voxcpm2.locenc.b1"]
    assert len(found["voxcpm2.base_lm.p0"]) == 3
    assert len(found["voxcpm2.locdit.b1"]) == 1


def test_doctor_rejects_stripped_encoder_when_profile_requires_cloning(tmp_path: Path):
    qtts = tmp_path / "no_enc.qtts"
    _make_fake_qtts(qtts, "a" * 32, encoder_stripped=True)
    args = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--no-local-config",
            "--model",
            str(qtts),
        ]
    )
    plan = MOD.resolve_plan(args)
    ok, checks, _ = MOD.run_doctor(plan)
    assert ok is False
    model_chk = next(c for c in checks if c.id == "model_qtts")
    assert model_chk.status == "fail"
    assert "--keep-encoder" in (model_chk.fix or "")


def test_cli_list_profiles_json(capsys: pytest.CaptureFixture[str]):
    rc = MOD.main(["--list-profiles", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["profiles"]) >= 5


def test_default_profile_is_full_npu_slim_and_supports_bundle_prosody():
    args = MOD.parse_args(["--no-local-config"])
    plan = MOD.resolve_plan(args)
    assert plan.profile_id == "voxcpm2-npu-v79"
    assert plan.slim_npu is True
    assert plan.quantize_embed_q8 is True
    assert plan.bundle_prosody is False
    assert "Director" not in plan.artifact_name

    args_override = MOD.parse_args(
        ["--no-local-config", "--no-slim-npu", "--no-quantize-embed-q8", "--bundle-prosody"]
    )
    plan2 = MOD.resolve_plan(args_override)
    assert plan2.slim_npu is False
    assert plan2.quantize_embed_q8 is False
    assert plan2.bundle_prosody is True
    assert "Director" in plan2.artifact_name
    assert "director" in plan2.build_name


def test_mode_cli_parsing_defaults_and_plan_resolution():
    # Default mode is all-in-one (100% backward compatible)
    args_default = MOD.parse_args(["--profile", "voxcpm2-npu-v79", "--no-local-config", "--version", "v1.0.0-beta.8"])
    plan_default = MOD.resolve_plan(args_default)
    assert plan_default.mode == "all-in-one"
    assert plan_default.package_name == "io.bellbird.tts"
    assert plan_default.artifact_name == "Bellbird-v1.0.0-beta.8-VoxCPM2-FullNPU-v79-arm64.apk"

    # --mode core
    args_core = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "core",
            "--no-local-config",
            "--version",
            "v1.0.0-beta.8",
            "--build-number",
            "12",
            "--bundle-prosody",
        ]
    )
    plan_core = MOD.resolve_plan(args_core)
    assert plan_core.mode == "core"
    assert plan_core.package_name == "io.bellbird.tts"
    assert plan_core.artifact_name == "Bellbird-Core-voxcpm2-npu-v79-v1.0.0-beta.8.apk"
    assert plan_core.bundle_prosody is False
    plan_core_dict = MOD.plan_to_dict(plan_core)
    assert plan_core_dict["mode"] == "core"
    assert plan_core_dict["model_qtts"] is None
    assert plan_core_dict["subgraphs"] == []
    assert plan_core_dict["runtime_libs_dir"] is not None

    # --mode bbpack
    args_pack = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "bbpack",
            "--no-local-config",
            "--version",
            "v1.0.0-beta.8",
            "--build-number",
            "12",
        ]
    )
    plan_pack = MOD.resolve_plan(args_pack)
    assert plan_pack.mode == "bbpack"
    assert plan_pack.package_name == "voxcpm2-npu-v79"
    assert plan_pack.artifact_name == "Bellbird-ModelPack-voxcpm2-npu-v79-v1.0.0-beta.8.bbpack"
    assert plan_pack.min_app_version_code == 12
    plan_pack_dict = MOD.plan_to_dict(plan_pack)
    assert plan_pack_dict["mode"] == "bbpack"
    assert plan_pack_dict["package_name"] == "voxcpm2-npu-v79"
    assert plan_pack_dict["runtime_libs_dir"] is None


def test_sanitize_bbpack_id():
    assert MOD.sanitize_bbpack_id("voxcpm2-npu-v79") == "voxcpm2-npu-v79"
    assert MOD.sanitize_bbpack_id("VoxCPM2.Hybrid/v69") == "voxcpm2-hybrid-v69"
    assert MOD.sanitize_bbpack_id("79-test") == "79-test"
    assert MOD.sanitize_bbpack_id("___---___") == "default"
    long_id = MOD.sanitize_bbpack_id("x" * 200)
    assert len(long_id) <= 64


def test_build_real_signed_bbpack_end_to_end(tmp_path: Path):
    import bbpack as bbpack_mod

    # 1. Generate a temporary Ed25519 signing keypair in tmp_path
    priv_key = tmp_path / "bbpack_test.pem"
    pub_key_path = tmp_path / "bbpack_test.pub"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bbpack.py"),
            "keygen",
            "--private-key",
            str(priv_key),
            "--public-key-out",
            str(pub_key_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    pub_hex = pub_key_path.read_text(encoding="utf-8").strip()

    # 2. Prepare miniature .qtts + accel bundle + manifest + .wav voice anchor
    fp = "0123456789abcdef0123456789abcdef"
    qtts_path = tmp_path / "voxcpm2_mini.qtts"
    _make_fake_qtts(qtts_path, fp, encoder_stripped=False, arch="voxcpm2")

    accel_dir = tmp_path / "accel_bundle"
    accel_dir.mkdir()
    ctx_bytes = b"MINIATURE_QNN_CTX_ONNX_PAYLOAD"
    (accel_dir / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(ctx_bytes)
    ctx_sha = hashlib.sha256(ctx_bytes).hexdigest()
    manifest = {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "qnn",
        "target_tag": "qnn:v79",
        "model_fp": fp,
        "subgraphs": {
            "voxcpm2.locdit.b1": {
                "onnx_ir_version": 10,
                "qnn_sdk_version": "2.48.0",
                "files": {"voxcpm2.locdit.b1.ctx.onnx": ctx_sha},
            }
        },
    }
    (accel_dir / "accel_bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "voxcpm_default.wav").write_bytes(b"RIFF_DUMMY_ANCHOR_WAV")
    (voices_dir / "custom_private_00.wav").write_bytes(b"PRIVATE_USER_CLONE")
    (voices_dir / "my_recording.wav").write_bytes(b"PRIVATE_RECORDING")

    # 3. Build signed .bbpack via build_bbpack_archive
    out_bbpack = tmp_path / "out" / "bellbird-model-v4-sd8elite-v79.bbpack"
    result = MOD.build_bbpack_archive(
        pack_id="voxcpm2-npu-v79",
        model_id="voxcpm2",
        pack_version="v4",
        target_arch="v79",
        min_app_version_code=42,
        out_bbpack=out_bbpack,
        model_qtts=qtts_path,
        model_asset_name="model.qtts",
        accel_backend="qnn",
        accel_bundle_dir=accel_dir,
        qnn_sdk_version="2.48.0",
        voices_dir=voices_dir,
        signing_key=priv_key,
    )
    assert out_bbpack.is_file()
    assert result["signed"] is True
    assert result["min_app_version_code"] == 42
    assert len(result["apk_sha256"]) == 64

    # 4. Verify signature and archive entries via bbpack.verify_bbpack
    verified = bbpack_mod.verify_bbpack(
        out_bbpack,
        public_key_hex=pub_hex,
        require_signature=True,
    )
    assert verified["ok"] is True
    assert verified["signatureVerified"] is True
    assert verified["packId"] == "voxcpm2-npu-v79"
    assert verified["minAppVersionCode"] == 42

    with zipfile.ZipFile(out_bbpack, "r") as zf:
        qtts_info = zf.getinfo("model.qtts")
        assert qtts_info.compress_type == zipfile.ZIP_STORED
        assert "pack_manifest.json" in zf.namelist()
        assert "pack_manifest.sig" in zf.namelist()
        assert "accel/qnn/accel_bundle_manifest.json" in zf.namelist()
        assert "accel/qnn/voxcpm2.locdit.b1.ctx.onnx" in zf.namelist()
        assert "voices/voxcpm_default.wav" in zf.namelist()
        assert "voices/custom_private_00.wav" not in zf.namelist()
        assert "voices/my_recording.wav" not in zf.namelist()

    # 5. Unsigned accel .bbpack must be rejected
    with pytest.raises(ValueError, match="signing key is required"):
        MOD.build_bbpack_archive(
            pack_id="voxcpm2-npu-v79",
            model_id="voxcpm2",
            pack_version="v4",
            target_arch="v79",
            min_app_version_code=1,
            out_bbpack=tmp_path / "unsigned.bbpack",
            model_qtts=qtts_path,
            model_asset_name="model.qtts",
            accel_backend="qnn",
            accel_bundle_dir=accel_dir,
            signing_key=None,
        )


def test_bbpack_signing_key_path_is_redacted_everywhere(tmp_path: Path, monkeypatch):
    secret_dir = tmp_path / "secret" / "dummy"
    secret_dir.mkdir(parents=True)
    secret_key = secret_dir / "my_private_bbpack.pem"
    secret_key.write_bytes(b"DUMMY_NOT_A_REAL_KEY")
    qtts_path = tmp_path / "mini.qtts"
    _make_fake_qtts(qtts_path, "a" * 32, encoder_stripped=False, arch="voxcpm2")
    out_dir = tmp_path / "out_redacted"

    # 1. --plan --json must not leak key path or filename
    plan_args = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "bbpack",
            "--no-local-config",
            "--model",
            str(qtts_path),
            "--bbpack-signing-key",
            str(secret_key),
            "--out-dir",
            str(out_dir),
            "--plan",
            "--json",
        ]
    )
    plan = MOD.resolve_plan(plan_args)
    plan_json = json.dumps(MOD.plan_to_dict(plan))
    assert "my_private_bbpack.pem" not in plan_json
    assert str(secret_dir) not in plan_json
    assert MOD.plan_to_dict(plan)["bbpack_signing_key_configured"] is True

    # 2. --doctor --json must not leak key path or filename
    _, checks, _ = MOD.run_doctor(plan)
    doctor_json = json.dumps({"plan": MOD.plan_to_dict(plan), "checks": [c.to_dict() for c in checks]})
    assert "my_private_bbpack.pem" not in doctor_json
    assert str(secret_dir) not in doctor_json
    assert {c.id: c for c in checks}["signing"].status == "ok"

    # 3. build_bbpack_archive must pass key via env var, never argv
    captured_cmds: list[list[str]] = []
    captured_envs: list[dict[str, str]] = []
    fake_out = tmp_path / "fake.bbpack"

    def fake_run(cmd, cwd=None, env=None, label=None):
        captured_cmds.append(list(cmd))
        captured_envs.append(dict(env or {}))
        out_idx = list(cmd).index("--output") + 1
        Path(cmd[out_idx]).write_bytes(b"PK_FAKE")

    import bbpack as bbpack_mod

    monkeypatch.setattr(MOD, "_run", fake_run)
    monkeypatch.setattr(bbpack_mod, "public_key_hex_from_private_key", lambda _: "00" * 32)
    monkeypatch.setattr(
        bbpack_mod,
        "verify_bbpack",
        lambda *a, **kw: {
            "packId": "voxcpm2-npu-v79",
            "modelId": "voxcpm2",
            "modelFile": "model.qtts",
            "minAppVersionCode": 1,
            "signed": True,
            "fileCount": 1,
        },
    )
    res = MOD.build_bbpack_archive(
        pack_id="voxcpm2-npu-v79",
        model_id="voxcpm2",
        pack_version="v4",
        target_arch="v79",
        min_app_version_code=1,
        out_bbpack=fake_out,
        model_qtts=qtts_path,
        model_asset_name="model.qtts",
        accel_backend="qnn",
        signing_key=secret_key,
    )
    assert len(captured_cmds) == 1
    assert "--signing-key" not in captured_cmds[0]
    assert all("my_private_bbpack.pem" not in arg for arg in captured_cmds[0])
    assert captured_envs[0].get("BELLBIRD_BBPACK_SIGNING_KEY") == str(secret_key)
    assert "my_private_bbpack.pem" not in json.dumps(res)
    assert str(secret_dir) not in json.dumps(res)

    # 4. execute_build receipt must not leak key path or filename
    receipt = MOD.execute_build(plan_cpu := MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "shell",
                "--mode",
                "bbpack",
                "--no-local-config",
                "--model",
                str(qtts_path),
                "--bbpack-signing-key",
                str(secret_key),
                "--out-dir",
                str(out_dir),
            ]
        )
    ), MOD.inspect_qtts_header(qtts_path))
    receipt_text = (out_dir / "build-receipt.json").read_text(encoding="utf-8")
    assert "my_private_bbpack.pem" not in json.dumps(receipt)
    assert "my_private_bbpack.pem" not in receipt_text
    assert str(secret_dir) not in receipt_text
    assert receipt["bbpack_signing_key_configured"] is True


def test_doctor_mode_specific_requirements(tmp_path: Path):
    # --mode core does NOT require model_qtts or accel_graphs
    args_core = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "core",
            "--no-local-config",
            "--model",
            str(tmp_path / "does_not_exist.qtts"),
        ]
    )
    plan_core = MOD.resolve_plan(args_core)
    _, checks_core, _ = MOD.run_doctor(plan_core)
    by_id_core = {c.id: c for c in checks_core}
    assert by_id_core["model_qtts"].status == "ok"
    assert by_id_core["accel_graphs"].status == "ok"

    # --mode bbpack does NOT require android_sdk, android_ndk, flutter, jdk, or accel_runtime_libs,
    # and explicitly rejects shell profile with no .qtts
    args_pack_shell = MOD.parse_args(
        [
            "--profile",
            "shell",
            "--mode",
            "bbpack",
            "--no-local-config",
        ]
    )
    plan_pack_shell = MOD.resolve_plan(args_pack_shell)
    ok_pack, checks_pack, _ = MOD.run_doctor(plan_pack_shell)
    by_id_pack = {c.id: c for c in checks_pack}
    assert ok_pack is False
    assert by_id_pack["android_sdk"].status == "ok"
    assert by_id_pack["android_ndk"].status == "ok"
    assert by_id_pack["flutter"].status == "ok"
    assert by_id_pack["jdk"].status == "ok"
    assert by_id_pack["model_qtts"].status == "fail"

    # --mode bbpack with NPU backend requires signing key, and passes doctor without Android SDK when key present
    fake_qtts = tmp_path / "mini.qtts"
    _make_fake_qtts(fake_qtts, "a" * 32, encoder_stripped=False, arch="voxcpm2")
    args_bbpack_cpu = MOD.parse_args(
        [
            "--profile",
            "shell",
            "--mode",
            "bbpack",
            "--no-local-config",
            "--model",
            str(fake_qtts),
            "--android-sdk",
            str(tmp_path / "missing_sdk"),
        ]
    )
    plan_cpu = MOD.resolve_plan(args_bbpack_cpu)
    ok_cpu, checks_cpu, _ = MOD.run_doctor(plan_cpu)
    by_id_cpu = {c.id: c for c in checks_cpu}
    assert ok_cpu is True
    assert by_id_cpu["android_sdk"].status == "ok"
    assert by_id_cpu["signing"].status == "ok"

    args_bbpack_npu_nokey = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "bbpack",
            "--no-local-config",
            "--model",
            str(fake_qtts),
        ]
    )
    plan_nokey = MOD.resolve_plan(args_bbpack_npu_nokey)
    ok_nokey, checks_nokey, _ = MOD.run_doctor(plan_nokey)
    assert ok_nokey is False
    assert {c.id: c for c in checks_nokey}["signing"].status == "fail"


def test_backend_id_validation_and_symlink_rejection(tmp_path: Path):
    assert MOD.validate_accel_backend_id("none") == "none"
    assert MOD.validate_accel_backend_id("qnn") == "qnn"
    assert MOD.validate_accel_backend_id("a" * 23) == "a" * 23

    for bad in ("", "QNN", "../qnn", "qnn/sub", "qnn\\sub", "qnn-v79", "a" * 24, "qnn space"):
        with pytest.raises(ValueError):
            MOD.validate_accel_backend_id(bad)

    # Symlink file rejected by _link_or_copy
    real_file = tmp_path / "real.qtts"
    real_file.write_bytes(b"QTTS_DATA")
    sym_file = tmp_path / "link.qtts"
    sym_file.symlink_to(real_file)
    with pytest.raises(ValueError, match="Refusing symlink"):
        MOD._link_or_copy(sym_file, tmp_path / "dst.qtts")

    # Symlink entry inside a staging directory rejected by _iter_direct_regular_files
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "good.onnx").write_bytes(b"OK")
    (bundle_dir / "evil.onnx").symlink_to(real_file)
    with pytest.raises(ValueError, match="Refusing symlink"):
        MOD._iter_direct_regular_files(bundle_dir)

    # Symlink directory rejected
    sym_dir = tmp_path / "sym_bundle"
    sym_dir.symlink_to(bundle_dir)
    with pytest.raises(ValueError, match="Refusing symlink"):
        MOD._iter_direct_regular_files(sym_dir)

    # build_bbpack_archive rejects invalid backend ID and symlink model_qtts upfront
    with pytest.raises(ValueError, match="Invalid accel backend ID"):
        MOD.build_bbpack_archive(
            pack_id="test",
            model_id="voxcpm2",
            pack_version="v4",
            target_arch="v79",
            min_app_version_code=1,
            out_bbpack=tmp_path / "out.bbpack",
            model_qtts=real_file,
            model_asset_name="model.qtts",
            accel_backend="../escape",
        )
    with pytest.raises(ValueError, match="Refusing symlink"):
        MOD.build_bbpack_archive(
            pack_id="test",
            model_id="voxcpm2",
            pack_version="v4",
            target_arch="cpu",
            min_app_version_code=1,
            out_bbpack=tmp_path / "out.bbpack",
            model_qtts=sym_file,
            model_asset_name="model.qtts",
            accel_backend="none",
        )


def test_core_apk_zip_contamination_gate_and_query_all_packages_denial(tmp_path: Path):
    def _make_zip(path: Path, entries: list[str]) -> Path:
        with zipfile.ZipFile(path, "w") as zf:
            for e in entries:
                zf.writestr(e, b"stub")
        return path

    # 1. Clean Core APK with expected QNN plugin + runtime libs passes
    clean_core = _make_zip(
        tmp_path / "clean_core.apk",
        [
            "AndroidManifest.xml",
            "lib/arm64-v8a/libvoice_engine.so",
            "lib/arm64-v8a/libvoice_jni.so",
            "lib/arm64-v8a/libvoice_plugin_qnn.so",
            "lib/arm64-v8a/libonnxruntime.so",
            "lib/arm64-v8a/libQnnHtp.so",
        ],
    )
    MOD.audit_core_apk_zip(
        clean_core,
        accel_backend="qnn",
        required_runtime_libs=["libonnxruntime.so", "libQnnHtp.so"],
    )

    # 2. Contaminated Core APKs (case-insensitive .qtts, assets/accel/, assets/htp/) MUST fail
    for bad_entry in (
        "assets/voxcpm2.qtts",
        "assets/VOXCPM2.QTTS",
        "assets/accel/qnn/voxcpm2.locdit.b1.ctx.onnx",
        "assets/HTP/voxcpm2.locdit.b1.ctx.onnx",
        "assets/voices/voxcpm_default.wav",
        "assets/prosody/director.qtts.bin",
    ):
        bad_apk = _make_zip(
            tmp_path / f"bad_{bad_entry.replace('/', '_')}.apk",
            [
                "AndroidManifest.xml",
                "lib/arm64-v8a/libvoice_plugin_qnn.so",
                "lib/arm64-v8a/libonnxruntime.so",
                bad_entry,
            ],
        )
        with pytest.raises(RuntimeError, match="forbidden heavy model/accel assets"):
            MOD.audit_core_apk_zip(
                bad_apk,
                accel_backend="qnn",
                required_runtime_libs=["libonnxruntime.so"],
            )

    # 3. Core APK missing expected accelerator plugin .so MUST fail
    missing_plugin = _make_zip(
        tmp_path / "missing_plugin.apk",
        ["AndroidManifest.xml", "lib/arm64-v8a/libvoice_engine.so"],
    )
    with pytest.raises(RuntimeError, match="missing expected accelerator libraries"):
        MOD.audit_core_apk_zip(
            missing_plugin,
            accel_backend="qnn",
            required_runtime_libs=["libonnxruntime.so"],
        )

    # 4. Universal QUERY_ALL_PACKAGES denial across all profiles (INTERNET allowed by default;
    # custom TOMLs can still opt-in to forbidding INTERNET while keeping QUERY_ALL_PACKAGES forbidden)
    for prof in MOD.list_profiles():
        args = MOD.parse_args(["--profile", prof["id"], "--no-local-config"])
        plan = MOD.resolve_plan(args)
        assert "android.permission.QUERY_ALL_PACKAGES" in plan.forbid_permissions
        assert "android.permission.INTERNET" not in plan.forbid_permissions

    custom_toml = tmp_path / "custom_minimal.toml"
    custom_toml.write_text(
        """
schema_version = 1
[profile]
id = "custom-min"
[accel]
backend = "none"
[audit]
forbid_permissions = ["android.permission.INTERNET"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    custom_plan = MOD.resolve_plan(MOD.parse_args(["--config", str(custom_toml), "--no-local-config"]))
    assert "android.permission.INTERNET" in custom_plan.forbid_permissions
    assert "android.permission.QUERY_ALL_PACKAGES" in custom_plan.forbid_permissions

    # 5. Real aapt2 release gate MUST reject an APK declaring QUERY_ALL_PACKAGES!
    sdk = Path(os.environ.get("ANDROID_HOME") or "/mnt/data2/kenji/qwen-tts-toolchains/android-sdk")
    java_home = Path(os.environ.get("JAVA_HOME") or "/mnt/data2/kenji/qwen-tts-toolchains/jdk-17")
    bt = MOD._find_build_tools(sdk)
    android_jar = MOD._find_android_jar(sdk)
    keytool = java_home / "bin" / "keytool"
    if bt and android_jar and keytool.is_file():
        ks_path = tmp_path / "perm-test.jks"
        subprocess.run(
            [
                str(keytool), "-genkeypair", "-keystore", str(ks_path), "-storetype", "PKCS12",
                "-keyalg", "RSA", "-keysize", "2048", "-validity", "365", "-alias", "t",
                "-storepass", "pass1234", "-keypass", "pass1234", "-dname", "CN=PermTest, C=US",
            ],
            check=True, capture_output=True, text=True,
        )
        bad_manifest = tmp_path / "BadPermManifest.xml"
        bad_manifest.write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="io.bellbird.permtest">\n'
            '  <uses-sdk android:minSdkVersion="28" android:targetSdkVersion="35" />\n'
            '  <uses-permission android:name="android.permission.QUERY_ALL_PACKAGES" />\n'
            '  <application android:label="Bad" android:hasCode="false" />\n'
            '</manifest>\n',
            encoding="utf-8",
        )
        unsigned_bad = tmp_path / "bad_perm_unsigned.apk"
        signed_bad = tmp_path / "bad_perm_signed.apk"
        env = os.environ.copy()
        env["JAVA_HOME"] = str(java_home)
        env["PATH"] = f"{java_home / 'bin'}:{env.get('PATH', '')}"
        subprocess.run(
            [str(bt / "aapt2"), "link", "-I", str(android_jar), "--manifest", str(bad_manifest), "-o", str(unsigned_bad)],
            env=env, check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [
                str(bt / "apksigner"), "sign", "--ks", str(ks_path), "--ks-pass", "pass:pass1234",
                "--ks-key-alias", "t", "--key-pass", "pass:pass1234", "--out", str(signed_bad), str(unsigned_bad),
            ],
            env=env, check=True, capture_output=True, text=True,
        )
        with pytest.raises(RuntimeError, match="QUERY_ALL_PACKAGES"):
            MOD._verify_apk_release_gates(
                apk_path=signed_bad,
                zipalign=bt / "zipalign",
                apksigner=bt / "apksigner",
                aapt2=bt / "aapt2",
                base_env=env,
                key_props=None,
                java_home=java_home,
                require_16kb_align=False,
                allow_debug_sign=True,
                forbid_permissions=MOD.DEFAULT_FORBID_PERMISSIONS,
            )


def test_exclusive_nofollow_jni_staging_and_basename_validation(tmp_path: Path):
    # 1. Path traversal / non-.so basenames rejected
    for bad in ("../evil.so", "sub/libfoo.so", "sub\\libfoo.so", "libfoo.txt", "..", "", "lib\x00.so"):
        with pytest.raises(ValueError):
            MOD.validate_so_basename(bad)

    # Profile with traversal in required_runtime_libs rejected in resolve_plan
    bad_prof = tmp_path / "bad_libs.toml"
    bad_prof.write_text(
        """
schema_version = 1
[profile]
id = "bad-libs"
[accel]
backend = "qnn"
required_runtime_libs = ["../escape.so"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid shared library name"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(bad_prof), "--no-local-config"]))

    # Setup source libs and target jniLibs dir
    src_plugin_dir = tmp_path / "plugin_out"
    src_plugin_dir.mkdir()
    plugin_so = src_plugin_dir / "libvoice_plugin_qnn.so"
    plugin_so.write_bytes(b"NEW_PLUGIN_SO")

    rt_dir = tmp_path / "rt_libs"
    rt_dir.mkdir()
    (rt_dir / "libQnnHtp.so").write_bytes(b"NEW_QNN_HTP")
    (rt_dir / "libonnxruntime.so").write_bytes(b"NEW_ORT")

    # 2. Pre-existing regular file at JNI dest -> aborts without overwriting or deleting it, and rolls back earlier staged file!
    jni_dir = tmp_path / "app" / "jniLibs" / "arm64-v8a"
    jni_dir.mkdir(parents=True)
    preexisting_engine = jni_dir / "libvoice_engine.so"
    preexisting_engine.write_bytes(b"KEEP_ENGINE")
    preexisting_ort = jni_dir / "libonnxruntime.so"
    preexisting_ort.write_bytes(b"PREEXISTING_USER_ORT")

    with pytest.raises(FileExistsError):
        MOD.stage_jni_libraries(
            jnilibs_dir=jni_dir,
            plugin_so=plugin_so,
            runtime_libs_dir=rt_dir,
            required_runtime_libs=["libQnnHtp.so", "libonnxruntime.so"],
            stop_at=tmp_path,
        )
    assert preexisting_ort.read_bytes() == b"PREEXISTING_USER_ORT", "pre-existing file must not be overwritten or deleted"
    assert preexisting_engine.read_bytes() == b"KEEP_ENGINE"
    assert not (jni_dir / "libvoice_plugin_qnn.so").exists(), "partial staged plugin must be rolled back"
    assert not (jni_dir / "libQnnHtp.so").exists(), "partial staged runtime lib must be rolled back"

    # 3. Pre-existing symlink at JNI dest -> aborts without following or deleting symlink or victim!
    preexisting_ort.unlink()
    victim = tmp_path / "victim_outside.so"
    victim.write_bytes(b"VICTIM_UNTOUCHED")
    sym_dest = jni_dir / "libonnxruntime.so"
    sym_dest.symlink_to(victim)

    with pytest.raises(FileExistsError):
        MOD.stage_jni_libraries(
            jnilibs_dir=jni_dir,
            plugin_so=plugin_so,
            runtime_libs_dir=rt_dir,
            required_runtime_libs=["libQnnHtp.so", "libonnxruntime.so"],
            stop_at=tmp_path,
        )
    assert sym_dest.is_symlink(), "pre-existing symlink must not be deleted"
    assert victim.read_bytes() == b"VICTIM_UNTOUCHED", "symlink target must not be overwritten"
    assert not (jni_dir / "libvoice_plugin_qnn.so").exists()

    # 4. Clean staging returns ONLY newly created files; simulated early-failure cleanup preserves pre-existing files
    sym_dest.unlink()
    owned = MOD.stage_jni_libraries(
        jnilibs_dir=jni_dir,
        plugin_so=plugin_so,
        runtime_libs_dir=rt_dir,
        required_runtime_libs=["libQnnHtp.so", "libonnxruntime.so"],
        stop_at=tmp_path,
    )
    assert {p.name for p in owned} == {"libvoice_plugin_qnn.so", "libQnnHtp.so", "libonnxruntime.so"}
    # Simulate finally: cleanup after an early Flutter failure
    for p in owned:
        p.unlink(missing_ok=True)
    assert preexisting_engine.read_bytes() == b"KEEP_ENGINE", "pre-existing engine .so must survive cleanup"
    assert not (jni_dir / "libvoice_plugin_qnn.so").exists()

    # 5. Symlink jniLibs ancestor directory rejected
    real_dir = tmp_path / "real_jni"
    real_dir.mkdir()
    sym_jni_root = tmp_path / "sym_jni"
    sym_jni_root.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        MOD.stage_jni_libraries(
            jnilibs_dir=sym_jni_root / "arm64-v8a",
            plugin_so=plugin_so,
            runtime_libs_dir=rt_dir,
            required_runtime_libs=["libQnnHtp.so"],
            stop_at=tmp_path,
        )


def test_lexical_symlink_rejection_in_resolve_plan_and_graph_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Create a real profile, real graph dir, and a RELATIVE symlink pointing to that real graph dir.
    real_graphs = tmp_path / "real_graphs"
    real_graphs.mkdir()
    (real_graphs / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(b"CTX")
    rel_sym_graphs = tmp_path / "rel_sym_graphs"
    rel_sym_graphs.symlink_to(real_graphs)

    real_qtts = tmp_path / "real_model.qtts"
    _make_fake_qtts(real_qtts, "ab" * 16)
    rel_sym_qtts = tmp_path / "rel_sym_model.qtts"
    rel_sym_qtts.symlink_to(real_qtts)

    prof_toml = tmp_path / "p_sym.toml"
    prof_toml.write_text(
        """
schema_version = 1
[profile]
id = "sym-test"
[model]
qtts = "real_model.qtts"
[accel]
backend = "qnn"
hexagon_arch = "v79"
subgraphs = ["voxcpm2.locdit.b1"]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(MOD, "REPO_ROOT", tmp_path)

    # 1. Relative symlink graph directory passed through REAL resolve_plan MUST be rejected BEFORE .resolve()!
    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(
            MOD.parse_args(
                ["--config", str(prof_toml), "--no-local-config", "--graph-dir", "rel_sym_graphs"]
            )
        )

    # 2. Relative symlink .qtts passed through REAL resolve_plan MUST be rejected!
    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(
            MOD.parse_args(
                ["--config", str(prof_toml), "--no-local-config", "--model", "rel_sym_model.qtts"]
            )
        )

    # 3. Direct inspect_qtts_header rejects symlink .qtts
    with pytest.raises(ValueError, match="symlink"):
        MOD.inspect_qtts_header(rel_sym_qtts)

    # 4. find_subgraph_artifacts rejects symlink graph dir AND symlink graph file inside a regular dir
    with pytest.raises(ValueError, match="symlink"):
        MOD.find_subgraph_artifacts([rel_sym_graphs], ["voxcpm2.locdit.b1"])

    mixed_graphs = tmp_path / "mixed_graphs"
    mixed_graphs.mkdir()
    (mixed_graphs / "voxcpm2.locdit.b1.ctx.onnx").symlink_to(real_graphs / "voxcpm2.locdit.b1.ctx.onnx")
    with pytest.raises(ValueError, match="symlink"):
        MOD.find_subgraph_artifacts([mixed_graphs], ["voxcpm2.locdit.b1"])

    # 5. External path (outside REPO_ROOT) traversing a symlink parent directory MUST be rejected!
    ext_root = tmp_path / "external_area"
    ext_real = ext_root / "real_target"
    ext_real.mkdir(parents=True)
    ext_model = ext_real / "ext.qtts"
    _make_fake_qtts(ext_model, "cd" * 16)
    ext_graphs = ext_real / "graphs"
    ext_graphs.mkdir()
    (ext_graphs / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(b"CTX")
    ext_sym_parent = ext_root / "sym_parent"
    ext_sym_parent.symlink_to(ext_real)

    # Set REPO_ROOT to a sibling dir so ext_sym_parent is strictly OUTSIDE REPO_ROOT.
    other_repo = tmp_path / "other_repo_root"
    other_repo.mkdir()
    monkeypatch.setattr(MOD, "REPO_ROOT", other_repo)
    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(
            MOD.parse_args(
                ["--config", str(prof_toml), "--no-local-config", "--model", str(ext_sym_parent / "ext.qtts")]
            )
        )
    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(
            MOD.parse_args(
                ["--config", str(prof_toml), "--no-local-config", "--graph-dir", str(ext_sym_parent / "graphs")]
            )
        )

    # 6. Legitimate relative regular paths still resolve cleanly without dereferencing symlinks
    monkeypatch.setattr(MOD, "REPO_ROOT", tmp_path)
    ok_plan = MOD.resolve_plan(
        MOD.parse_args(
            ["--config", str(prof_toml), "--no-local-config", "--graph-dir", "real_graphs"]
        )
    )
    assert ok_plan.graph_dirs == [real_graphs]
    assert ok_plan.model_qtts == real_qtts


def test_all_five_real_profiles_resolve_from_templates_and_soc_registry():
    profs = MOD.list_profiles()
    ids = [p["id"] for p in profs]
    assert "_base" not in ids
    assert "_voxcpm2_qnn_full" not in ids
    assert "_ming_qnn" not in ids
    assert set(ids) == {
        "ming-npu-v79",
        "shell",
        "voxcpm2-core-qcom",
        "voxcpm2-npu-v69",
        "voxcpm2-npu-v75",
        "voxcpm2-npu-v79",
        "voxcpm2-npu-v81",
        "voxcpm2-npu-v85",
    }
    by_id = {p["id"]: p for p in profs}
    assert by_id["voxcpm2-core-qcom"]["target_tag"] == "qnn:universal"
    assert by_id["voxcpm2-core-qcom"]["default_mode"] == "core"
    assert by_id["voxcpm2-npu-v69"]["target_tag"] == "qnn:v69"
    assert by_id["voxcpm2-npu-v75"]["target_tag"] == "qnn:v75"
    assert by_id["voxcpm2-npu-v79"]["target_tag"] == "qnn:v79"
    assert by_id["voxcpm2-npu-v81"]["target_tag"] == "qnn:v81"
    assert by_id["voxcpm2-npu-v85"]["target_tag"] == "qnn:v85"
    assert by_id["shell"]["target_tag"] == ""

    # Direct selection of internal `_` templates MUST be rejected.
    for internal in ("_base", "_voxcpm2_qnn_full"):
        with pytest.raises(ValueError, match="internal template"):
            MOD.resolve_plan(MOD.parse_args(["--profile", internal, "--no-local-config"]))

    # Verify exact resolved fields for shell
    p_shell = MOD.resolve_plan(MOD.parse_args(["--profile", "shell", "--no-local-config"]))
    assert p_shell.accel_backend == "none"
    assert p_shell.target_tag == ""
    assert p_shell.required_runtime_libs == []
    assert p_shell.subgraphs == []
    assert p_shell.slim_npu is False
    assert p_shell.require_16kb_align is True
    assert p_shell.require_release_keystore is True
    assert p_shell.voice_backend == "kleidiai-backend"
    assert p_shell.android_api == 31
    assert set(MOD.DEFAULT_FORBID_PERMISSIONS) <= set(p_shell.forbid_permissions)

    # Verify exact resolved fields for Hybrid v69
    p_v69 = MOD.resolve_plan(MOD.parse_args(["--profile", "voxcpm2-npu-v69", "--no-local-config"]))
    assert p_v69.accel_backend == "qnn"
    assert p_v69.hexagon_arch == "v69"
    assert p_v69.target_tag == "qnn:v69"
    assert p_v69.slim_npu is False
    assert p_v69.subgraphs == ["voxcpm2.locdit.b1", "voxcpm2.locenc.b1"]
    assert p_v69.required_runtime_libs == [
        "libonnxruntime.so",
        "libQnnHtp.so",
        "libQnnHtpV69Skel.so",
        "libQnnHtpV69Stub.so",
        "libQnnSystem.so",
    ]
    assert p_v69.require_16kb_align is True
    assert set(MOD.DEFAULT_FORBID_PERMISSIONS) <= set(p_v69.forbid_permissions)

    # Verify exact resolved fields for Full-NPU v75 / v79 / v81 / v85
    expected_full_sgs = [
        "voxcpm2.base_lm.p0",
        "voxcpm2.base_lm.p1",
        "voxcpm2.res_lm",
        "voxcpm2.locdit.b1",
        "voxcpm2.locenc.b1",
    ]
    for arch_num in (75, 79, 81, 85):
        pid = f"voxcpm2-npu-v{arch_num}"
        p = MOD.resolve_plan(MOD.parse_args(["--profile", pid, "--no-local-config"]))
        assert p.profile_id == pid
        assert p.accel_backend == "qnn"
        assert p.hexagon_arch == f"v{arch_num}"
        assert p.target_tag == f"qnn:v{arch_num}"
        assert p.slim_npu is True
        assert p.quantize_embed_q8 is True
        assert p.require_voice_cloning is True
        assert p.subgraphs == expected_full_sgs
        assert p.required_runtime_libs == [
            "libonnxruntime.so",
            "libQnnHtp.so",
            f"libQnnHtpV{arch_num}Skel.so",
            f"libQnnHtpV{arch_num}Stub.so",
            "libQnnSystem.so",
        ]
        assert p.require_16kb_align is True
        assert p.require_release_keystore is True
        assert set(MOD.DEFAULT_FORBID_PERMISSIONS) <= set(p.forbid_permissions)


def test_profile_extends_deep_merge_cycle_depth_and_traversal_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(MOD, "PROFILES_DIR", tmp_path)

    # 1. Deep-merge & list-replacement behavior
    (tmp_path / "_parent.toml").write_text(
        """
schema_version = 1
[native]
voice_backend = "kleidiai-backend"
android_api = 31
[accel]
backend = "qnn"
hexagon_arch = "v79"
subgraphs = ["voxcpm2.locdit.b1", "voxcpm2.locenc.b1"]
opt_mode = "3"
[audit]
require_16kb_align = true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    child = tmp_path / "child.toml"
    child.write_text(
        """
extends = "_parent"
[profile]
id = "child-override"
[accel]
subgraphs = ["voxcpm2.locdit.b1"]
opt_mode = "2"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    plan = MOD.resolve_plan(MOD.parse_args(["--profile", "child", "--no-local-config"]))
    assert plan.profile_id == "child-override"
    assert plan.voice_backend == "kleidiai-backend"
    assert plan.android_api == 31
    assert plan.target_tag == "qnn:v79"
    assert plan.opt_mode == "2"
    # Lists replace parent lists rather than concatenating
    assert plan.subgraphs == ["voxcpm2.locdit.b1"]
    assert plan.require_16kb_align is True

    # 2. Cycle detection (2-node and self-cycle)
    (tmp_path / "_cyc_a.toml").write_text('extends = "_cyc_b"\n', encoding="utf-8")
    (tmp_path / "_cyc_b.toml").write_text('extends = "_cyc_a"\n', encoding="utf-8")
    (tmp_path / "cyc_entry.toml").write_text('extends = "_cyc_a"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="inheritance cycle"):
        MOD.resolve_plan(MOD.parse_args(["--profile", "cyc_entry", "--no-local-config"]))

    # 3. Max extends depth (> 4) rejected
    (tmp_path / "_d0.toml").write_text("schema_version = 1\n", encoding="utf-8")
    for idx in range(1, 6):
        (tmp_path / f"_d{idx}.toml").write_text(f'extends = "_d{idx - 1}"\n', encoding="utf-8")
    (tmp_path / "too_deep.toml").write_text('extends = "_d5"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="depth exceeds maximum"):
        MOD.resolve_plan(MOD.parse_args(["--profile", "too_deep", "--no-local-config"]))

    # 4. Path-traversal & symlink rejection in `extends` and `--profile`
    for bad_extends in ("../escape", "sub/nested", "/etc/passwd", "a\\b", "_parent.toml"):
        p_bad = tmp_path / "bad_ext.toml"
        p_bad.write_text(f'extends = "{bad_extends}"\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid extends profile name"):
            MOD._load_profile_with_extends(p_bad, profiles_dir=tmp_path)

    with pytest.raises(ValueError, match="Invalid profile name"):
        MOD.resolve_plan(MOD.parse_args(["--profile", "../escape", "--no-local-config"]))

    outside = tmp_path.parent / f"outside_{tmp_path.name}.toml"
    outside.write_text("schema_version = 1\n", encoding="utf-8")
    try:
        (tmp_path / "_sym_parent.toml").symlink_to(outside)
        p_sym_ext = tmp_path / "sym_ext.toml"
        p_sym_ext.write_text('extends = "_sym_parent"\n', encoding="utf-8")
        with pytest.raises(ValueError, match="symlink"):
            MOD._load_profile_with_extends(p_sym_ext, profiles_dir=tmp_path)
    finally:
        outside.unlink(missing_ok=True)


def test_soc_registry_validation_unknown_arch_and_slim_npu_invariants(tmp_path: Path):
    # 1. Unknown hexagon_arch rejected
    unknown_arch = tmp_path / "unknown_v99.toml"
    unknown_arch.write_text(
        """
schema_version = 1
[profile]
id = "unknown-v99"
[accel]
backend = "qnn"
hexagon_arch = "v99"
subgraphs = ["voxcpm2.locdit.b1"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not registered in crates/voice-hal/soc_registry.toml"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(unknown_arch), "--no-local-config"]))

    # 2. Conflicting explicit target_tag vs hexagon_arch rejected
    mismatch_tag = tmp_path / "mismatch_tag.toml"
    mismatch_tag.write_text(
        """
schema_version = 1
[profile]
id = "mismatch-tag"
[accel]
backend = "qnn"
hexagon_arch = "v79"
target_tag = "qnn:v75"
subgraphs = ["voxcpm2.locdit.b1"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting accel.target_tag"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(mismatch_tag), "--no-local-config"]))

    # 3. slim_npu=true on non-native_w4a16 arch (v69) MUST fail fast (both CLI and TOML)
    with pytest.raises(ValueError, match="native_w4a16=false"):
        MOD.resolve_plan(
            MOD.parse_args(["--profile", "voxcpm2-npu-v69", "--slim-npu", "--no-local-config"])
        )

    v69_slim_toml = tmp_path / "v69_slim.toml"
    v69_slim_toml.write_text(
        """
schema_version = 1
[profile]
id = "v69-slim"
[model]
slim_npu = true
[accel]
backend = "qnn"
hexagon_arch = "v69"
subgraphs = [
    "voxcpm2.base_lm.p0",
    "voxcpm2.base_lm.p1",
    "voxcpm2.res_lm",
    "voxcpm2.locdit.b1",
    "voxcpm2.locenc.b1",
]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="native_w4a16=false"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(v69_slim_toml), "--no-local-config"]))

    # 4. slim_npu=true on native_w4a16 arch (v79) missing ANY of the 5 Full-NPU subgraphs MUST fail fast
    missing_cases = [
        (
            "v79_missing_lm.toml",
            ["voxcpm2.base_lm.p0", "voxcpm2.locdit.b1", "voxcpm2.locenc.b1"],
            "voxcpm2.base_lm.p1",
        ),
        (
            "v79_missing_locdit.toml",
            ["voxcpm2.base_lm.p0", "voxcpm2.base_lm.p1", "voxcpm2.res_lm", "voxcpm2.locenc.b1"],
            "voxcpm2.locdit.b1",
        ),
        (
            "v79_missing_locenc.toml",
            ["voxcpm2.base_lm.p0", "voxcpm2.base_lm.p1", "voxcpm2.res_lm", "voxcpm2.locdit.b1"],
            "voxcpm2.locenc.b1",
        ),
    ]
    for fname, sgs, expected_missing in missing_cases:
        toml_path = tmp_path / fname
        sgs_str = ", ".join(f'"{sg}"' for sg in sgs)
        toml_path.write_text(
            f"""
schema_version = 1
[profile]
id = "{toml_path.stem}"
[model]
slim_npu = true
[accel]
backend = "qnn"
hexagon_arch = "v79"
subgraphs = [{sgs_str}]
""".strip()
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=f"requires all 5 Full-NPU subgraphs.*{re.escape(expected_missing)}"):
            MOD.resolve_plan(MOD.parse_args(["--config", str(toml_path), "--no-local-config"]))

    # 5. Empty hexagon_arch with qnn backend (even when target_tag="qnn:v69") MUST fail cleanly
    for slim_flag in ("false", "true"):
        no_arch = tmp_path / f"qnn_no_arch_slim_{slim_flag}.toml"
        no_arch.write_text(
            f"""
schema_version = 1
[profile]
id = "qnn-no-arch-{slim_flag}"
[model]
slim_npu = {slim_flag}
[accel]
backend = "qnn"
target_tag = "qnn:v69"
subgraphs = [
    "voxcpm2.base_lm.p0",
    "voxcpm2.base_lm.p1",
    "voxcpm2.res_lm",
    "voxcpm2.locdit.b1",
    "voxcpm2.locenc.b1",
]
""".strip()
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="requires a registered accel.hexagon_arch"):
            MOD.resolve_plan(MOD.parse_args(["--config", str(no_arch), "--no-local-config"]))

    # 6. Empty required_runtime_libs on QNN MUST fail cleanly
    empty_libs = tmp_path / "v79_empty_libs.toml"
    empty_libs.write_text(
        """
schema_version = 1
[profile]
id = "v79-empty-libs"
[accel]
backend = "qnn"
hexagon_arch = "v79"
subgraphs = ["voxcpm2.locdit.b1"]
required_runtime_libs = []
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing baseline QNN runtime library"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(empty_libs), "--no-local-config"]))

    # 7. Wrong-arch runtime libs (V69 on v79) MUST fail cleanly (both replacement and extra)
    wrong_arch_libs = tmp_path / "v79_wrong_v69_libs.toml"
    wrong_arch_libs.write_text(
        """
schema_version = 1
[profile]
id = "v79-wrong-v69"
[accel]
backend = "qnn"
hexagon_arch = "v79"
subgraphs = ["voxcpm2.locdit.b1"]
required_runtime_libs = [
    "libonnxruntime.so",
    "libQnnHtp.so",
    "libQnnHtpV69Skel.so",
    "libQnnHtpV69Stub.so",
    "libQnnSystem.so",
]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wrong-generation QNN library"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(wrong_arch_libs), "--no-local-config"]))

    extra_wrong_arch = tmp_path / "v79_mixed_v69_libs.toml"
    extra_wrong_arch.write_text(
        """
schema_version = 1
[profile]
id = "v79-mixed-v69"
[accel]
backend = "qnn"
hexagon_arch = "v79"
subgraphs = ["voxcpm2.locdit.b1"]
required_runtime_libs = [
    "libonnxruntime.so",
    "libQnnHtp.so",
    "libQnnHtpV79Skel.so",
    "libQnnHtpV79Stub.so",
    "libQnnSystem.so",
    "libQnnHtpV69Stub.so",
]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wrong-generation QNN library"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(extra_wrong_arch), "--no-local-config"]))

    # 8. Explicit required_runtime_libs containing all 5 baseline libs + extra libs is allowed
    custom_libs = tmp_path / "v79_custom_libs.toml"
    custom_libs.write_text(
        """
schema_version = 1
[profile]
id = "v79-custom-libs"
[accel]
backend = "qnn"
hexagon_arch = "v79"
subgraphs = ["voxcpm2.locdit.b1"]
required_runtime_libs = [
    "libonnxruntime.so",
    "libQnnHtp.so",
    "libQnnHtpV79Skel.so",
    "libQnnHtpV79Stub.so",
    "libQnnSystem.so",
    "libQnnHtpPrepare.so",
]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    plan_custom = MOD.resolve_plan(MOD.parse_args(["--config", str(custom_libs), "--no-local-config"]))
    assert plan_custom.target_tag == "qnn:v79"
    assert "libQnnHtpPrepare.so" in plan_custom.required_runtime_libs
    assert len(plan_custom.required_runtime_libs) == 6


def test_config_relative_to_cwd_and_profile_ancestor_symlink_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. `--config <relpath>` MUST resolve relative to Path.cwd(), NOT REPO_ROOT!
    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    outside_cwd = tmp_path / "user_workdir"
    sub_dir = outside_cwd / "configs"
    sub_dir.mkdir(parents=True)
    rel_cfg = sub_dir / "my_shell.toml"
    rel_cfg.write_text(
        """
schema_version = 1
[profile]
id = "cwd-rel-shell"
[accel]
backend = "none"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(MOD, "REPO_ROOT", fake_repo)
    monkeypatch.chdir(outside_cwd)
    plan = MOD.resolve_plan(MOD.parse_args(["--config", "configs/my_shell.toml", "--no-local-config"]))
    assert plan.profile_id == "cwd-rel-shell"
    assert plan.profile_path == rel_cfg.resolve()

    # 2. Ancestor symlink between REPO_ROOT and build/profiles/ MUST be rejected for --profile AND extends!
    real_build_dir = tmp_path / "real_build_dir"
    real_profiles = real_build_dir / "profiles"
    real_profiles.mkdir(parents=True)
    (real_profiles / "_base.toml").write_text(
        "schema_version = 1\n[accel]\nbackend = 'none'\n", encoding="utf-8"
    )
    (real_profiles / "demo.toml").write_text(
        'extends = "_base"\n[profile]\nid = "demo"\n', encoding="utf-8"
    )

    # Case 2a: `REPO_ROOT/build` is a symlink -> `build/profiles/demo.toml` has an ancestor symlink!
    sym_repo_a = tmp_path / "sym_repo_a"
    sym_repo_a.mkdir()
    (sym_repo_a / "build").symlink_to(real_build_dir)
    monkeypatch.setattr(MOD, "REPO_ROOT", sym_repo_a)
    monkeypatch.setattr(MOD, "PROFILES_DIR", sym_repo_a / "build" / "profiles")

    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(MOD.parse_args(["--profile", "demo", "--no-local-config"]))

    # Also reject `extends` referencing a parent inside symlinked `build/profiles` from an external `--config`
    ext_child = outside_cwd / "ext_child.toml"
    ext_child.write_text('extends = "_base"\n[profile]\nid = "ext-child"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(MOD.parse_args(["--config", "ext_child.toml", "--no-local-config"]))

    # Case 2b: `REPO_ROOT/build` is a real dir, `REPO_ROOT/build/profiles` is a symlink!
    sym_repo_b = tmp_path / "sym_repo_b"
    (sym_repo_b / "build").mkdir(parents=True)
    (sym_repo_b / "build" / "profiles").symlink_to(real_profiles)
    monkeypatch.setattr(MOD, "REPO_ROOT", sym_repo_b)
    monkeypatch.setattr(MOD, "PROFILES_DIR", sym_repo_b / "build" / "profiles")

    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(MOD.parse_args(["--profile", "demo", "--no-local-config"]))
    with pytest.raises(ValueError, match="symlink"):
        MOD.resolve_plan(MOD.parse_args(["--config", "ext_child.toml", "--no-local-config"]))


def test_qcom_core_profile_multi_arch_discovery_staging_and_doctor(tmp_path: Path):
    # 1. Built-in voxcpm2-core-qcom profile resolves cleanly in default core mode
    plan = MOD.resolve_plan(
        MOD.parse_args(["--profile", "voxcpm2-core-qcom", "--no-local-config"])
    )
    assert plan.profile_id == "voxcpm2-core-qcom"
    assert plan.mode == "core"
    assert plan.is_universal_core is True
    assert plan.package_name == "io.bellbird.tts"
    assert plan.accel_backend == "qnn"
    assert plan.hexagon_arch == "universal"
    assert plan.target_tag == "qnn:universal"
    assert plan.release_naming is True
    assert plan.release_slug == "qcom"
    assert plan.artifact_name == "bellbird-v0.2.0-qcom-arm64.apk"
    assert plan.required_runtime_libs == [
        "libonnxruntime.so",
        "libQnnHtp.so",
        "libQnnSystem.so",
    ]
    assert plan.optional_arch_runtime_libs == [
        "libQnnHtpV69Stub.so",
        "libQnnHtpV69Skel.so",
        "libQnnHtpV73Stub.so",
        "libQnnHtpV73Skel.so",
        "libQnnHtpV75Stub.so",
        "libQnnHtpV75Skel.so",
        "libQnnHtpV79Stub.so",
        "libQnnHtpV79Skel.so",
        "libQnnHtpV81Stub.so",
        "libQnnHtpV81Skel.so",
        "libQnnHtpV85Stub.so",
        "libQnnHtpV85Skel.so",
    ]
    assert plan.require_16kb_align is True
    assert plan.require_release_keystore is True
    assert set(MOD.DEFAULT_FORBID_PERMISSIONS) <= set(plan.forbid_permissions)

    # Reject non-core modes on Qualcomm multi-arch Core profile
    for bad_mode in ("all-in-one", "bbpack"):
        with pytest.raises(ValueError, match="only supports --mode core"):
            MOD.resolve_plan(
                MOD.parse_args(
                    ["--profile", "voxcpm2-core-qcom", "--mode", bad_mode, "--no-local-config"]
                )
            )

    # 2. Multi-arch discovery & atomic staging with every pair + untrusted stray .so ignored
    rt_full = tmp_path / "rt_full"
    rt_full.mkdir()
    for lib in plan.required_runtime_libs + plan.optional_arch_runtime_libs:
        (rt_full / lib).write_bytes(f"ELF_{lib}".encode("utf-8"))
    (rt_full / "libUntrustedExtra.so").write_bytes(b"SHOULD_NEVER_STAGE")

    plugin_so = tmp_path / "libvoice_plugin_qnn.so"
    plugin_so.write_bytes(b"PLUGIN_V3")

    jni_full = tmp_path / "jni_full" / "arm64-v8a"
    owned_full = MOD.stage_jni_libraries(
        jnilibs_dir=jni_full,
        plugin_so=plugin_so,
        runtime_libs_dir=rt_full,
        required_runtime_libs=plan.required_runtime_libs,
        optional_arch_runtime_libs=plan.optional_arch_runtime_libs,
        stop_at=tmp_path,
    )
    staged_names = {p.name for p in owned_full}
    assert staged_names == {
        "libvoice_plugin_qnn.so",
        *plan.required_runtime_libs,
        *plan.optional_arch_runtime_libs,
    }
    assert not (jni_full / "libUntrustedExtra.so").exists()

    # 3. Partial arch subset (e.g. v75 + v79 only) passes doctor and stages only present pairs
    rt_partial = tmp_path / "rt_partial"
    rt_partial.mkdir()
    partial_arch_libs = [
        "libQnnHtpV75Stub.so",
        "libQnnHtpV75Skel.so",
        "libQnnHtpV79Stub.so",
        "libQnnHtpV79Skel.so",
    ]
    for lib in plan.required_runtime_libs + partial_arch_libs:
        (rt_partial / lib).write_bytes(b"ELF")

    plan_partial = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-core-qcom",
                "--no-local-config",
                "--runtime-libs-dir",
                str(rt_partial),
            ]
        )
    )
    _, checks_partial, _ = MOD.run_doctor(plan_partial)
    rt_chk = next(c for c in checks_partial if c.id == "accel_runtime_libs")
    assert rt_chk.status == "ok"
    assert rt_chk.detail["detected_hexagon_arches"] == ["v75", "v79"]
    assert rt_chk.detail["optional_libs_present"] == partial_arch_libs
    assert "libQnnHtpV69Stub.so" in rt_chk.detail["optional_libs_absent"]

    jni_partial = tmp_path / "jni_partial" / "arm64-v8a"
    owned_partial = MOD.stage_jni_libraries(
        jnilibs_dir=jni_partial,
        plugin_so=plugin_so,
        runtime_libs_dir=rt_partial,
        required_runtime_libs=plan_partial.required_runtime_libs,
        optional_arch_runtime_libs=plan_partial.optional_arch_runtime_libs,
        stop_at=tmp_path,
    )
    assert {p.name for p in owned_partial} == {
        "libvoice_plugin_qnn.so",
        *plan_partial.required_runtime_libs,
        *partial_arch_libs,
    }

    # 4. Zero arch pairs present (common libs only) MUST fail doctor & staging
    rt_common_only = tmp_path / "rt_common_only"
    rt_common_only.mkdir()
    for lib in plan.required_runtime_libs:
        (rt_common_only / lib).write_bytes(b"ELF")
    plan_common_only = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-core-qcom",
                "--no-local-config",
                "--runtime-libs-dir",
                str(rt_common_only),
            ]
        )
    )
    _, checks_common, _ = MOD.run_doctor(plan_common_only)
    assert next(c for c in checks_common if c.id == "accel_runtime_libs").status == "fail"
    with pytest.raises(FileNotFoundError, match="No complete Hexagon Stub/Skel arch pair"):
        MOD.stage_jni_libraries(
            jnilibs_dir=tmp_path / "jni_zero" / "arm64-v8a",
            plugin_so=plugin_so,
            runtime_libs_dir=rt_common_only,
            required_runtime_libs=plan.required_runtime_libs,
            optional_arch_runtime_libs=plan.optional_arch_runtime_libs,
            stop_at=tmp_path,
        )

    # 5. Half-pair (Stub without Skel) MUST fail doctor & staging
    rt_half = tmp_path / "rt_half"
    rt_half.mkdir()
    for lib in plan.required_runtime_libs + ["libQnnHtpV79Stub.so"]:
        (rt_half / lib).write_bytes(b"ELF")
    plan_half = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-core-qcom",
                "--no-local-config",
                "--runtime-libs-dir",
                str(rt_half),
            ]
        )
    )
    _, checks_half, _ = MOD.run_doctor(plan_half)
    half_chk = next(c for c in checks_half if c.id == "accel_runtime_libs")
    assert half_chk.status == "fail"
    assert "Incomplete Hexagon Stub/Skel" in half_chk.summary
    with pytest.raises(ValueError, match="Incomplete Hexagon Stub/Skel"):
        MOD.stage_jni_libraries(
            jnilibs_dir=tmp_path / "jni_half" / "arm64-v8a",
            plugin_so=plugin_so,
            runtime_libs_dir=rt_half,
            required_runtime_libs=plan.required_runtime_libs,
            optional_arch_runtime_libs=plan.optional_arch_runtime_libs,
            stop_at=tmp_path,
        )

    # 6. Symlink on optional arch .so MUST fail doctor & staging
    rt_sym = tmp_path / "rt_sym"
    rt_sym.mkdir()
    for lib in plan.required_runtime_libs + ["libQnnHtpV79Skel.so"]:
        (rt_sym / lib).write_bytes(b"ELF")
    real_stub = tmp_path / "real_v79_stub.so"
    real_stub.write_bytes(b"REAL")
    (rt_sym / "libQnnHtpV79Stub.so").symlink_to(real_stub)

    plan_sym = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-core-qcom",
                "--no-local-config",
                "--runtime-libs-dir",
                str(rt_sym),
            ]
        )
    )
    _, checks_sym, _ = MOD.run_doctor(plan_sym)
    sym_chk = next(c for c in checks_sym if c.id == "accel_runtime_libs")
    assert sym_chk.status == "fail"
    assert "symlink" in sym_chk.summary.lower()
    with pytest.raises(ValueError, match="Refusing symlink runtime library"):
        MOD.stage_jni_libraries(
            jnilibs_dir=tmp_path / "jni_sym" / "arm64-v8a",
            plugin_so=plugin_so,
            runtime_libs_dir=rt_sym,
            required_runtime_libs=plan.required_runtime_libs,
            optional_arch_runtime_libs=plan.optional_arch_runtime_libs,
            stop_at=tmp_path,
        )

    # 7. Pre-existing destination file for an optional arch lib triggers atomic rollback
    jni_clash = tmp_path / "jni_clash" / "arm64-v8a"
    jni_clash.mkdir(parents=True)
    preexisting_arch = jni_clash / "libQnnHtpV79Skel.so"
    preexisting_arch.write_bytes(b"KEEP_EXISTING")
    with pytest.raises(FileExistsError):
        MOD.stage_jni_libraries(
            jnilibs_dir=jni_clash,
            plugin_so=plugin_so,
            runtime_libs_dir=rt_partial,
            required_runtime_libs=plan.required_runtime_libs,
            optional_arch_runtime_libs=plan.optional_arch_runtime_libs,
            stop_at=tmp_path,
        )
    assert preexisting_arch.read_bytes() == b"KEEP_EXISTING"
    assert not (jni_clash / "libvoice_plugin_qnn.so").exists()
    assert not (jni_clash / "libQnnHtpV75Stub.so").exists()

    # 8. Custom universal TOML auto-derivation and invariant rejections
    auto_uni = tmp_path / "auto_uni.toml"
    auto_uni.write_text(
        """
schema_version = 1
[profile]
id = "auto-uni"
default_mode = "core"
release_naming = true
[accel]
backend = "qnn"
hexagon_arch = "universal"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    plan_auto = MOD.resolve_plan(
        MOD.parse_args(["--config", str(auto_uni), "--version", "v0.2.0", "--no-local-config"])
    )
    assert plan_auto.required_runtime_libs == list(MOD.COMMON_QNN_RUNTIME_LIBS)
    assert len(plan_auto.optional_arch_runtime_libs) >= 10
    assert "libQnnHtpV79Stub.so" in plan_auto.optional_arch_runtime_libs
    assert plan_auto.artifact_name == "bellbird-v0.2.0-qcom-arm64.apk"

    bad_unreg = tmp_path / "bad_unreg_uni.toml"
    bad_unreg.write_text(
        """
schema_version = 1
[profile]
id = "bad-unreg-uni"
default_mode = "core"
[accel]
backend = "qnn"
hexagon_arch = "universal"
optional_arch_runtime_libs = ["libQnnHtpV99Stub.so", "libQnnHtpV99Skel.so"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unregistered Hexagon arch"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(bad_unreg), "--no-local-config"]))

    bad_unpaired = tmp_path / "bad_unpaired_uni.toml"
    bad_unpaired.write_text(
        """
schema_version = 1
[profile]
id = "bad-unpaired-uni"
default_mode = "core"
[accel]
backend = "qnn"
hexagon_arch = "universal"
optional_arch_runtime_libs = ["libQnnHtpV79Stub.so"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="complete Stub\\+Skel pairs"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(bad_unpaired), "--no-local-config"]))

    bad_empty_opt = tmp_path / "bad_empty_opt.toml"
    bad_empty_opt.write_text(
        """
schema_version = 1
[profile]
id = "bad-empty-opt"
default_mode = "core"
[accel]
backend = "qnn"
hexagon_arch = "universal"
optional_arch_runtime_libs = []
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires at least one registered Hexagon Stub\\+Skel"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(bad_empty_opt), "--no-local-config"]))

    bad_single_opt = tmp_path / "bad_single_opt.toml"
    bad_single_opt.write_text(
        """
schema_version = 1
[profile]
id = "bad-single-opt"
[accel]
backend = "qnn"
hexagon_arch = "v79"
optional_arch_runtime_libs = ["libQnnHtpV75Stub.so", "libQnnHtpV75Skel.so"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="only supported with hexagon_arch='universal'"):
        MOD.resolve_plan(MOD.parse_args(["--config", str(bad_single_opt), "--no-local-config"]))


def test_release_naming_and_qcom_core_zip_audit(tmp_path: Path):
    # 1. Vendor Core naming: qcom (default on voxcpm2-core-qcom), cpu (shell --mode core), mtk (override), legacy opt-out
    p_qcom = MOD.resolve_plan(
        MOD.parse_args(
            ["--profile", "voxcpm2-core-qcom", "--version", "v0.2.0", "--no-local-config"]
        )
    )
    assert p_qcom.artifact_name == "bellbird-v0.2.0-qcom-arm64.apk"
    assert p_qcom.release_naming is True

    p_qcom_beta = MOD.resolve_plan(
        MOD.parse_args(
            ["--profile", "voxcpm2-core-qcom", "--version", "v0.2.0-beta.1", "--no-local-config"]
        )
    )
    assert p_qcom_beta.artifact_name == "bellbird-v0.2.0-beta.1-qcom-arm64.apk"

    p_qcom_legacy = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-core-qcom",
                "--version",
                "v0.2.0",
                "--no-release-naming",
                "--no-local-config",
            ]
        )
    )
    assert p_qcom_legacy.artifact_name == "Bellbird-Core-voxcpm2-core-qcom-v0.2.0.apk"
    assert p_qcom_legacy.release_naming is False

    p_cpu = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "shell",
                "--mode",
                "core",
                "--release-naming",
                "--version",
                "v0.2.0",
                "--no-local-config",
            ]
        )
    )
    assert p_cpu.artifact_name == "bellbird-v0.2.0-cpu-arm64.apk"

    p_mtk = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "shell",
                "--mode",
                "core",
                "--release-naming",
                "--release-slug",
                "mtk",
                "--version",
                "v0.2.0",
                "--no-local-config",
            ]
        )
    )
    assert p_mtk.artifact_name == "bellbird-v0.2.0-mtk-arm64.apk"

    # 2. ModelPack release naming: bellbird-model-<ver>-<chip>-<arch>.apk (no -arm64 suffix)
    expected_pack_names = [
        ("voxcpm2-npu-v79", "bellbird-model-v1-sd8elite-v79.bbpack"),
        ("voxcpm2-npu-v75", "bellbird-model-v1-sd8gen3-v75.bbpack"),
        ("voxcpm2-npu-v69", "bellbird-model-v1-sd8g1-v69.bbpack"),
        ("voxcpm2-npu-v81", "bellbird-model-v1-sd8eliteg5-v81.bbpack"),
        ("voxcpm2-npu-v85", "bellbird-model-v1-sd8eliteg6-v85.bbpack"),
    ]
    for prof_id, expected_name in expected_pack_names:
        p_pack_rel = MOD.resolve_plan(
            MOD.parse_args(
                [
                    "--profile",
                    prof_id,
                    "--mode",
                    "bbpack",
                    "--release-naming",
                    "--version",
                    "v1",
                    "--no-local-config",
                ]
            )
        )
        assert p_pack_rel.artifact_name == expected_name

    p_pack_slug = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-npu-v75",
                "--mode",
                "bbpack",
                "--release-naming",
                "--release-slug",
                "sd8gen2-v73",
                "--version",
                "v1",
                "--no-local-config",
            ]
        )
    )
    assert p_pack_slug.artifact_name == "bellbird-model-v1-sd8gen2-v73.bbpack"

    p_pack_dir = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-npu-v79",
                "--mode",
                "bbpack",
                "--release-naming",
                "--bundle-prosody",
                "--version",
                "v1",
                "--no-local-config",
            ]
        )
    )
    assert p_pack_dir.artifact_name == "bellbird-model-v1-sd8elite-v79-director.bbpack"

    # 3. Single-chip Core & All-in-One with --release-naming
    p_core_rel = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-npu-v79",
                "--mode",
                "core",
                "--release-naming",
                "--version",
                "v0.2.0",
                "--no-local-config",
            ]
        )
    )
    assert p_core_rel.artifact_name == "bellbird-core-v0.2.0-sd8elite-v79-arm64.apk"

    p_aio_rel = MOD.resolve_plan(
        MOD.parse_args(
            [
                "--profile",
                "voxcpm2-npu-v79",
                "--release-naming",
                "--release-slug",
                "sd8elite",
                "--version",
                "v0.1.0-beta.1",
                "--no-local-config",
            ]
        )
    )
    assert p_aio_rel.artifact_name == "bellbird-v0.1.0-beta.1-sd8elite-arm64.apk"

    # 4. Path traversal in --version MUST be rejected
    with pytest.raises(ValueError, match="Invalid version tag"):
        MOD.resolve_plan(
            MOD.parse_args(
                ["--profile", "voxcpm2-core-qcom", "--version", "../evil", "--no-local-config"]
            )
        )

    # 5. Qualcomm Core ZIP audit verifies multi-arch libs and blocks stray .ctx.onnx / .ctx_*.bin
    def _make_zip(path: Path, entries: list[str]) -> Path:
        with zipfile.ZipFile(path, "w") as zf:
            for e in entries:
                zf.writestr(e, b"stub")
        return path

    expected_qcom_libs = [
        "libonnxruntime.so",
        "libQnnHtp.so",
        "libQnnSystem.so",
        "libQnnHtpV75Stub.so",
        "libQnnHtpV75Skel.so",
        "libQnnHtpV79Stub.so",
        "libQnnHtpV79Skel.so",
    ]
    good_qcom_apk = _make_zip(
        tmp_path / "good_qcom.apk",
        [
            "AndroidManifest.xml",
            "lib/arm64-v8a/libvoice_engine.so",
            "lib/arm64-v8a/libvoice_jni.so",
            "lib/arm64-v8a/libvoice_plugin_qnn.so",
            *(f"lib/arm64-v8a/{lib}" for lib in expected_qcom_libs),
        ],
    )
    MOD.audit_core_apk_zip(
        good_qcom_apk,
        accel_backend="qnn",
        required_runtime_libs=expected_qcom_libs,
    )

    missing_skel_apk = _make_zip(
        tmp_path / "missing_skel.apk",
        [
            "AndroidManifest.xml",
            "lib/arm64-v8a/libvoice_plugin_qnn.so",
            *(f"lib/arm64-v8a/{lib}" for lib in expected_qcom_libs[:-1]),
        ],
    )
    with pytest.raises(RuntimeError, match="missing expected accelerator libraries"):
        MOD.audit_core_apk_zip(
            missing_skel_apk,
            accel_backend="qnn",
            required_runtime_libs=expected_qcom_libs,
        )

    for stray_graph in ("assets/voxcpm2.locdit.b1.ctx.onnx", "assets/voxcpm2.base_lm.p0.ctx_qnn.bin"):
        bad_graph_apk = _make_zip(
            tmp_path / f"bad_{stray_graph.replace('/', '_')}.apk",
            [
                "AndroidManifest.xml",
                "lib/arm64-v8a/libvoice_plugin_qnn.so",
                *(f"lib/arm64-v8a/{lib}" for lib in expected_qcom_libs),
                stray_graph,
            ],
        )
        with pytest.raises(RuntimeError, match="forbidden heavy model/accel assets"):
            MOD.audit_core_apk_zip(
                bad_graph_apk,
                accel_backend="qnn",
                required_runtime_libs=expected_qcom_libs,
            )


def test_v3_recipe_selects_complete_modelpack_and_rejects_incompatible_overrides():
    args = ["--no-local-config", "--profile", "voxcpm2-npu-v79",
            "--recipe", "voxcpm2-v3", "--mode", "bbpack"]
    plan = MOD.resolve_plan(MOD.parse_args(args))
    assert plan.recipe == "voxcpm2-v3"
    assert len(plan.subgraphs) == len(set(plan.subgraphs)) == 10
    assert "voxcpm2.res_lm.b4" in plan.subgraphs
    assert plan.quantize_embed_q8 and plan.slim_npu
    for extra in (["--profile", "voxcpm2-npu-v69"], ["--no-quantize-embed-q8"],
                  ["--mode", "core"], ["--graph-dir", "one", "--graph-dir", "two"]):
        with pytest.raises(ValueError):
            MOD.resolve_plan(MOD.parse_args(args + extra))


def test_recipe_rejects_mixed_artifacts_and_wrong_model(tmp_path, monkeypatch):
    recipes = MOD.model_recipe
    model = tmp_path / "model.qtts"
    model.write_bytes(b"model")
    graph = tmp_path / "test.onnx"
    graph.write_bytes(b"original")
    lock = {"files": {graph.name: recipes.digest(graph)},
            "source_qtts_sha256": recipes.digest(model), "slim_sha256": "0" * 64}
    monkeypatch.setattr(recipes, "pack_metadata", lambda *_: {"lock": lock})
    graphs = {"test": [graph]}
    MOD._verify_recipe_inputs({"id": "test"}, model, graphs)
    model.write_bytes(b"other")
    with pytest.raises(ValueError, match="qtts"):
        MOD._verify_recipe_inputs({"id": "test"}, model, graphs)
    graph.write_bytes(b"different")
    with pytest.raises(ValueError, match="test.onnx"):
        MOD._verify_recipe_inputs({"id": "test"}, model, graphs)


@pytest.mark.parametrize("empty", ["", " ", "\t"])
def test_empty_recipe_fails_even_when_full_b4_default_exists(empty):
    with pytest.raises(ValueError, match="cannot be empty"):
        MOD.resolve_plan(MOD.parse_args([
            "--no-local-config", "--profile", "voxcpm2-npu-v79", "--mode", "bbpack",
            "--full-npu-b4", "--recipe", empty,
        ]))


def test_bbpack_recipe_target_matrix(tmp_path):
    def plan(arch, name):
        return MOD.resolve_plan(MOD.parse_args([
            "--no-local-config", "--profile", f"voxcpm2-npu-{arch}", "--mode", "bbpack",
            "--version", "v3", "--build-number", "3", "--release-naming",
            "--recipe", name, "--out-dir", str(tmp_path),
        ]))

    matrix = {(a, r): plan(a, r) for a in ("v79", "v81", "v85")
              for r in ("voxcpm2-v3", "v3-locenc-mixed")}
    assert len({x.out_apk for x in matrix.values()}) == len(matrix)
    assert len({x.out_dir for x in matrix.values()}) == len(matrix)
    for (arch, name), entry in matrix.items():
        meta = MOD.plan_to_dict(entry)["quantization_plan"]
        assert entry.package_name == matrix[arch, "voxcpm2-v3"].package_name
        assert meta["archive"] == (arch == "v79" and name == "voxcpm2-v3")
        assert meta["soc_model"] == {"v79": "69", "v81": "87", "v85": "113"}[arch]
        assert meta["precision"]["locenc"]["o_down"] == (4 if name == "voxcpm2-v3" else 8)
        assert meta["precision"] == matrix["v79", name].quantization_plan["precision"]
        assert len(entry.subgraphs) == 10
    assert matrix["v79", "voxcpm2-v3"].out_apk == tmp_path / "bellbird-model-v3-sd8elite-v79.bbpack"


def test_custom_hexagon_registry_uses_shared_validation(tmp_path: Path):
    path = tmp_path / "registry.toml"
    source = """
schema_version = 1
[[hexagon_arch]]
arch = 79
target_tag = "qnn:v79"
native_w4a16 = true
preferred_weight_bits = 4
default_qnn_soc_model = 123
example_socs = "test"
[[soc]]
vendor = "qualcomm"
hexagon_arch = 79
qnn_soc_model = 123
"""
    path.write_text(source)
    assert MOD._load_soc_registry_hexagon_arches(path) == {
        79: dict(arch=79, target_tag="qnn:v79", native_w4a16=True,
                 preferred_weight_bits=4, default_qnn_soc_model=123)
    }
    for old, new, error in (
        ("bits = 4", "bits = 4.0", "preferred_weight_bits"),
        ("true", "1", "native_w4a16"),
        ("qnn:v79", "qnn:v81", "target_tag"),
        ("qualcomm", "other", "matches no"),
        ("schema_version = 1", "schema_version = true", "schema_version"),
    ):
        path.write_text(source.replace(old, new))
        with pytest.raises(RuntimeError, match=error):
            MOD._load_soc_registry_hexagon_arches(path)


def test_archive_and_fresh_build_are_independent_of_recipe_name(tmp_path):
    base = ["--no-local-config", "--profile", "voxcpm2-npu-v79", "--mode", "bbpack",
            "--recipe", "voxcpm2-v3", "--out-dir", str(tmp_path)]
    original = MOD.resolve_plan(MOD.parse_args(base))
    fresh = MOD.resolve_plan(MOD.parse_args(base + ["--rebuild-recipe"]))
    assert original.quantization_plan["archive"] and not fresh.quantization_plan["archive"]
    assert original.quantization_plan["policy_sha256"] == fresh.quantization_plan["policy_sha256"]
    assert original.out_dir != fresh.out_dir
    with pytest.raises(ValueError, match="htp_manifest"):
        MOD.model_recipe.pack_metadata(fresh.recipe, tmp_path, fresh.quantization_plan)


def test_ming_npu_v79_profile_plan_and_bbpack_archive(tmp_path: Path):
    import bbpack as bbpack_mod

    profs = {p["id"] for p in MOD.list_profiles()}
    assert "ming-npu-v79" in profs
    assert "_ming_qnn" not in profs

    priv_key = tmp_path / "ming_ed25519.pem"
    pub_key = tmp_path / "ming_ed25519.pub"
    subprocess.run(
        [
            sys.executable,
            str(MOD.REPO_ROOT / "scripts" / "bbpack.py"),
            "keygen",
            "--private-key",
            str(priv_key),
            "--public-key-out",
            str(pub_key),
        ],
        check=True,
    )
    pub_hex = pub_key.read_text(encoding="utf-8").strip()

    fp = "1a2af02c09f2b35b24005d87a872ce36"
    qtts_path = tmp_path / "ming.qtts"
    _make_fake_qtts(qtts_path, fp, encoder_stripped=True, arch="ming_dense")

    args = MOD.parse_args(
        [
            "--profile",
            "ming-npu-v79",
            "--mode",
            "bbpack",
            "--no-local-config",
            "--model",
            str(qtts_path),
            "--bbpack-signing-key",
            str(priv_key),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    plan = MOD.resolve_plan(args)
    assert plan.profile_id == "ming-npu-v79"
    assert plan.model_id == "ming_dense"
    assert plan.model_asset_name == "ming.qtts"
    assert plan.require_voice_cloning is False
    assert plan.slim_npu is False
    assert plan.hexagon_arch == "v79"
    assert len(plan.subgraphs) == 14
    assert {"ming.dit", "ming.feedback", "ming.wave0", "ming.wave5", "ming.prefill0", "ming.prefill5"} <= set(plan.subgraphs)

    accel_dir = tmp_path / "accel_bundle"
    accel_dir.mkdir()
    subgraphs_meta = {}
    for sg in plan.subgraphs:
        fname = f"{sg}.ctx.onnx"
        payload = f"MINI_CTX_{sg}".encode("utf-8")
        (accel_dir / fname).write_bytes(payload)
        subgraphs_meta[sg] = {
            "onnx_ir_version": 10,
            "qnn_sdk_version": "2.48.40",
            "files": {fname: hashlib.sha256(payload).hexdigest()},
        }
    (accel_dir / "accel_bundle_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runtime_abi": 3,
                "backend_id": "qnn",
                "target_tag": "qnn:v79",
                "model_fp": fp,
                "subgraphs": subgraphs_meta,
            }
        ),
        encoding="utf-8",
    )

    out_bbpack = tmp_path / "out" / "bellbird-ming-v79.bbpack"
    res = MOD.build_bbpack_archive(
        pack_id=plan.package_name,
        model_id=plan.model_id,
        pack_version=plan.version_tag,
        target_arch=plan.hexagon_arch,
        min_app_version_code=plan.min_app_version_code,
        out_bbpack=out_bbpack,
        model_qtts=qtts_path,
        model_asset_name=plan.model_asset_name,
        accel_backend=plan.accel_backend,
        accel_bundle_dir=accel_dir,
        qnn_sdk_version="2.48.40",
        signing_key=priv_key,
    )
    assert res["signed"] is True
    assert res["model_id"] == "ming_dense"
    assert res["file_count"] == 16
    verified = bbpack_mod.verify_bbpack(out_bbpack, public_key_hex=pub_hex, require_signature=True)
    assert verified["ok"] is True
    assert verified["signatureVerified"] is True
    assert verified["modelId"] == "ming_dense"
    assert verified["modelFile"] == "ming.qtts"


def test_release_version_auto_derives_version_code_and_blocks_downgrade():
    plan_final = MOD.resolve_plan(
        MOD.parse_args(["--no-local-config", "--profile", "voxcpm2-core-qcom", "--version", "v0.4.0"])
    )
    assert plan_final.build_number == 40099

    plan_rc = MOD.resolve_plan(
        MOD.parse_args(["--no-local-config", "--profile", "voxcpm2-core-qcom", "--version", "v0.4.0-rc.1"])
    )
    assert plan_rc.build_number == 40001
    assert plan_rc.build_number < plan_final.build_number

    # Non-release dev tag keeps profile default_build_number (20 for voxcpm2-core-qcom).
    plan_dev = MOD.resolve_plan(
        MOD.parse_args(["--no-local-config", "--profile", "voxcpm2-core-qcom", "--version", "v1.0.0-beta.7"])
    )
    assert plan_dev.build_number == 20

    # Explicit lower --build-number on a release tag MUST fail doctor preflight unless --allow-downgrade.
    low_plan = MOD.resolve_plan(
        MOD.parse_args([
            "--no-local-config",
            "--profile",
            "voxcpm2-core-qcom",
            "--version",
            "v0.4.0",
            "--build-number",
            "1",
        ])
    )
    _, checks_low, _ = MOD.run_doctor(low_plan)
    vc_check_low = {c.id: c for c in checks_low}["release_version_code"]
    assert vc_check_low.status == "fail"
    assert "40099" in vc_check_low.summary

    plan_override = MOD.resolve_plan(
        MOD.parse_args([
            "--no-local-config",
            "--profile",
            "voxcpm2-core-qcom",
            "--version",
            "v0.4.0",
            "--build-number",
            "1",
            "--allow-downgrade",
        ])
    )
    _, checks_override, _ = MOD.run_doctor(plan_override)
    assert {c.id: c for c in checks_override}["release_version_code"].status == "ok"


def test_doctor_fails_closed_when_release_manifest_missing_or_corrupt(tmp_path: Path, monkeypatch):
    plan = MOD.resolve_plan(
        MOD.parse_args(["--no-local-config", "--profile", "voxcpm2-core-qcom", "--version", "v0.4.0"])
    )
    plan_allow = MOD.resolve_plan(
        MOD.parse_args([
            "--no-local-config",
            "--profile",
            "voxcpm2-core-qcom",
            "--version",
            "v0.4.0",
            "--allow-downgrade",
        ])
    )

    # 1. Missing build/release-manifest.json MUST fail closed (even with --allow-downgrade).
    missing_manifest = tmp_path / "does-not-exist.json"
    monkeypatch.setattr(MOD.release_catalog, "MANIFEST", missing_manifest)
    for p in (plan, plan_allow):
        ok, checks, _ = MOD.run_doctor(p)
        assert ok is False
        chk = {c.id: c for c in checks}["release_version_code"]
        assert chk.status == "fail"
        assert "not found" in chk.summary.lower()

    # 2. Corrupt JSON manifest MUST fail closed.
    corrupt_manifest = tmp_path / "corrupt.json"
    corrupt_manifest.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(MOD.release_catalog, "MANIFEST", corrupt_manifest)
    ok, checks, _ = MOD.run_doctor(plan)
    assert ok is False
    chk = {c.id: c for c in checks}["release_version_code"]
    assert chk.status == "fail"
    assert "Failed to parse release manifest" in chk.summary

    # 3. Empty JSON object (no core_qcom entries) MUST fail closed.
    empty_manifest = tmp_path / "empty.json"
    empty_manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(MOD.release_catalog, "MANIFEST", empty_manifest)
    ok, checks, _ = MOD.run_doctor(plan)
    assert ok is False
    assert {c.id: c for c in checks}["release_version_code"].status == "fail"

    # 4. Invalid version_code type in manifest MUST fail closed.
    bad_vc_manifest = tmp_path / "bad_vc.json"
    bad_vc_manifest.write_text(
        json.dumps({"stable": {"core_qcom": {"tag": "v0.4.0", "version_code": "40099"}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(MOD.release_catalog, "MANIFEST", bad_vc_manifest)
    ok, checks, _ = MOD.run_doctor(plan)
    assert ok is False
    assert {c.id: c for c in checks}["release_version_code"].status == "fail"

    # 5. Mandatory v0.5.0-rc.1 with null / missing / mismatched version_code MUST fail closed
    # so v0.4.0 doctor check cannot falsely pass.
    for case_name, core_entry in (
        ("null", {"tag": "v0.5.0-rc.1", "version_code": None}),
        ("missing", {"tag": "v0.5.0-rc.1"}),
        ("mismatched", {"tag": "v0.5.0-rc.1", "version_code": 1}),
    ):
        case_manifest = tmp_path / f"bad_{case_name}.json"
        case_manifest.write_text(
            json.dumps({"preview": {"core_qcom": core_entry}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(MOD.release_catalog, "MANIFEST", case_manifest)
        ok, checks, _ = MOD.run_doctor(plan)
        assert ok is False, case_name
        assert {c.id: c for c in checks}["release_version_code"].status == "fail", case_name


def test_verify_apk_release_gates_checks_version_code_and_name(tmp_path: Path, monkeypatch):
    apk = tmp_path / "dummy.apk"
    apk.write_bytes(b"PK")

    class _FakeCompleted:
        def __init__(self, stdout: str):
            self.stdout = stdout
            self.returncode = 0

    def fake_subprocess_run(cmd, *args, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if "apksigner" in cmd_list[0]:
            return _FakeCompleted(
                "Signer #1 certificate DN: CN=Bellbird Release\n"
                "Signer #1 certificate SHA-256 digest: " + "a" * 64 + "\n"
            )
        if "permissions" in cmd_list:
            return _FakeCompleted("package: io.bellbird.tts\n")
        if "badging" in cmd_list:
            return _FakeCompleted(
                "package: name='io.bellbird.tts' versionCode='40099' versionName='0.4.0' platformBuildVersionName='15'\n"
            )
        return _FakeCompleted("")

    monkeypatch.setattr(MOD.subprocess, "run", fake_subprocess_run)

    # Matching versionCode and versionName pass cleanly.
    MOD._verify_apk_release_gates(
        apk_path=apk,
        zipalign=Path("zipalign"),
        apksigner=Path("apksigner"),
        aapt2=Path("aapt2"),
        base_env={},
        key_props=None,
        java_home=None,
        require_16kb_align=False,
        allow_debug_sign=False,
        forbid_permissions=("android.permission.QUERY_ALL_PACKAGES",),
        expected_version_code=40099,
        expected_version_name="0.4.0",
    )

    # Mismatched versionCode MUST fail release gate.
    with pytest.raises(RuntimeError, match="APK versionCode mismatch"):
        MOD._verify_apk_release_gates(
            apk_path=apk,
            zipalign=Path("zipalign"),
            apksigner=Path("apksigner"),
            aapt2=Path("aapt2"),
            base_env={},
            key_props=None,
            java_home=None,
            require_16kb_align=False,
            allow_debug_sign=False,
            forbid_permissions=("android.permission.QUERY_ALL_PACKAGES",),
            expected_version_code=1,
            expected_version_name="0.4.0",
        )

    # Mismatched versionName MUST fail release gate.
    with pytest.raises(RuntimeError, match="APK versionName mismatch"):
        MOD._verify_apk_release_gates(
            apk_path=apk,
            zipalign=Path("zipalign"),
            apksigner=Path("apksigner"),
            aapt2=Path("aapt2"),
            base_env={},
            key_props=None,
            java_home=None,
            require_16kb_align=False,
            allow_debug_sign=False,
            forbid_permissions=("android.permission.QUERY_ALL_PACKAGES",),
            expected_version_code=40099,
            expected_version_name="0.3.0",
        )
