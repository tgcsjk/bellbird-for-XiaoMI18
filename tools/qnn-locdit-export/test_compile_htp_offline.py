"""Unit tests for the reproducible multi-SoC offline QNN HTP compiler."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile_htp_offline as cho


def test_hexagon_target_table_matches_w4a16_boundary() -> None:
    assert set(cho.HEXAGON_TARGETS.keys()) == {"v69", "v73", "v75", "v79", "v81", "v85"}
    assert cho.HEXAGON_TARGETS["v85"].soc_model == "113"
    assert cho.HEXAGON_TARGETS["v85"].htp_arch == "85"
    assert cho.HEXAGON_TARGETS["v69"].native_w4a16 is False
    for arch in ("v73", "v75", "v79", "v81", "v85"):
        assert cho.HEXAGON_TARGETS[arch].native_w4a16 is True


def test_ort_qnn_sdk_version_mapping() -> None:
    assert cho.map_ort_qnn_to_sdk_version("2.4") == "2.48.0"
    assert cho.map_ort_qnn_to_sdk_version("2.4.0") == "2.48.0"
    assert cho.map_ort_qnn_to_sdk_version("2.9") == "2.53.0"
    assert cho.map_ort_qnn_to_sdk_version("2.9.0") == "2.53.0"
    assert cho.map_ort_qnn_to_sdk_version("9.9.0") is None
    assert cho.map_ort_qnn_to_sdk_version(None) is None


def test_plan_compile_jobs_enforces_lm_guards_including_standalone_pf16(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "voxcpm2.base_lm.p0.onnx").write_bytes(b"m1")
    (in_dir / "voxcpm2.base_lm.p0.pf16.onnx").write_bytes(b"m16")
    (in_dir / "voxcpm2.res_lm.onnx").write_bytes(b"res-m1-only")
    (in_dir / "voxcpm2.locdit.b1.onnx").write_bytes(b"locdit")

    jobs = cho.plan_compile_jobs(
        in_dir,
        out_dir,
        cho.HEXAGON_TARGETS["v79"],
        [
            "voxcpm2.base_lm.p0",
            "voxcpm2.base_lm.p1.pf16",
            "voxcpm2.res_lm",
            "voxcpm2.locdit.b1",
        ],
    )
    assert [(j.subgraph, j.kind, j.is_lm) for j in jobs] == [
        ("voxcpm2.base_lm.p0", "lm_weight_shared", True),
        ("voxcpm2.base_lm.p1.pf16", "standalone", True),
        ("voxcpm2.res_lm", "standalone", True),
        ("voxcpm2.locdit.b1", "standalone", False),
    ]
    assert len(jobs[0].outputs) == 2
    assert jobs[0].outputs[1].name == "voxcpm2.base_lm.p0.pf16.ctx.onnx"

    # Both base and standalone `.pf16` LM shards are rejected on v69.
    for sg in ("voxcpm2.base_lm.p0", "voxcpm2.base_lm.p0.pf16"):
        with pytest.raises(ValueError, match="requires native W4A16"):
            cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v69"], [sg])

    # Unsafe subgraph names are rejected.
    for bad in ("", "../evil", "a/b", r"a\b", ".hidden"):
        with pytest.raises(ValueError, match="Unsafe|Invalid"):
            cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v79"], [bad])


def test_clear_previous_outputs_preserves_sibling_prefix_and_unrelated_files(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "voxcpm2.res_lm.onnx").write_bytes(b"m1")
    (in_dir / "voxcpm2.res_lm.pf16.onnx").write_bytes(b"m16")

    jobs = cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v79"], ["voxcpm2.res_lm"])
    job = jobs[0]

    # Files owned by job
    owned = [
        out_dir / "voxcpm2.res_lm.ctx.onnx",
        out_dir / "voxcpm2.res_lm.pf16.ctx.onnx",
        out_dir / "voxcpm2.res_lm.ctx_qnn.bin",
    ]
    # Sibling-prefix and unrelated files that MUST NOT be deleted
    preserved = [
        out_dir / "voxcpm2.res_lm.b4.ctx.onnx",
        out_dir / "voxcpm2.res_lm.b4.ctx_qnn.bin",
        out_dir / "voxcpm2.locdit.b1.ctx.onnx",
    ]
    for p in owned + preserved:
        p.write_bytes(b"data")

    removed = cho.clear_previous_outputs(out_dir, job)
    assert {p.name for p in removed} == {p.name for p in owned}
    for p in owned:
        assert not p.exists()
    for p in preserved:
        assert p.exists()


def test_validate_inputs_and_dirs_checks_inplace_and_all_inputs_upfront(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "voxcpm2.locdit.b1.onnx").write_bytes(b"ok")

    jobs = cho.plan_compile_jobs(
        in_dir,
        out_dir,
        cho.HEXAGON_TARGETS["v79"],
        ["voxcpm2.locdit.b1", "voxcpm2.locenc.b1"],
    )
    with pytest.raises(FileNotFoundError, match="voxcpm2.locenc.b1.onnx"):
        cho.validate_inputs_and_dirs(in_dir, out_dir, jobs)

    with pytest.raises(ValueError, match="in-place"):
        cho.validate_inputs_and_dirs(in_dir, in_dir, jobs[:1])


def test_build_manifest_scopes_strictly_to_compiled_jobs(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "voxcpm2.res_lm.onnx").write_bytes(b"m1")
    (in_dir / "voxcpm2.res_lm.pf16.onnx").write_bytes(b"m16")

    jobs = cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v79"], ["voxcpm2.res_lm"])
    (out_dir / "voxcpm2.res_lm.ctx.onnx").write_bytes(b"shell-m1")
    (out_dir / "voxcpm2.res_lm.pf16.ctx.onnx").write_bytes(b"shell-m16")
    (out_dir / "voxcpm2.res_lm.ctx_qnn.bin").write_bytes(b"shared-weights")
    # Stale artifact from another target/subgraph must NOT be stamped as v79.
    (out_dir / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(b"stale-v75")
    (out_dir / "unrelated.txt").write_text("ignore", encoding="utf-8")

    manifest = cho.build_manifest(
        out_dir=out_dir,
        target=cho.HEXAGON_TARGETS["v79"],
        jobs=jobs,
        ort_version="1.32.0",
        ort_qnn_pkg_version="2.4.0",
        qnn_sdk_version="2.48.0",
        ir_version=10,
    )
    names = [a["name"] for a in manifest["artifacts"]]
    assert names == [
        "voxcpm2.res_lm.ctx.onnx",
        "voxcpm2.res_lm.ctx_qnn.bin",
        "voxcpm2.res_lm.pf16.ctx.onnx",
    ]
    assert manifest["onnx_ir_version"] == 10
    assert manifest["onnxruntime_qnn_version"] == "2.4.0"
    assert manifest["qnn_sdk_version"] == "2.48.0"
    assert json.loads(json.dumps(manifest))["target_arch"] == "v79"


def test_cap_ir_version_downgrades_only_when_above_cap(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import helper

    def save_dummy(path: Path, ir_ver: int) -> None:
        g = helper.make_graph([], "empty", [], [])
        m = helper.make_model(g, ir_version=ir_ver)
        onnx.save(m, str(path))

    p_high = tmp_path / "high.ctx.onnx"
    p_low = tmp_path / "low.ctx.onnx"
    save_dummy(p_high, 14)
    save_dummy(p_low, 9)

    assert cho.cap_ir_version(p_high, 10) is True
    assert onnx.load(str(p_high)).ir_version == 10

    assert cho.cap_ir_version(p_low, 10) is False
    assert onnx.load(str(p_low)).ir_version == 9


def test_cli_dry_run_exits_zero(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    rc = cho.main(
        [
            "--arch",
            "v75",
            "--in-dir",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--subgraphs",
            "voxcpm2.locdit.b1",
            "voxcpm2.locenc.b1",
            "--dry-run",
        ]
    )
    assert rc == 0


def _pb_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            b |= 0x80
        out.append(b)
        if not v:
            break
    return bytes(out)


def _pb_bytes(field: int, payload: bytes) -> bytes:
    return _pb_varint((field << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_int(field: int, val: int) -> bytes:
    return _pb_varint((field << 3) | 0) + _pb_varint(val)


def _pb_metadata(metadata: dict[str, str] | None) -> bytes:
    if not metadata:
        return b""
    out = bytearray()
    for k, v in metadata.items():
        out.extend(_pb_bytes(14, _pb_bytes(1, k.encode("utf-8")) + _pb_bytes(2, v.encode("utf-8"))))
    return bytes(out)


def _make_minimal_onnx(metadata: dict[str, str] | None = None, ir_version: int = 10) -> bytes:
    return _pb_int(1, ir_version) + _pb_bytes(7, b"") + _pb_metadata(metadata)


def _make_epctx_onnx(
    embed_mode: int,
    ctx_val: str,
    ir_version: int = 10,
    ep_sdk_version: str | None = "v2.48.40.260702151143",
) -> bytes:
    attr_embed = _pb_bytes(1, b"embed_mode") + _pb_int(3, embed_mode)
    attr_ctx = _pb_bytes(1, b"ep_cache_context") + _pb_bytes(4, ctx_val.encode("utf-8"))
    node = _pb_bytes(4, b"EPContext") + _pb_bytes(5, attr_embed) + _pb_bytes(5, attr_ctx)
    if ep_sdk_version is not None:
        attr_sdk = _pb_bytes(1, b"ep_sdk_version") + _pb_bytes(4, ep_sdk_version.encode("utf-8"))
        node += _pb_bytes(5, attr_sdk)
    graph = _pb_bytes(1, node)
    return _pb_int(1, ir_version) + _pb_bytes(7, graph)


def test_build_accel_bundle_manifest_binds_external_weights_and_migrates_legacy(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    target = cho.HEXAGON_TARGETS["v79"]
    jobs = cho.plan_compile_jobs(in_dir, out_dir, target, ["voxcpm2.locdit.b1"])
    ctx_path = out_dir / "voxcpm2.locdit.b1.ctx.onnx"
    bin_path = out_dir / "voxcpm2.locdit.b1.ctx_qnn.bin"
    ctx_path.write_bytes(_make_epctx_onnx(0, bin_path.name))
    fp = "0123456789abcdef0123456789abcdef"

    # Missing external weight referenced by EPContext(embed_mode=0) MUST fail loudly!
    with pytest.raises(FileNotFoundError, match="ctx_qnn.bin"):
        cho.build_accel_bundle_manifest(out_dir, target, jobs, fp)

    bin_path.write_bytes(b"SHARED_QNN_WEIGHTS_V79")
    bundle = cho.build_accel_bundle_manifest(out_dir, target, jobs, fp, opt_mode="3")
    assert bundle["schema_version"] == 1
    assert bundle["runtime_abi"] == 3
    assert bundle["backend_id"] == "qnn"
    assert bundle["target_tag"] == "qnn:v79"
    assert bundle["model_fp"] == fp
    assert bundle["compile_options"] == {
        "htp_arch": "v79",
        "opt_mode": "3",
        "fp16_precision": True,
        "onnx_ir_version": 10,
    }
    assert bundle["runtime_compat"] == {"qnn_sdk_version": "2.48.40"}
    assert bundle["subgraphs"]["voxcpm2.locdit.b1"]["onnx_ir_version"] == 10
    assert bundle["subgraphs"]["voxcpm2.locdit.b1"]["qnn_sdk_version"] == "2.48.40"
    files = bundle["subgraphs"]["voxcpm2.locdit.b1"]["files"]
    assert files["voxcpm2.locdit.b1.ctx.onnx"] == cho.sha256_file(ctx_path)
    assert files["voxcpm2.locdit.b1.ctx_qnn.bin"] == cho.sha256_file(bin_path)

    # CLI `--emit-bundle-manifest-only` on a 3-shard LM bundle with `.pf16.ctx.onnx` + `.ctx_qnn.bin`
    # and ZERO source `.onnx` files in `in_dir` MUST discover and list all 3 `.pf16.ctx.onnx` pairs!
    mig_dir = tmp_path / "mig_3shard"
    mig_dir.mkdir()
    lm_sgs = ["voxcpm2.base_lm.p0", "voxcpm2.base_lm.p1", "voxcpm2.res_lm"]
    for sg in lm_sgs:
        b = mig_dir / f"{sg}.ctx_qnn.bin"
        b.write_bytes(f"BIN_{sg}".encode("utf-8"))
        (mig_dir / f"{sg}.ctx.onnx").write_bytes(_make_lm_epctx_onnx(b.name, 256))
        (mig_dir / f"{sg}.pf16.ctx.onnx").write_bytes(_make_lm_epctx_onnx(b.name, 256))

    rc = cho.main(
        [
            "--arch",
            "v79",
            "--out-dir",
            str(mig_dir),
            "--subgraphs",
            *lm_sgs,
            "--model-fp",
            fp,
            "--emit-bundle-manifest-only",
        ]
    )
    assert rc == 0
    written = json.loads((mig_dir / "accel_bundle_manifest.json").read_text(encoding="utf-8"))
    for sg in lm_sgs:
        sg_files = written["subgraphs"][sg]["files"]
        assert f"{sg}.ctx.onnx" in sg_files
        assert f"{sg}.pf16.ctx.onnx" in sg_files
        assert f"{sg}.ctx_qnn.bin" in sg_files

    # Orphan `.pf16.ctx.onnx` without primary `.ctx.onnx` MUST be rejected!
    orphan_dir = tmp_path / "mig_orphan"
    orphan_dir.mkdir()
    (orphan_dir / "voxcpm2.res_lm.pf16.ctx.onnx").write_bytes(_make_epctx_onnx(1, "embedded"))
    with pytest.raises(FileNotFoundError, match="Orphan"):
        cho.plan_migration_jobs(orphan_dir, target, ["voxcpm2.res_lm"])

    # Non-dry-run without `--model-fp` MUST fail loudly instead of emitting an un-openable bundle.
    with pytest.raises(ValueError, match="--model-fp"):
        cho.main(
            [
                "--arch",
                "v79",
                "--out-dir",
                str(mig_dir),
                "--subgraphs",
                "voxcpm2.res_lm",
                "--emit-bundle-manifest-only",
            ]
        )

    # Actual graph with ir_version=13 (> 10 ceiling) MUST be explicitly rejected instead of mislabeling IR=10!
    ir13_dir = tmp_path / "mig_ir13"
    ir13_dir.mkdir()
    (ir13_dir / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(
        _make_epctx_onnx(1, "embedded", ir_version=13, ep_sdk_version="v2.42.0.251225135753_193295")
    )
    ir13_jobs = cho.plan_migration_jobs(ir13_dir, target, ["voxcpm2.locdit.b1"])
    with pytest.raises(ValueError, match="ir_version=13"):
        cho.build_accel_bundle_manifest(ir13_dir, target, ir13_jobs, fp)

    # Missing EPContext.ep_sdk_version MUST fail instead of fabricating a fake "2.48.0"!
    nosdk_dir = tmp_path / "mig_nosdk"
    nosdk_dir.mkdir()
    (nosdk_dir / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(
        _make_epctx_onnx(1, "embedded", ir_version=10, ep_sdk_version=None)
    )
    nosdk_jobs = cho.plan_migration_jobs(nosdk_dir, target, ["voxcpm2.locdit.b1"])
    with pytest.raises(ValueError, match="ep_sdk_version"):
        cho.build_accel_bundle_manifest(nosdk_dir, target, nosdk_jobs, fp)

    # QNN 2.53.x LM graph (with leading `v`) MUST be accepted cleanly after 4D residual layout cutover!
    ok253_dir = tmp_path / "mig_253"
    ok253_dir.mkdir()
    (ok253_dir / "voxcpm2.base_lm.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx(
            "embedded",
            256,
            ir_version=10,
            ep_sdk_version="v2.53.0.260801",
            embed_mode=1,
        )
    )
    ok253_jobs = cho.plan_migration_jobs(ok253_dir, target, ["voxcpm2.base_lm.p0"])
    bundle_253 = cho.build_accel_bundle_manifest(ok253_dir, target, ok253_jobs, fp)
    assert bundle_253["runtime_compat"]["qnn_sdk_version"] == "2.53.0"
    assert bundle_253["subgraphs"]["voxcpm2.base_lm.p0"]["qnn_sdk_version"] == "2.53.0"

    # Truncated nested protobuf field exceeding parent bounds MUST raise ValueError (never BufferError!).
    trunc_path = tmp_path / "truncated_nested.ctx.onnx"
    # ModelProto field 7 (GraphProto len=4) containing NodeProto field 1 claiming len=99 (overflows parent end!)
    bad_graph = _pb_varint((1 << 3) | 2) + _pb_varint(99) + b"\x00\x00"
    trunc_path.write_bytes(_pb_int(1, 10) + _pb_bytes(7, bad_graph) + b"\x00" * 128)
    with pytest.raises(ValueError, match="truncated"):
        cho.inspect_onnx_ctx_file(trunc_path)

    # Normal compile parameter chain: wheel `onnxruntime-qnn 2.4.0` maps to coarse family `2.48.0`,
    # while compiled `.ctx.onnx` carries exact `v2.48.40.260702151143`. Passing `qnn_sdk_version=None`
    # (as `execute_jobs` does) MUST succeed and record exact `2.48.40` (while explicit mismatch still fails!).
    assert cho.map_ort_qnn_to_sdk_version("2.4.0") == "2.48.0"
    bundle_auto = cho.build_accel_bundle_manifest(out_dir, target, jobs, fp, qnn_sdk_version=None)
    assert bundle_auto["runtime_compat"]["qnn_sdk_version"] == "2.48.40"
    with pytest.raises(ValueError, match="conflicts with explicit"):
        cho.build_accel_bundle_manifest(out_dir, target, jobs, fp, qnn_sdk_version="2.48.0")

    # Graph with ZERO EPContext nodes MUST be rejected even with explicit --qnn-sdk-version!
    no_ep_dir = tmp_path / "mig_no_ep"
    no_ep_dir.mkdir()
    plain_node = _pb_bytes(4, b"Relu")
    (no_ep_dir / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(_pb_int(1, 10) + _pb_bytes(7, _pb_bytes(1, plain_node)))
    no_ep_jobs = cho.plan_migration_jobs(no_ep_dir, target, ["voxcpm2.locdit.b1"])
    with pytest.raises(ValueError, match="zero EPContext"):
        cho.build_accel_bundle_manifest(no_ep_dir, target, no_ep_jobs, fp, qnn_sdk_version="2.48.40")

    # Graph with TWO EPContext nodes where 2nd omits `ep_sdk_version` MUST be rejected!
    two_ep_path = tmp_path / "two_ep_partial.ctx.onnx"
    ep1 = (
        _pb_bytes(4, b"EPContext")
        + _pb_bytes(5, _pb_bytes(1, b"embed_mode") + _pb_int(3, 1))
        + _pb_bytes(5, _pb_bytes(1, b"ep_cache_context") + _pb_bytes(4, b"embedded"))
        + _pb_bytes(5, _pb_bytes(1, b"ep_sdk_version") + _pb_bytes(4, b"v2.48.40.260702151143"))
    )
    ep2 = (
        _pb_bytes(4, b"EPContext")
        + _pb_bytes(5, _pb_bytes(1, b"embed_mode") + _pb_int(3, 1))
        + _pb_bytes(5, _pb_bytes(1, b"ep_cache_context") + _pb_bytes(4, b"embedded"))
    )
    two_ep_path.write_bytes(_pb_int(1, 10) + _pb_bytes(7, _pb_bytes(1, ep1) + _pb_bytes(1, ep2)))
    with pytest.raises(ValueError, match="ep_sdk_version"):
        cho.inspect_onnx_ctx_file(two_ep_path)


def test_main_normal_compile_forwards_expected_qnn_sdk_and_uses_real_ctx_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise main() -> execute_jobs() -> build_accel_bundle_manifest() with mocked ORT QNN EP."""
    import types

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "voxcpm2.locdit.b1.onnx").write_bytes(b"SRC_ONNX")
    fp = "0123456789abcdef0123456789abcdef"

    # Mock `onnxruntime` and `onnxruntime_qnn` so `execute_jobs` emits a real `.ctx.onnx` carrying v2.48.40.
    class FakeSO:
        def __init__(self) -> None:
            self.cfg: dict[str, str] = {}
            self.intra_op_num_threads = 1
            self.inter_op_num_threads = 1

        def add_session_config_entry(self, k: str, v: str) -> None:
            self.cfg[k] = v

        def add_provider_for_devices(self, devs: object, opts: object) -> None:
            self.cfg["_opts"] = str(opts)

    class FakeSession:
        def __init__(self, inp: str, sess_options: FakeSO) -> None:
            ctx_path = Path(sess_options.cfg["ep.context_file_path"])
            ctx_path.write_bytes(
                _make_epctx_onnx(1, "embedded", ir_version=10, ep_sdk_version="v2.48.40.260702151143")
            )

    fake_ort = types.SimpleNamespace(
        __version__="1.32.0",
        SessionOptions=FakeSO,
        InferenceSession=FakeSession,
        register_execution_provider_library=lambda *a, **kw: None,
        get_ep_devices=lambda: [types.SimpleNamespace(ep_name="QNNExecutionProvider")],
    )
    fake_oq = types.SimpleNamespace(__file__=str(tmp_path / "fake_oq" / "__init__.py"))
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "onnxruntime_qnn", fake_oq)
    monkeypatch.setattr(cho, "_detect_qnn_versions", lambda: ("2.4.0", "2.48.0"))
    monkeypatch.setattr(cho, "cap_ir_version", lambda p, cap: False)

    # 1. Default normal CLI compile (no `--qnn-sdk-version`): succeeds on real `v2.48.40` even though
    #    wheel 2.4.0 coarse family is `2.48.0`, and records exact `2.48.40` in BOTH manifests!
    rc = cho.main(
        [
            "--arch",
            "v79",
            "--in-dir",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--subgraphs",
            "voxcpm2.locdit.b1",
            "--model-fp",
            fp,
        ]
    )
    assert rc == 0
    bundle = json.loads((out_dir / "accel_bundle_manifest.json").read_text(encoding="utf-8"))
    legacy = json.loads((out_dir / "htp_manifest.json").read_text(encoding="utf-8"))
    assert bundle["runtime_compat"]["qnn_sdk_version"] == "2.48.40"
    assert legacy["qnn_sdk_version"] == "2.48.40"

    # 2. Explicit `--qnn-sdk-version 2.48.0` on normal CLI compile MUST be forwarded & rejected!
    with pytest.raises(ValueError, match="conflicts with explicit"):
        cho.main(
            [
                "--arch",
                "v79",
                "--in-dir",
                str(in_dir),
                "--out-dir",
                str(out_dir),
                "--subgraphs",
                "voxcpm2.locdit.b1",
                "--model-fp",
                fp,
                "--qnn-sdk-version",
                "2.48.0",
            ]
        )


def _make_lm_epctx_onnx(
    ctx_val: str,
    lm_max_seq: int | None,
    ir_version: int = 10,
    ep_sdk_version: str = "v2.48.40.260702151143",
    embed_mode: int = 0,
    elem_type: int = 1,
    dim_param: bytes | None = None,
    batch: int = 1,
    kv_heads: int = 2,
    head_dim: int = 128,
    metadata: dict[str, str] | None = None,
) -> bytes:
    attr_embed = _pb_bytes(1, b"embed_mode") + _pb_int(3, embed_mode)
    attr_ctx = _pb_bytes(1, b"ep_cache_context") + _pb_bytes(4, ctx_val.encode("utf-8"))
    attr_sdk = _pb_bytes(1, b"ep_sdk_version") + _pb_bytes(4, ep_sdk_version.encode("utf-8"))
    node = (
        _pb_bytes(4, b"EPContext")
        + _pb_bytes(5, attr_embed)
        + _pb_bytes(5, attr_ctx)
        + _pb_bytes(5, attr_sdk)
    )
    graph = _pb_bytes(1, node)
    if lm_max_seq is not None or dim_param is not None:
        dim2 = b""
        if lm_max_seq is not None:
            # Protobuf int64 negative values are 10-byte two's-complement varints.
            dim2 += _pb_int(1, lm_max_seq & ((1 << 64) - 1))
        if dim_param is not None:
            dim2 += _pb_bytes(2, dim_param)
        dims_payload = (
            _pb_bytes(1, _pb_int(1, batch))
            + _pb_bytes(1, _pb_int(1, kv_heads & ((1 << 64) - 1)))
            + _pb_bytes(1, dim2)
            + _pb_bytes(1, _pb_int(1, head_dim & ((1 << 64) - 1)))
        )
        tensor_type = _pb_int(1, elem_type) + _pb_bytes(2, dims_payload)
        type_proto = _pb_bytes(1, tensor_type)
        k_in_0 = _pb_bytes(1, b"k_in_0") + _pb_bytes(2, type_proto)
        graph += _pb_bytes(11, k_in_0)
    return _pb_int(1, ir_version) + _pb_bytes(7, graph) + _pb_metadata(metadata)


def test_bundle_manifest_extracts_lm_max_seq_and_rejects_mismatch(tmp_path: Path) -> None:
    out_dir = tmp_path / "graphs"
    out_dir.mkdir()
    (out_dir / "voxcpm2.base_lm.p0.ctx_qnn.bin").write_bytes(b"BIN_P0")
    (out_dir / "voxcpm2.res_lm.ctx_qnn.bin").write_bytes(b"BIN_RES")
    (out_dir / "voxcpm2.base_lm.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 512)
    )
    (out_dir / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 512)
    )
    (out_dir / "voxcpm2.res_lm.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.res_lm.ctx_qnn.bin", 512)
    )

    jobs = cho.plan_migration_jobs(
        out_dir, cho.HEXAGON_TARGETS["v79"], ["voxcpm2.base_lm.p0", "voxcpm2.res_lm"]
    )
    manifest = cho.build_accel_bundle_manifest(
        out_dir, cho.HEXAGON_TARGETS["v79"], jobs, "0123456789abcdef0123456789abcdef"
    )
    assert manifest["compile_options"]["lm_max_seq"] == 512

    # Sibling `.pf16.ctx.onnx` mismatch against primary `.ctx.onnx` must fail fast!
    (out_dir / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 256)
    )
    with pytest.raises(ValueError, match="siblings disagree on LM static KV max_seq"):
        cho.build_accel_bundle_manifest(
            out_dir, cho.HEXAGON_TARGETS["v79"], jobs, "0123456789abcdef0123456789abcdef"
        )
    (out_dir / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 512)
    )

    # Missing, dynamic (`dim_param`), negative, or non-FLOAT `k_in_0` on LM graph MUST fail closed!
    for bad_bytes in (
        _make_lm_epctx_onnx("voxcpm2.res_lm.ctx_qnn.bin", None),
        _make_lm_epctx_onnx("voxcpm2.res_lm.ctx_qnn.bin", 512, dim_param=b"max_seq"),
        _make_lm_epctx_onnx("voxcpm2.res_lm.ctx_qnn.bin", -512),
        _make_lm_epctx_onnx("voxcpm2.res_lm.ctx_qnn.bin", 512, elem_type=10),
    ):
        (out_dir / "voxcpm2.res_lm.ctx.onnx").write_bytes(bad_bytes)
        with pytest.raises(ValueError, match="missing a valid static FLOAT k_in_0"):
            cho.build_accel_bundle_manifest(
                out_dir, cho.HEXAGON_TARGETS["v79"], jobs, "0123456789abcdef0123456789abcdef"
            )

    # Mismatched KV window between shards must fail fast!
    (out_dir / "voxcpm2.res_lm.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.res_lm.ctx_qnn.bin", 256)
    )
    with pytest.raises(ValueError, match="disagree on static KV max_seq"):
        cho.build_accel_bundle_manifest(
            out_dir, cho.HEXAGON_TARGETS["v79"], jobs, "0123456789abcdef0123456789abcdef"
        )


@pytest.mark.parametrize("suffix,batch", [("", 4), (".pf16", 4), (".b4", 1)])
def test_lm_batch_must_match_context_name(tmp_path, suffix, batch):
    name = "voxcpm2.res_lm" + suffix
    ctx = tmp_path / f"{name}.ctx.onnx"
    ctx.write_bytes(_make_lm_epctx_onnx("shared.bin", 512, batch=batch))
    target = cho.HEXAGON_TARGETS["v79"]
    jobs = cho.plan_migration_jobs(tmp_path, target, [name])
    with pytest.raises(ValueError, match="k_in_0"):
        cho.build_accel_bundle_manifest(tmp_path, target, jobs, "a" * 32)


def test_derive_lm_b4(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    src, dst = tmp_path / "lm.onnx", tmp_path / "lm.b4.onnx"
    graph = h.make_graph(
        [h.make_node("Reshape", ["x", "shape_out"], ["y"])], "lm",
        [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2])],
        [h.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2])],
        [h.make_tensor("shape_out", onnx.TensorProto.INT64, [2], [1, 2])],
    )
    onnx.save(h.make_model(graph), src)
    original = src.read_bytes()
    cho.derive_lm_b4(src, dst)
    assert src.read_bytes() == original
    result = onnx.load(dst).graph
    assert onnx.numpy_helper.to_array(result.initializer[0]).tolist() == [4, 2]
    for value in (result.input[0], result.output[0]):
        assert value.type.tensor_type.shape.dim[0].dim_value == 4
    with pytest.raises(ValueError, match="batch 1"):
        cho.derive_lm_b4(dst, src)


@pytest.mark.parametrize(("arch", "soc_model"), [("v79", "69"), ("v85", "113")])
def test_full_npu_b4_shared_groups(tmp_path, monkeypatch, arch, soc_model):
    from types import SimpleNamespace

    out = tmp_path / "graphs"
    jobs = cho.plan_full_npu_b4(tmp_path, out)
    assert [len(j.outputs) for j in jobs] == [3, 3, 3, 2, 2]
    expected = []
    pf16_meta = {cho.layout.PF16_RESIDUAL_LAYOUT_KEY: cho.layout.PF16_RESIDUAL_LAYOUT_VALUE}
    for job in jobs:
        for src in job.inputs:
            if src.name.endswith(".pf16.onnx"):
                src.write_bytes(_make_minimal_onnx(pf16_meta))
            else:
                src.touch()
        for ctx in job.outputs:
            expected.append((job, ctx))

    class Options(dict):
        add_session_config_entry = dict.__setitem__

        def add_provider_for_devices(self, devices, opts):
            assert opts["enable_htp_weight_sharing"] == "1"
            assert opts["soc_model"] == soc_model
            assert ("htp_arch" in opts) == (arch != "v85" and expected[0][0].is_lm)

    monkeypatch.setattr(cho, "check_export_receipt", lambda *_: {"test": True})

    def session(path, sess_options):
        job, ctx = expected.pop(0)
        assert Path(path).is_file() and Path(path).stem == ctx.name.removesuffix(".ctx.onnx")
        assert sess_options["ep.context_file_path"] == str(ctx)
        assert sess_options["session.disable_cpu_ep_fallback"] == "1"
        assert sess_options["ep.context_embed_mode"] == "0"
        assert sess_options["ep.share_ep_contexts"] == "1"
        assert sess_options.get("ep.stop_share_ep_contexts") == ("1" if ctx == job.outputs[-1] else None)
        shared = f"{job.subgraph}.ctx_qnn.bin"
        (out / shared).write_bytes(b"shared")
        batch = 4 if ctx == job.outputs[-1] else 1
        ctx.write_bytes(
            _make_lm_epctx_onnx(shared, 512, ep_sdk_version="v2.53.0.260801", batch=batch)
            if job.is_lm else _make_epctx_onnx(0, shared, ep_sdk_version="v2.53.0.260801")
        )

    ort = SimpleNamespace(
        __version__="test", SessionOptions=Options, InferenceSession=session,
        register_execution_provider_library=lambda *_: None,
        get_ep_devices=lambda: [SimpleNamespace(ep_name="QNNExecutionProvider")],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnxruntime_qnn", SimpleNamespace(__file__=__file__))
    stamped: list[tuple[str, str, str]] = []

    def fake_stamp(path: Path, k: str, v: str) -> None:
        p = Path(path)
        p.write_bytes(p.read_bytes() + _pb_metadata({k: v}))
        stamped.append((p.name, k, v))

    monkeypatch.setattr(cho, "stamp_onnx_metadata", fake_stamp)
    monkeypatch.setattr(cho, "_detect_qnn_versions", lambda: ("2.9.0", "2.53.0"))
    monkeypatch.setattr(cho, "derive_lm_b4", lambda src, dst: dst.touch())
    monkeypatch.setattr(cho, "cap_ir_version", lambda *_: False)
    assert cho.main(["--arch", arch, "--full-npu-b4", "--in-dir", str(tmp_path),
                     "--out-dir", str(out), "--model-fp", "a" * 32]) == 0
    assert not expected
    assert stamped == [
        (f"{sg}.pf16.ctx.onnx", cho.layout.PF16_RESIDUAL_LAYOUT_KEY, cho.layout.PF16_RESIDUAL_LAYOUT_VALUE)
        for sg in cho.DEFAULT_LM_SHARDS
    ]
    assert len(json.loads((out / "htp_manifest.json").read_text())["artifacts"]) == 18
    bundle = json.loads((out / "accel_bundle_manifest.json").read_text())
    names = list(cho.DEFAULT_LM_SHARDS + cho.DEFAULT_STANDALONE_GRAPHS)
    names += [name.removesuffix(".b1") + ".b4" for name in names]
    migration = cho.plan_migration_jobs(out, cho.HEXAGON_TARGETS[arch], names)
    assert bundle == cho.build_accel_bundle_manifest(out, cho.HEXAGON_TARGETS[arch], migration, "a" * 32)


def test_compiler_reexports_shared_registry():
    import qnn_targets

    assert cho.HEXAGON_TARGETS is qnn_targets.HEXAGON_TARGETS
    assert cho.HexagonTarget is qnn_targets.HexagonTarget
    assert cho._load_hexagon_targets_from_registry() == cho.HEXAGON_TARGETS


def test_validate_pf16_inputs_requires_4d_metadata(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    target = cho.HEXAGON_TARGETS["v79"]
    pf16_meta = {cho.layout.PF16_RESIDUAL_LAYOUT_KEY: cho.layout.PF16_RESIDUAL_LAYOUT_VALUE}

    (in_dir / "voxcpm2.base_lm.p0.onnx").write_bytes(b"decode")
    (in_dir / "voxcpm2.base_lm.p0.pf16.onnx").write_bytes(_make_minimal_onnx())
    (in_dir / "voxcpm2.res_lm.onnx").write_bytes(b"decode-only")
    (in_dir / "voxcpm2.locdit.b1.onnx").write_bytes(b"acoustic")

    # Decode-only LM and acoustic jobs do not touch PF16 metadata.
    non_pf16 = cho.plan_compile_jobs(in_dir, out_dir, target, ["voxcpm2.res_lm", "voxcpm2.locdit.b1"])
    cho.validate_pf16_inputs(non_pf16)

    # Both weight-shared and standalone `.pf16` LM jobs reject missing or non-4d metadata.
    for subgraphs in (["voxcpm2.base_lm.p0"], ["voxcpm2.base_lm.p0.pf16"]):
        jobs = cho.plan_compile_jobs(in_dir, out_dir, target, subgraphs)
        with pytest.raises(ValueError, match="4D residual layout metadata"):
            cho.validate_pf16_inputs(jobs)

    (in_dir / "voxcpm2.base_lm.p0.pf16.onnx").write_bytes(
        _make_minimal_onnx({cho.layout.PF16_RESIDUAL_LAYOUT_KEY: "2d"})
    )
    with pytest.raises(ValueError, match="4D residual layout metadata"):
        cho.validate_pf16_inputs(cho.plan_compile_jobs(in_dir, out_dir, target, ["voxcpm2.base_lm.p0"]))

    (in_dir / "voxcpm2.base_lm.p0.pf16.onnx").write_bytes(_make_minimal_onnx(pf16_meta))
    for subgraphs in (["voxcpm2.base_lm.p0"], ["voxcpm2.base_lm.p0.pf16"]):
        cho.validate_pf16_inputs(cho.plan_compile_jobs(in_dir, out_dir, target, subgraphs))


def test_bundle_manifest_253_pf16_requires_4d_metadata_while_legacy_248_allowed(tmp_path: Path) -> None:
    target = cho.HEXAGON_TARGETS["v79"]
    fp = "0123456789abcdef0123456789abcdef"
    pf16_meta = {cho.layout.PF16_RESIDUAL_LAYOUT_KEY: cho.layout.PF16_RESIDUAL_LAYOUT_VALUE}

    # 1. QNN 2.53.x `.pf16.ctx.onnx` WITHOUT 4D metadata MUST be rejected (shared & standalone).
    d253 = tmp_path / "b253"
    d253.mkdir()
    (d253 / "voxcpm2.base_lm.p0.ctx_qnn.bin").write_bytes(b"BIN")
    (d253 / "voxcpm2.base_lm.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 512, ep_sdk_version="v2.53.0.260801")
    )
    (d253 / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 512, ep_sdk_version="v2.53.0.260801")
    )
    for subgraphs in (["voxcpm2.base_lm.p0"], ["voxcpm2.base_lm.p0.pf16"]):
        jobs = cho.plan_migration_jobs(d253, target, subgraphs)
        with pytest.raises(ValueError, match="4D residual layout metadata"):
            cho.build_accel_bundle_manifest(d253, target, jobs, fp)

    # 2. QNN 2.53.x `.pf16.ctx.onnx` WITH 4D metadata MUST pass.
    (d253 / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx(
            "voxcpm2.base_lm.p0.ctx_qnn.bin", 512, ep_sdk_version="v2.53.0.260801", metadata=pf16_meta
        )
    )
    bundle_253 = cho.build_accel_bundle_manifest(
        d253, target, cho.plan_migration_jobs(d253, target, ["voxcpm2.base_lm.p0"]), fp
    )
    assert bundle_253["runtime_compat"]["qnn_sdk_version"] == "2.53.0"

    # 3. Legacy QNN 2.48.40 `.pf16.ctx.onnx` without metadata remains accepted.
    d248 = tmp_path / "b248"
    d248.mkdir()
    (d248 / "voxcpm2.base_lm.p0.ctx_qnn.bin").write_bytes(b"BIN")
    (d248 / "voxcpm2.base_lm.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 512, ep_sdk_version="v2.48.40.260702151143")
    )
    (d248 / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("voxcpm2.base_lm.p0.ctx_qnn.bin", 512, ep_sdk_version="v2.48.40.260702151143")
    )
    bundle_248 = cho.build_accel_bundle_manifest(
        d248, target, cho.plan_migration_jobs(d248, target, ["voxcpm2.base_lm.p0"]), fp
    )
    assert bundle_248["runtime_compat"]["qnn_sdk_version"] == "2.48.40"


def test_stamp_onnx_metadata_round_trips(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    ctx_path = tmp_path / "voxcpm2.base_lm.p0.pf16.ctx.onnx"
    ep = h.make_node(
        "EPContext",
        [],
        [],
        embed_mode=1,
        ep_cache_context=b"embedded",
        ep_sdk_version=b"v2.53.0.260801",
    )
    model = h.make_model(h.make_graph([ep], "ctx", [], []), ir_version=10)
    onnx.save(model, str(ctx_path))
    assert cho.read_onnx_metadata_props(ctx_path) == {}
    assert cho.inspect_onnx_ctx_file(ctx_path).residual_layout is None

    k, v = cho.layout.PF16_RESIDUAL_LAYOUT_KEY, cho.layout.PF16_RESIDUAL_LAYOUT_VALUE
    cho.stamp_onnx_metadata(ctx_path, k, "2d")
    assert cho.read_onnx_metadata_props(ctx_path) == {k: "2d"}
    cho.stamp_onnx_metadata(ctx_path, k, v)
    cho.stamp_onnx_metadata(ctx_path, k, v)  # idempotent
    assert cho.read_onnx_metadata_props(ctx_path) == {k: v}
    meta = cho.inspect_onnx_ctx_file(ctx_path)
    assert meta.residual_layout == v
    assert meta.ep_sdk_versions == ("2.53.0",)


def test_non_voxcpm_model_subgraphs_weight_sharing_and_kv_manifest(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    fp = "0123456789abcdef0123456789abcdef"
    pf16_meta = {cho.layout.PF16_RESIDUAL_LAYOUT_KEY: cho.layout.PF16_RESIDUAL_LAYOUT_VALUE}

    (in_dir / "ming.lm.p0.onnx").write_bytes(b"lm-decode")
    (in_dir / "ming.lm.p0.pf16.onnx").write_bytes(_make_minimal_onnx())
    (in_dir / "ming.dit.onnx").write_bytes(b"dit")

    jobs = cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v79"], ["ming.lm.p0", "ming.dit"])
    assert [(j.subgraph, j.kind, j.is_lm) for j in jobs] == [
        ("ming.lm.p0", "lm_weight_shared", True),
        ("ming.dit", "standalone", False),
    ]
    assert [p.name for p in jobs[0].outputs] == ["ming.lm.p0.ctx.onnx", "ming.lm.p0.pf16.ctx.onnx"]

    # Non-VoxCPM LM subgraphs (both paired and standalone `.pf16`) are rejected on v69.
    for sg in ("ming.lm.p0", "ming.lm.p0.pf16"):
        with pytest.raises(ValueError, match="requires native W4A16"):
            cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v69"], [sg])
    # Stateless DiT graph stays accepted on v69.
    dit_v69 = cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v69"], ["ming.dit"])
    assert [(j.subgraph, j.kind, j.is_lm) for j in dit_v69] == [("ming.dit", "standalone", False)]

    # 4D residual layout metadata is enforced on generic `.pf16.onnx` inputs.
    with pytest.raises(ValueError, match="4D residual layout metadata"):
        cho.validate_pf16_inputs(jobs)
    (in_dir / "ming.lm.p0.pf16.onnx").write_bytes(_make_minimal_onnx(pf16_meta))
    cho.validate_pf16_inputs(jobs)

    # Migration + manifest accept arbitrary positive static [1, kv_heads, max_seq, head_dim].
    (out_dir / "ming.lm.p0.ctx_qnn.bin").write_bytes(b"MING_BIN")
    (out_dir / "ming.lm.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx(
            "ming.lm.p0.ctx_qnn.bin", 1024, ep_sdk_version="v2.53.0.260801", kv_heads=8, head_dim=64
        )
    )
    (out_dir / "ming.lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx(
            "ming.lm.p0.ctx_qnn.bin", 1024, ep_sdk_version="v2.53.0.260801", kv_heads=8, head_dim=64
        )
    )
    (out_dir / "ming.dit.ctx.onnx").write_bytes(
        _make_epctx_onnx(1, "embedded", ep_sdk_version="v2.53.0.260801")
    )

    with pytest.raises(ValueError, match="requires native W4A16"):
        cho.plan_migration_jobs(out_dir, cho.HEXAGON_TARGETS["v69"], ["ming.lm.p0"])

    mig_jobs = cho.plan_migration_jobs(out_dir, cho.HEXAGON_TARGETS["v79"], ["ming.lm.p0", "ming.dit"])
    assert [(j.subgraph, j.kind, j.is_lm) for j in mig_jobs] == [
        ("ming.lm.p0", "lm_weight_shared", True),
        ("ming.dit", "standalone", False),
    ]
    # QNN 2.53 `.pf16.ctx.onnx` without 4D metadata must fail.
    with pytest.raises(ValueError, match="4D residual layout metadata"):
        cho.build_accel_bundle_manifest(out_dir, cho.HEXAGON_TARGETS["v79"], mig_jobs, fp)

    (out_dir / "ming.lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx(
            "ming.lm.p0.ctx_qnn.bin",
            1024,
            ep_sdk_version="v2.53.0.260801",
            kv_heads=8,
            head_dim=64,
            metadata=pf16_meta,
        )
    )
    bundle = cho.build_accel_bundle_manifest(out_dir, cho.HEXAGON_TARGETS["v79"], mig_jobs, fp)
    assert bundle["compile_options"]["lm_max_seq"] == 1024
    assert bundle["runtime_compat"]["qnn_sdk_version"] == "2.53.0"

    # Zero or negative kv_heads / head_dim must fail closed.
    for bad_kv, bad_hd in ((0, 64), (-2, 64), (8, 0), (8, -64)):
        (out_dir / "ming.lm.p0.ctx.onnx").write_bytes(
            _make_lm_epctx_onnx(
                "ming.lm.p0.ctx_qnn.bin",
                1024,
                ep_sdk_version="v2.53.0.260801",
                kv_heads=bad_kv,
                head_dim=bad_hd,
            )
        )
        with pytest.raises(ValueError, match="missing a valid static FLOAT k_in_0"):
            cho.build_accel_bundle_manifest(out_dir, cho.HEXAGON_TARGETS["v79"], mig_jobs, fp)

    # Restore valid primary and verify equal max_seq with differing kv_heads or head_dim fails.
    (out_dir / "ming.lm.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx(
            "ming.lm.p0.ctx_qnn.bin", 1024, ep_sdk_version="v2.53.0.260801", kv_heads=8, head_dim=64
        )
    )
    for bad_kv, bad_hd in ((4, 64), (8, 128)):
        (out_dir / "ming.lm.p0.pf16.ctx.onnx").write_bytes(
            _make_lm_epctx_onnx(
                "ming.lm.p0.ctx_qnn.bin",
                1024,
                ep_sdk_version="v2.53.0.260801",
                kv_heads=bad_kv,
                head_dim=bad_hd,
                metadata=pf16_meta,
            )
        )
        with pytest.raises(ValueError, match="siblings disagree on LM static KV shape"):
            cho.build_accel_bundle_manifest(out_dir, cho.HEXAGON_TARGETS["v79"], mig_jobs, fp)

    # Overlapping output ownership in either order must be rejected in compile & migration plans.
    for pair in (["ming.lm.p0", "ming.lm.p0.pf16"], ["ming.lm.p0.pf16", "ming.lm.p0"]):
        with pytest.raises(ValueError, match="Overlapping job output"):
            cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v79"], pair)
        with pytest.raises(ValueError, match="Overlapping job output"):
            cho.plan_migration_jobs(out_dir, cho.HEXAGON_TARGETS["v79"], pair)

    # Standalone generic KV graph (not named `.pf16` and no sibling) must still be rejected on v69.
    (out_dir / "ming.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("embedded", 1024, ep_sdk_version="v2.53.0.260801", embed_mode=1, kv_heads=8, head_dim=64)
    )
    v69_jobs = cho.plan_migration_jobs(out_dir, cho.HEXAGON_TARGETS["v69"], ["ming.p0"])
    with pytest.raises(ValueError, match="requires native W4A16"):
        cho.build_accel_bundle_manifest(out_dir, cho.HEXAGON_TARGETS["v69"], v69_jobs, fp)

    # Generic standalone graph with malformed k_in_0 (zero heads, dynamic max_seq, non-FLOAT, wrong batch)
    # MUST fail closed on both v79 and v69 instead of being silently treated as stateless.
    for bad_bytes in (
        _make_lm_epctx_onnx("embedded", 1024, ep_sdk_version="v2.53.0.260801", embed_mode=1, kv_heads=0, head_dim=64),
        _make_lm_epctx_onnx("embedded", 1024, ep_sdk_version="v2.53.0.260801", embed_mode=1, dim_param=b"max_seq", kv_heads=8, head_dim=64),
        _make_lm_epctx_onnx("embedded", 1024, ep_sdk_version="v2.53.0.260801", embed_mode=1, elem_type=10, kv_heads=8, head_dim=64),
        _make_lm_epctx_onnx("embedded", 1024, ep_sdk_version="v2.53.0.260801", embed_mode=1, batch=4, kv_heads=8, head_dim=64),
    ):
        (out_dir / "ming.p0.ctx.onnx").write_bytes(bad_bytes)
        v79_single = cho.plan_migration_jobs(out_dir, cho.HEXAGON_TARGETS["v79"], ["ming.p0"])
        with pytest.raises(ValueError, match="missing a valid static FLOAT k_in_0"):
            cho.build_accel_bundle_manifest(out_dir, cho.HEXAGON_TARGETS["v79"], v79_single, fp)
        v69_single = cho.plan_migration_jobs(out_dir, cho.HEXAGON_TARGETS["v69"], ["ming.p0"])
        with pytest.raises(ValueError, match="requires native W4A16"):
            cho.build_accel_bundle_manifest(out_dir, cho.HEXAGON_TARGETS["v69"], v69_single, fp)

    # Cross-job B1/PF16/B4 logical sibling KV geometry check (B4 as separate migration job).
    b4_dir = tmp_path / "b1_pf16_b4"
    b4_dir.mkdir()
    (b4_dir / "ming.lm.p0.ctx_qnn.bin").write_bytes(b"SHARED")
    (b4_dir / "ming.lm.p0.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("ming.lm.p0.ctx_qnn.bin", 1024, ep_sdk_version="v2.53.0.260801", batch=1, kv_heads=8, head_dim=64)
    )
    (b4_dir / "ming.lm.p0.pf16.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx(
            "ming.lm.p0.ctx_qnn.bin", 1024, ep_sdk_version="v2.53.0.260801", batch=1, kv_heads=8, head_dim=64, metadata=pf16_meta
        )
    )
    (b4_dir / "ming.lm.p0.b4.ctx.onnx").write_bytes(
        _make_lm_epctx_onnx("ming.lm.p0.ctx_qnn.bin", 1024, ep_sdk_version="v2.53.0.260801", batch=4, kv_heads=8, head_dim=64)
    )
    b1_b4_jobs = cho.plan_migration_jobs(b4_dir, cho.HEXAGON_TARGETS["v79"], ["ming.lm.p0", "ming.lm.p0.b4"])
    ok_bundle = cho.build_accel_bundle_manifest(b4_dir, cho.HEXAGON_TARGETS["v79"], b1_b4_jobs, fp)
    assert ok_bundle["compile_options"]["lm_max_seq"] == 1024

    for bad_kv, bad_hd in ((4, 64), (8, 128)):
        (b4_dir / "ming.lm.p0.b4.ctx.onnx").write_bytes(
            _make_lm_epctx_onnx(
                "ming.lm.p0.ctx_qnn.bin", 1024, ep_sdk_version="v2.53.0.260801", batch=4, kv_heads=bad_kv, head_dim=bad_hd
            )
        )
        with pytest.raises(ValueError, match="Logical subgraph 'ming.lm.p0' siblings disagree"):
            cho.build_accel_bundle_manifest(b4_dir, cho.HEXAGON_TARGETS["v79"], b1_b4_jobs, fp)


def test_protobuf_malformed_varint_and_k_in_0_shape_guards(tmp_path: Path) -> None:
    # 1. Overflowing 10th-byte varint (bit 1 set on shift=63 -> exceeds uint64).
    bad_varint = bytes([0x80] * 9 + [0x02])
    with pytest.raises(ValueError, match="overflowing protobuf varint"):
        cho._pb_read_varint(memoryview(bad_varint), 0, len(bad_varint))
    cont_varint = bytes([0x80] * 9 + [0x80])
    with pytest.raises(ValueError, match="overflowing protobuf varint"):
        cho._pb_read_varint(memoryview(cont_varint), 0, len(cont_varint))

    # 2. Repeated TensorShapeProto submessages forming 5D shape MUST NOT be treated as 4D.
    shape_part1 = _pb_bytes(1, _pb_int(1, 1)) + _pb_bytes(1, _pb_int(1, 8))
    shape_part2 = (
        _pb_bytes(1, _pb_int(1, 1024))
        + _pb_bytes(1, _pb_int(1, 64))
        + _pb_bytes(1, _pb_int(1, 2))
    )
    tt_5d = _pb_int(1, 1) + _pb_bytes(2, shape_part1) + _pb_bytes(2, shape_part2)
    vi_5d = _pb_bytes(1, b"k_in_0") + _pb_bytes(2, _pb_bytes(1, tt_5d))
    assert cho._pb_scan_value_info_for_k_in_0(memoryview(vi_5d), 0, len(vi_5d), 1) == (True, None)

    # 3. Duplicate dim_value inside one Dimension MUST fail closed.
    dup_dim = _pb_int(1, 8) + _pb_int(1, 16)
    dims_dup = (
        _pb_bytes(1, _pb_int(1, 1))
        + _pb_bytes(1, dup_dim)
        + _pb_bytes(1, _pb_int(1, 1024))
        + _pb_bytes(1, _pb_int(1, 64))
    )
    tt_dup = _pb_int(1, 1) + _pb_bytes(2, dims_dup)
    vi_dup = _pb_bytes(1, b"k_in_0") + _pb_bytes(2, _pb_bytes(1, tt_dup))
    assert cho._pb_scan_value_info_for_k_in_0(memoryview(vi_dup), 0, len(vi_dup), 1) == (True, None)

    # 4. Repeated ValueInfoProto.type: 1+4 dims -> rejected as 5D; 2+2 dims -> valid 4D (and rejected on v69).
    s_1 = _pb_bytes(1, _pb_int(1, 1))
    s_4 = (
        _pb_bytes(1, _pb_int(1, 8))
        + _pb_bytes(1, _pb_int(1, 1024))
        + _pb_bytes(1, _pb_int(1, 64))
        + _pb_bytes(1, _pb_int(1, 2))
    )
    vi_type_5d = (
        _pb_bytes(1, b"k_in_0")
        + _pb_bytes(2, _pb_bytes(1, _pb_int(1, 1) + _pb_bytes(2, s_1)))
        + _pb_bytes(2, _pb_bytes(1, _pb_bytes(2, s_4)))
    )
    assert cho._pb_scan_value_info_for_k_in_0(memoryview(vi_type_5d), 0, len(vi_type_5d), 1) == (True, None)

    s_2a = _pb_bytes(1, _pb_int(1, 1)) + _pb_bytes(1, _pb_int(1, 8))
    s_2b = _pb_bytes(1, _pb_int(1, 1024)) + _pb_bytes(1, _pb_int(1, 64))
    vi_type_4d = (
        _pb_bytes(1, b"k_in_0")
        + _pb_bytes(2, _pb_bytes(1, _pb_int(1, 1) + _pb_bytes(2, s_2a)))
        + _pb_bytes(2, _pb_bytes(1, _pb_bytes(2, s_2b)))
    )
    assert cho._pb_scan_value_info_for_k_in_0(memoryview(vi_type_4d), 0, len(vi_type_4d), 1) == (
        True,
        (8, 1024, 64),
    )

    # Repeated `type` 2+2 in a real `.ctx.onnx` MUST be recognized as KV-stateful and rejected on v69.
    ep_node = (
        _pb_bytes(4, b"EPContext")
        + _pb_bytes(5, _pb_bytes(1, b"embed_mode") + _pb_int(3, 1))
        + _pb_bytes(5, _pb_bytes(1, b"ep_cache_context") + _pb_bytes(4, b"embedded"))
        + _pb_bytes(5, _pb_bytes(1, b"ep_sdk_version") + _pb_bytes(4, b"v2.53.0.260801"))
    )
    ctx_type_4d = tmp_path / "split_type.ctx.onnx"
    ctx_type_4d.write_bytes(_pb_int(1, 10) + _pb_bytes(7, _pb_bytes(1, ep_node) + _pb_bytes(11, vi_type_4d)))
    v69_split = cho.plan_migration_jobs(tmp_path, cho.HEXAGON_TARGETS["v69"], ["split_type"])
    with pytest.raises(ValueError, match="requires native W4A16"):
        cho.build_accel_bundle_manifest(tmp_path, cho.HEXAGON_TARGETS["v69"], v69_split, "a" * 32)

    # 5. Repeated TypeProto.tensor_type (1+4 -> rejected as 5D) & conflicting elem_type.
    vi_tt_5d = _pb_bytes(1, b"k_in_0") + _pb_bytes(
        2,
        _pb_bytes(1, _pb_int(1, 1) + _pb_bytes(2, s_1))
        + _pb_bytes(1, _pb_bytes(2, s_4)),
    )
    assert cho._pb_scan_value_info_for_k_in_0(memoryview(vi_tt_5d), 0, len(vi_tt_5d), 1) == (True, None)

    vi_elem_conflict = (
        _pb_bytes(1, b"k_in_0")
        + _pb_bytes(2, _pb_bytes(1, _pb_int(1, 10) + _pb_bytes(2, s_2a)))
        + _pb_bytes(2, _pb_bytes(1, _pb_int(1, 1) + _pb_bytes(2, s_2b)))
    )
    assert cho._pb_scan_value_info_for_k_in_0(memoryview(vi_elem_conflict), 0, len(vi_elem_conflict), 1) == (
        True,
        None,
    )

    # 6. Duplicate `k_in_0` ValueInfoProto in graph.input MUST fail closed (has_k_in_0=True, lm_kv_shape=None).
    ctx_dup_k = tmp_path / "dup_k.ctx.onnx"
    ctx_dup_k.write_bytes(
        _pb_int(1, 10) + _pb_bytes(7, _pb_bytes(1, ep_node) + _pb_bytes(11, vi_type_4d) + _pb_bytes(11, vi_type_4d))
    )
    dup_meta = cho.inspect_onnx_ctx_file(ctx_dup_k)
    assert dup_meta.has_k_in_0 is True and dup_meta.lm_kv_shape is None
