"""ADR-038 v2 Slices 3A/3B/3C tests for training/combine_runs.py.

Uses tiny synthetic `MovementEncoder` checkpoints in `tmp_path` plus the real
`fixtures/reps_golden.json` dot table (bridged via Rust `bridge.build_window`
through `load_samples_with_summary`). Fast CPU tests: 1 train / 1 val / 1 test
person, 4 windows per split, tiny hidden/embed dims, 1 distill epoch.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import bridge  # noqa: E402
import combine_runs as cr  # noqa: E402
from models import MovementEncoder  # noqa: E402

PEOPLE = (("v_train", "p_train", "train"), ("v_val", "p_val", "val"), ("v_test", "p_test", "test"))


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #


def _make_index(tmp_path: Path) -> Path:
    fx = json.loads((REPO_ROOT / "fixtures" / "reps_golden.json").read_text(encoding="utf-8"))
    dot_path = tmp_path / "dots.json"
    dot_path.write_text(json.dumps(fx["table"]), encoding="utf-8")
    videos, labels = [], []
    for vid, pid, split in PEOPLE:
        videos.append(
            {
                "video_id": vid,
                "person_id": pid,
                "exercise_id": "squat",
                "split": split,
                "dot_table_path": str(dot_path),
                "is_reference": split == "train",
            }
        )
        labels.append(
            {
                "label_id": f"l_{vid}",
                "video_id": vid,
                "exercise_id": "squat",
                "start_ms": 1500,
                "end_ms": 5500,
                "quality": "good",
                "status": "accepted",
                "source": "human",
                "fault_verdicts": [],
                "fault_joints": [],
                "tags": ["alpha"],
            }
        )
    index_path = tmp_path / "project_index.json"
    index_path.write_text(
        json.dumps({"videos": videos, "labels": labels, "settings": {}}), encoding="utf-8"
    )
    return index_path


def _make_parent(
    tmp_path: Path,
    name: str,
    seed_value: int,
    *,
    hidden_dim: int = 16,
    embed_dim: int = 8,
    fit_people: tuple[str, ...] = ("p_train",),
    selected_model: str = "baseline_2_supervised_tcn",
    parent_run_ids: list[str] | None = None,
) -> Path:
    torch.manual_seed(seed_value)
    model = MovementEncoder(num_joints=17, hidden_dim=hidden_dim, embed_dim=embed_dim)
    run_dir = tmp_path / name
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    torch.save(model.state_dict(), artifacts / "best_encoder.pt")
    report: dict[str, Any] = {
        "bridge_version": bridge.bridge_version(),
        "selected_model": selected_model,
        "split_summary": {"unique_people": 3},
        "label_summary": {"used_for_training": 3},
        "selection": {"selected_on": "val", "fit_person_ids": list(fit_people)},
    }
    if parent_run_ids is not None:
        report["parent_run_ids"] = parent_run_ids
    (artifacts / "benchmark_report.json").write_text(json.dumps(report), encoding="utf-8")
    return run_dir


def _make_pose_stub(path: Path) -> Path:
    pose_input = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    pose_output = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3, 64, 64])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["features"])],
        "tiny_pose_stub",
        [pose_input],
        [pose_output],
    )
    pose_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    pose_model.ir_version = 8
    onnx.checker.check_model(pose_model)
    onnx.save(pose_model, str(path))
    return path


def _combine_args(
    strategy: str,
    parents: list[Path],
    index_path: Path,
    out_dir: Path,
    extra: list[str] | None = None,
) -> list[str]:
    args = [
        "--strategy",
        strategy,
        "--index-path",
        str(index_path),
        "--out-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--seed",
        "7",
    ]
    for parent in parents:
        args += ["--parent-run-dir", str(parent)]
    args += list(extra or [])
    return args


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TRAINING_DIR / "combine_runs.py"), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def _stderr_json(proc: subprocess.CompletedProcess[str], reason_code: str) -> dict[str, Any]:
    for line in proc.stderr.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("reason_code") == reason_code:
                return obj
    raise AssertionError(f"No stderr JSON with reason_code={reason_code!r}:\n{proc.stderr}")


def _assert_rust_compatible_report(report: dict[str, Any], n_parents: int) -> None:
    # Mirrors `parse_benchmark_summary` requirements in motions-workbench routes.rs.
    assert report["bridge_version"] == bridge.bridge_version()
    assert isinstance(report["split_summary"], dict)
    assert isinstance(report["split_summary"]["unique_people"], int)
    assert isinstance(report["label_summary"]["used_for_training"], int)
    selected = report["selected_model"]
    row = next(
        (
            r
            for r in report["results"]
            if r.get("model") == selected and float(r.get("label_budget", 0)) == 1.0
        ),
        None,
    )
    assert row is not None, f"no budget-1.0 row for selected model {selected!r}"
    for key in ("phase_accuracy", "rep_count_mae", "quality_f1", "fault_f1", "val_combined_score"):
        assert isinstance(row[key], float), key
    assert "per_exercise" in row and "per_tag" in row
    assert report["selection"]["selected_on"] == "val"
    assert len(report["parent_comparisons"]) == n_parents
    for comp in report["parent_comparisons"]:
        assert set(comp["val"]) >= {"phase_accuracy", "quality_f1", "fault_f1", "combined_score"}
        assert set(comp["test"]) >= {"phase_accuracy", "quality_f1", "fault_f1", "combined_score"}


# --------------------------------------------------------------------------- #
# Unit-level checks
# --------------------------------------------------------------------------- #


def test_infer_encoder_dims_from_tiny_state_dict() -> None:
    model = MovementEncoder(num_joints=17, hidden_dim=16, embed_dim=8)
    assert cr.infer_encoder_dims(model.state_dict()) == {
        "num_joints": 17,
        "hidden_dim": 16,
        "embed_dim": 8,
        "num_phases": 4,
        "num_faults": 12,
    }


def test_ensemble_weight_candidates_are_simplex_and_include_uniform() -> None:
    cands = cr._ensemble_weight_candidates(2, seed=7)
    assert [0.5, 0.5] in cands
    for cand in cands:
        assert abs(sum(cand) - 1.0) < 1e-9
        assert all(w >= 0 for w in cand)


def test_distill_loss_masks_faults_when_mask_zero() -> None:
    torch.manual_seed(0)
    batch = {
        "phase": torch.tensor([0, 1]),
        "quality": torch.tensor([1.0, 0.0]),
        "fault": torch.tensor([[0.0] * 12, [1.0] * 12]),
        "fault_mask": torch.zeros(2, 12),
        "teacher_embedding": torch.randn(2, 8),
        "teacher_phase_logits": torch.randn(2, 4),
        "teacher_quality_logit": torch.randn(2, 1),
        "teacher_fault_logits": torch.randn(2, 12),
    }
    base = (
        torch.randn(2, 8),
        torch.randn(2, 4),
        torch.randn(2, 1),
        torch.full((2, 12), -5.0),
    )
    varied = (base[0], base[1], base[2], torch.full((2, 12), 5.0))
    loss_a = cr.compute_distill_loss(base, batch, alpha=0.5, temperature=2.0)  # type: ignore[arg-type]
    loss_b = cr.compute_distill_loss(varied, batch, alpha=0.5, temperature=2.0)  # type: ignore[arg-type]
    # Fault logits cannot influence the loss at all when every mask entry is 0.
    assert float(loss_a) == pytest.approx(float(loss_b), abs=1e-6)


# --------------------------------------------------------------------------- #
# 3A ensemble
# --------------------------------------------------------------------------- #


def test_ensemble_exports_self_contained_onnx_matching_torch(tmp_path: Path) -> None:
    index_path = _make_index(tmp_path)
    p1 = _make_parent(tmp_path, "run_a", 11)
    p2 = _make_parent(tmp_path, "run_b", 22)
    out_dir = tmp_path / "ensemble_out"
    bundle_dir = tmp_path / "bundle_out"
    pose_path = _make_pose_stub(tmp_path / "pose.onnx")

    report = cr.main(
        _combine_args(
            "ensemble",
            [p1, p2],
            index_path,
            out_dir,
            ["--bundle-dir", str(bundle_dir), "--pose-model", str(pose_path),
             "--line-id", "line-1", "--session-id", "sess-1"],
        )
    )

    assert report["selected_model"] == "ensemble_2p"
    assert report["strategy"] == "ensemble"
    assert report["line_id"] == "line-1" and report["session_id"] == "sess-1"
    assert report["inference_cost"]["model_count"] == 2
    assert report["inference_cost"]["total_model_bytes"] > 0
    assert report["inference_cost"]["relative_latency_factor"] == 2.0
    assert "val_avg_ms_per_window" in report["inference_cost"]
    _assert_rust_compatible_report(report, n_parents=2)
    assert (out_dir / "ensemble_state.pt").is_file()
    assert (out_dir / "parity_probe.json").is_file()
    probe = json.loads((out_dir / "parity_probe.json").read_text(encoding="utf-8"))
    assert probe["version"] == 1 and len(probe["cases"]) >= 1

    # Rebuild the PyTorch ensemble from ensemble_state.pt and compare to ONNX.
    state = torch.load(out_dir / "ensemble_state.pt", map_location="cpu", weights_only=False)
    parents = []
    for sd in state["parent_state_dicts"]:
        parent_model = MovementEncoder(num_joints=17, hidden_dim=16, embed_dim=8)
        parent_model.load_state_dict(sd)
        parent_model.eval()
        parents.append(parent_model)
    ensemble = cr.EnsembleMovementEncoder(parents, state["weights"]).eval()

    window = probe["cases"][0]["bridge_window"]
    feeds = {
        "coords": np.asarray([window["coords"]], dtype=np.float32),
        "visibility": np.asarray([window["visibility"]], dtype=np.float32),
        "torso_angle": np.asarray([window["torso_angle_rad"]], dtype=np.float32),
    }
    with torch.no_grad():
        torch_outs = ensemble(
            torch.tensor(feeds["coords"]),
            torch.tensor(feeds["visibility"]),
            torch.tensor(feeds["torso_angle"]),
        )

    # Self-contained: delete both parents, ONNX must still load and match.
    shutil.rmtree(p1)
    shutil.rmtree(p2)
    onnx_path = out_dir / "movement_encoder.onnx"
    assert onnx_path.is_file()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == cr.ONNX_OUTPUT_NAMES
    ort_outs = session.run(None, feeds)
    for torch_out, ort_out in zip(torch_outs, ort_outs):
        assert np.allclose(ort_out, torch_out.numpy(), atol=1e-4, rtol=1e-4), (
            float(np.abs(ort_out - torch_out.numpy()).max())
        )

    # Bundle export: manifest + pose copy + parity probe + provenance.
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["output_spec"]["phase_output"] == "phase_logits"
    assert manifest["output_spec"]["fault_output_name"] == "joint_fault_logits"
    assert manifest["strategy"] == "ensemble"
    assert set(manifest["parent_run_ids"]) == {"run_a", "run_b"}
    assert (bundle_dir / pose_path.name).is_file()
    assert (bundle_dir / "parity_probe.json").is_file()
    # External pose sources are mutable, so combine must copy rather than link them.
    assert not os.path.samefile(pose_path, bundle_dir / pose_path.name)


# --------------------------------------------------------------------------- #
# 3B distill
# --------------------------------------------------------------------------- #


def test_distill_teachers_see_train_only_and_student_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_path = _make_index(tmp_path)
    teacher = _make_parent(tmp_path, "teacher_run", 33)
    out_dir = tmp_path / "distill_out"

    captured: dict[str, Any] = {}
    original = cr.generate_teacher_targets

    def _spy(teachers: Any, samples: Any, device: Any = None, batch_size: int = 32) -> Any:
        captured["splits"] = sorted({str(s.get("split")) for s in samples})
        captured["people"] = sorted({str(s.get("person_id")) for s in samples})
        captured["n"] = len(samples)
        captured["calls"] = captured.get("calls", 0) + 1
        return original(teachers, samples, device=device, batch_size=batch_size)

    monkeypatch.setattr(cr, "generate_teacher_targets", _spy)

    report = cr.main(
        _combine_args(
            "distill",
            [teacher],
            index_path,
            out_dir,
            ["--config-json", json.dumps({"epochs": 1, "alpha": 0.5, "temperature": 2.0})],
        )
    )

    # Teacher targets strictly on train windows: never val, never test.
    assert captured["calls"] == 1
    assert captured["splits"] == ["train"]
    assert captured["people"] == ["p_train"]
    assert captured["n"] == 4  # one train label -> 4 phase windows

    assert report["selected_model"] == "distill_1t"
    assert report["selection"]["alpha"] == 0.5
    assert report["selection"]["temperature"] == 2.0
    assert report["inference_cost"]["model_count"] == 1
    _assert_rust_compatible_report(report, n_parents=1)

    student = MovementEncoder(num_joints=17, hidden_dim=16, embed_dim=8)
    student.load_state_dict(
        torch.load(out_dir / "best_encoder.pt", map_location="cpu", weights_only=True)
    )
    onnx_path = out_dir / "movement_encoder.onnx"
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == cr.ONNX_OUTPUT_NAMES
    assert [o.name for o in session.get_inputs()] == cr.ONNX_INPUT_NAMES


# --------------------------------------------------------------------------- #
# 3C weight_average
# --------------------------------------------------------------------------- #


def test_weight_average_soup_warns_without_shared_ancestor(tmp_path: Path) -> None:
    index_path = _make_index(tmp_path)
    p1 = _make_parent(tmp_path, "soup_a", 44, parent_run_ids=["origin_a"])
    p2 = _make_parent(tmp_path, "soup_b", 55, parent_run_ids=["origin_b"])
    out_dir = tmp_path / "soup_out"

    report = cr.main(_combine_args("weight_average", [p1, p2], index_path, out_dir))

    assert report["selected_model"] == "weight_avg_2p"
    assert report["experimental"] is True
    assert any("ancestor" in w for w in report["warnings"])
    weights = report["selection"]["weights"]
    assert abs(sum(weights) - 1.0) < 1e-9
    _assert_rust_compatible_report(report, n_parents=2)

    # Exact convex combination of parent state dicts on a sentinel tensor.
    sd1 = torch.load(p1 / "artifacts" / "best_encoder.pt", map_location="cpu", weights_only=True)
    sd2 = torch.load(p2 / "artifacts" / "best_encoder.pt", map_location="cpu", weights_only=True)
    soup_sd = torch.load(out_dir / "best_encoder.pt", map_location="cpu", weights_only=True)
    expected = weights[0] * sd1["phase_head.bias"] + weights[1] * sd2["phase_head.bias"]
    assert torch.allclose(soup_sd["phase_head.bias"], expected, atol=1e-6)

    session = ort.InferenceSession(
        str(out_dir / "movement_encoder.onnx"), providers=["CPUExecutionProvider"]
    )
    assert [o.name for o in session.get_outputs()] == cr.ONNX_OUTPUT_NAMES


@pytest.mark.parametrize("strategy", ["ensemble", "distill", "weight_average"])
def test_write_bundle_hardlinks_managed_pose_blob_for_all_strategies(
    tmp_path: Path, strategy: str
) -> None:
    from export_bundle import sha256_file

    out_dir = tmp_path / f"out_{strategy}"
    out_dir.mkdir()
    (out_dir / "movement_encoder.onnx").write_bytes(b"judging-model-bytes")
    (out_dir / "references.json").write_text(
        json.dumps({"embedding_dim": 64, "exercises": {}}), encoding="utf-8"
    )
    pose_bytes = b"managed-pose-bytes"
    sha = hashlib.sha256(pose_bytes).hexdigest()
    blob = tmp_path / "models" / "blobs" / f"{sha}.onnx"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(pose_bytes)
    bundle_dir = tmp_path / f"bundle_{strategy}"

    cr._write_bundle(
        bundle_dir=bundle_dir,
        out_dir=out_dir,
        pose_model=blob,
        profiles_dir=None,
        strategy=strategy,
        selected_model=f"{strategy}_model",
        parent_run_ids=["parent_a"],
        inference_cost={},
        experimental=strategy == "weight_average",
        embed_dim=8,
        num_joints=17,
        label_summary={},
    )

    pose_dst = bundle_dir / blob.name
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["strategy"] == strategy
    assert manifest["models"]["pose"]["path"] == blob.name
    assert manifest["models"]["pose"]["sha256"] == sha == sha256_file(pose_dst)
    try:
        assert os.path.samefile(blob, pose_dst)
    except OSError:
        pytest.skip("hard links are not supported on this filesystem")


def test_weight_average_rejects_mismatched_shapes(tmp_path: Path) -> None:
    index_path = _make_index(tmp_path)
    p1 = _make_parent(tmp_path, "ok_parent", 66, hidden_dim=16)
    p2 = _make_parent(tmp_path, "bad_parent", 77, hidden_dim=24)
    out_dir = tmp_path / "soup_bad_out"

    proc = _run_cli(_combine_args("weight_average", [p1, p2], index_path, out_dir))

    assert proc.returncode != 0
    payload = _stderr_json(proc, "incompatible_parent_models")
    assert "backbone" in payload["error"] or "tensor" in payload["error"]


# --------------------------------------------------------------------------- #
# Untouched-val lineage guard
# --------------------------------------------------------------------------- #


def test_val_person_in_parent_train_people_is_rejected(tmp_path: Path) -> None:
    index_path = _make_index(tmp_path)
    # Parent recorded p_val among its train people -> val is not untouched.
    p1 = _make_parent(tmp_path, "leaky_a", 88, fit_people=("p_train", "p_val"))
    p2 = _make_parent(tmp_path, "leaky_b", 99)
    out_dir = tmp_path / "leaky_out"

    proc = _run_cli(_combine_args("ensemble", [p1, p2], index_path, out_dir))

    assert proc.returncode != 0
    payload = _stderr_json(proc, "validation_required_for_lineage")
    assert "p_val" in payload["details"]["overlapping_person_ids"]


# --------------------------------------------------------------------------- #
# Cross-strategy benchmark contract
# --------------------------------------------------------------------------- #


def test_all_strategies_produce_rust_compatible_reports(tmp_path: Path) -> None:
    index_path = _make_index(tmp_path)
    p1 = _make_parent(tmp_path, "cross_a", 111)
    p2 = _make_parent(tmp_path, "cross_b", 222)

    ensemble_report = cr.main(
        _combine_args("ensemble", [p1, p2], index_path, tmp_path / "cross_ens")
    )
    distill_report = cr.main(
        _combine_args(
            "distill",
            [p1],
            index_path,
            tmp_path / "cross_distill",
            ["--config-json", json.dumps({"epochs": 1})],
        )
    )
    soup_report = cr.main(
        _combine_args("weight_average", [p1, p2], index_path, tmp_path / "cross_soup")
    )

    _assert_rust_compatible_report(ensemble_report, n_parents=2)
    _assert_rust_compatible_report(distill_report, n_parents=1)
    _assert_rust_compatible_report(soup_report, n_parents=2)
    assert ensemble_report["selected_model"] == "ensemble_2p"
    assert distill_report["selected_model"] == "distill_1t"
    assert soup_report["selected_model"] == "weight_avg_2p"
    for report in (ensemble_report, distill_report, soup_report):
        assert report["device"] == "cpu"
        models = [r["model"] for r in report["results"]]
        assert report["selected_model"] in models
        assert len(report["results"]) >= 2  # combined row + at least one parent row
