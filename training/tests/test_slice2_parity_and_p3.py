"""ADR-035 Slice 2 Wave 1 tests (training/ only):

- Protocol P2: `export_bundle.py` writes a valid `output_spec` plus a
  `parity_probe.json` whose expected values match the exported ONNX exactly.
- Protocol P3: selection helper picks `val`, then a person-disjoint
  `internal_train_holdout`, then `single_train_person_no_holdout` — and
  NEVER peeks at `test`.
- `--eval-only-bundle`: evaluates an exported bundle on `val`/`test`
  without retraining and rejects `--split train`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

from dataset import JOINT_FAULT_NAMES  # noqa: E402
from models import MovementEncoder  # noqa: E402
from train_and_eval import (  # noqa: E402
    build_parser,
    carve_person_holdout,
    decide_selected_on,
    determine_selection_split,
    run_eval_only_bundle,
    validate_eval_split,
)

EXPECTED_OUTPUT_SPEC = {
    "output_spec_version": 1,
    "phase_output": "phase_logits",
    "phase_labels": ["rest", "initiating", "peak", "returning"],
    "quality_output": "quality_logit",
    "embedding_output": "embedding",
    "fault_output_name": "joint_fault_logits",
    "fault_kind": "joints",
    # Canonical order from judging.rs / dataset.py (NOT alphabetical/knee-first).
    "fault_labels": JOINT_FAULT_NAMES,
}


def _setup_export_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    artifacts = tmp_path / "artifacts"
    bundle_dir = tmp_path / "bundle"
    artifacts.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    encoder = MovementEncoder()
    torch.save(encoder.state_dict(), artifacts / "best_encoder.pt")
    references = {
        "embedding_dim": 64,
        "exercises": {"squat": {"centroid": [0.0] * 64, "phase_centroids": {}}},
    }
    (artifacts / "references.json").write_text(json.dumps(references), encoding="utf-8")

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
    pose_path = tmp_path / "pose.onnx"
    onnx.save(pose_model, str(pose_path))
    return artifacts, bundle_dir, pose_path


def _run_export(bundle_dir: Path, artifacts: Path, pose_path: Path, extra: list[str]) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "export_bundle.py"),
            "--artifacts-dir", str(artifacts),
            "--bundle-dir", str(bundle_dir),
            "--pose-model", str(pose_path),
            "--pose-input-size", "1,3,64,64",
            *extra,
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"export failed: {proc.stderr}\n{proc.stdout}"
    return json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))


def _real_bridge_windows(n: int = 2) -> list[dict]:
    """Real serialized Rust BridgeWindows from the coco17 golden fixture."""
    fx = json.loads(
        (REPO_ROOT / "fixtures" / "bridge_02_lying_glute_bridge_coco17.json").read_text(
            encoding="utf-8"
        )
    )
    window = fx["expected"]
    assert window["skeleton_id"] == "coco17"
    assert len(window["coords"]) == 60 and len(window["coords"][0]) == 17
    second = json.loads(json.dumps(window))
    second["end_timestamp_ms"] = int(window["end_timestamp_ms"]) + 100
    return [window, second][:n]


def _run_onnx(bundle_dir: Path, window: dict) -> dict[str, list[float]]:
    sess = ort.InferenceSession(
        str(bundle_dir / "movement_encoder.onnx"), providers=["CPUExecutionProvider"]
    )
    feeds = {
        "coords": np.asarray([window["coords"]], dtype=np.float32),
        "visibility": np.asarray([window["visibility"]], dtype=np.float32),
        "torso_angle": np.asarray([window["torso_angle_rad"]], dtype=np.float32),
    }
    outs = sess.run(None, feeds)
    names = [o.name for o in sess.get_outputs()]
    return {
        name: np.asarray(tensor, dtype=np.float32).reshape(-1).tolist()
        for name, tensor in zip(names, outs)
    }


def test_export_writes_output_spec_provenance_and_matching_parity_probe(tmp_path: Path) -> None:
    artifacts, bundle_dir, pose_path = _setup_export_inputs(tmp_path)
    windows = _real_bridge_windows(2)
    parity_path = tmp_path / "my_parity_windows.json"
    parity_path.write_text(json.dumps(windows), encoding="utf-8")

    manifest = _run_export(
        bundle_dir, artifacts, pose_path,
        [
            "--training-method", "custom_method",
            "--method-sha256", "abc123sha",
            "--test-adaptive-reuse",
            "--parity-windows-path", str(parity_path),
        ],
    )

    assert manifest["output_spec"] == EXPECTED_OUTPUT_SPEC
    assert manifest["output_spec"]["fault_labels"] == JOINT_FAULT_NAMES
    assert manifest["training_method"] == "custom_method"
    assert manifest["method_sha256"] == "abc123sha"
    assert manifest["test_adaptive_reuse"] is True

    probe = json.loads((bundle_dir / "parity_probe.json").read_text(encoding="utf-8"))
    assert probe["version"] == 1
    assert len(probe["cases"]) == 2
    for case, window in zip(probe["cases"], windows):
        assert case["bridge_window"] == window
        outputs = case["outputs"]
        assert set(outputs) == {
            "embedding", "phase_logits", "quality_logit", "joint_fault_logits"
        }
        assert len(outputs["embedding"]) == 64
        assert len(outputs["phase_logits"]) == 4
        assert len(outputs["quality_logit"]) == 1
        assert len(outputs["joint_fault_logits"]) == 12
        assert all(np.isfinite(v) for vals in outputs.values() for v in vals)
        # Probe values are true exported-ONNX outputs, recomputed independently.
        expected = _run_onnx(bundle_dir, window)
        for name in outputs:
            assert np.allclose(outputs[name], expected[name], atol=1e-5, rtol=1e-5), name


def test_export_auto_discovers_parity_windows_and_defaults_provenance(tmp_path: Path) -> None:
    artifacts, bundle_dir, pose_path = _setup_export_inputs(tmp_path)
    # Auto-discovery: <artifacts-dir>/parity_windows.json (written by train_and_eval.py).
    (artifacts / "parity_windows.json").write_text(
        json.dumps(_real_bridge_windows(1)), encoding="utf-8"
    )

    manifest = _run_export(bundle_dir, artifacts, pose_path, [])

    assert manifest["output_spec"] == EXPECTED_OUTPUT_SPEC
    assert manifest["training_method"] == "builtin"
    assert "method_sha256" not in manifest
    assert "test_adaptive_reuse" not in manifest
    probe = json.loads((bundle_dir / "parity_probe.json").read_text(encoding="utf-8"))
    assert probe["version"] == 1
    assert len(probe["cases"]) == 1

    # And without any windows file the probe is simply omitted (old bundles still export).
    artifacts2, bundle2, pose2 = _setup_export_inputs(tmp_path / "again")
    manifest2 = _run_export(bundle2, artifacts2, pose2, [])
    assert manifest2["output_spec"] == EXPECTED_OUTPUT_SPEC
    assert not (bundle2 / "parity_probe.json").exists()


# ---------------------------------------------------------------------------
# Protocol P3 selection helper
# ---------------------------------------------------------------------------


def _sample(person: str, split: str, video: str | None = None, idx: int = 0) -> dict:
    return {
        "person_id": person,
        "video_id": video or f"v_{person}_{idx}",
        "exercise_id": "squat",
        "split": split,
        "window": {},
        "phase": 0,
        "quality_good": 1,
        "fault": [0.0] * 12,
    }


def test_p3_chooses_val_when_present_and_never_test() -> None:
    samples = (
        [_sample("train_p1", "train"), _sample("train_p2", "train")]
        + [_sample("val_p1", "val", idx=i) for i in range(2)]
        + [_sample("test_p1", "test")]
    )
    plan = determine_selection_split(samples, seed=42)
    assert plan["selected_on"] == "val"
    assert decide_selected_on(1, 2) == "val"
    assert {s["split"] for s in plan["selection_samples"]} == {"val"}
    assert {s["person_id"] for s in plan["selection_samples"]} == {"val_p1"}
    assert {s["person_id"] for s in plan["fit_samples"]} == {"train_p1", "train_p2"}
    # Test people appear only in the reporting bucket, never in selection/fit.
    assert "test_p1" not in plan["selection_person_ids"]
    assert "test_p1" not in plan["fit_person_ids"]


def test_p3_internal_holdout_is_person_disjoint_and_deterministic() -> None:
    samples = (
        [_sample(f"train_p{i}", "train", idx=j) for i in range(5) for j in range(2)]
        + [_sample("test_p1", "test")]
    )
    plan = determine_selection_split(samples, seed=42)
    assert plan["selected_on"] == "internal_train_holdout"
    assert decide_selected_on(0, 5) == "internal_train_holdout"

    fit_people = {s["person_id"] for s in plan["fit_samples"]}
    sel_people = {s["person_id"] for s in plan["selection_samples"]}
    assert fit_people.isdisjoint(sel_people), "no person may straddle inner-fit/inner-val"
    assert fit_people | sel_people == {f"train_p{i}" for i in range(5)}
    assert len(sel_people) == 1  # ~20% of 5 people
    assert plan["internal_holdout_person_ids"] == sorted(sel_people)
    assert {s["split"] for s in plan["selection_samples"]} == {"train"}

    # Deterministic for a fixed seed (and matches the standalone carve helper).
    again = determine_selection_split(samples, seed=42)
    assert again["selection_person_ids"] == plan["selection_person_ids"]
    fit2, val2 = carve_person_holdout(plan["train_samples"], seed=42)
    assert sorted({s["person_id"] for s in val2}) == sorted(sel_people)
    assert sorted({s["person_id"] for s in fit2}) == sorted(fit_people)


def test_p3_single_train_person_never_falls_back_to_test() -> None:
    samples = (
        [_sample("only_p", "train", video="v_a"), _sample("only_p", "train", video="v_b")]
        + [_sample(f"test_p{i}", "test") for i in range(3)]
    )
    plan = determine_selection_split(samples, seed=42)
    assert plan["selected_on"] == "single_train_person_no_holdout"
    assert decide_selected_on(0, 1) == "single_train_person_no_holdout"
    # Selection samples come only from train (clip holdout), never test people.
    assert {s["split"] for s in plan["selection_samples"]} == {"train"}
    assert {s["person_id"] for s in plan["selection_samples"]} == {"only_p"}
    fit_videos = {s["video_id"] for s in plan["fit_samples"]}
    sel_videos = {s["video_id"] for s in plan["selection_samples"]}
    assert fit_videos.isdisjoint(sel_videos)


def test_p3_decide_selected_on_truth_table() -> None:
    assert decide_selected_on(val_count=3, train_people_count=5) == "val"
    assert decide_selected_on(val_count=0, train_people_count=2) == "internal_train_holdout"
    assert decide_selected_on(val_count=0, train_people_count=1) == "single_train_person_no_holdout"
    assert decide_selected_on(val_count=0, train_people_count=0) == "single_train_person_no_holdout"


# ---------------------------------------------------------------------------
# --eval-only-bundle
# ---------------------------------------------------------------------------


def _write_eval_index(tmp_path: Path) -> Path:
    fx = json.loads((REPO_ROOT / "fixtures" / "reps_golden.json").read_text(encoding="utf-8"))
    dot_path = tmp_path / "dots.json"
    dot_path.write_text(json.dumps(fx["table"]), encoding="utf-8")
    videos = [
        {"video_id": "v_train", "person_id": "person_train", "exercise_id": "squat",
         "split": "train", "is_reference": False, "dot_table_path": str(dot_path)},
        {"video_id": "v_val", "person_id": "person_val", "exercise_id": "squat",
         "split": "val", "is_reference": False, "dot_table_path": str(dot_path)},
        {"video_id": "v_test", "person_id": "person_test", "exercise_id": "squat",
         "split": "test", "is_reference": False, "dot_table_path": str(dot_path)},
    ]
    labels = [
        {
            "label_id": f"l_{split}", "video_id": f"v_{split}", "person_id": f"person_{split}",
            "exercise_id": "squat", "start_ms": 1500, "end_ms": 5500,
            "quality": "good", "fault_joints": [], "notes": "", "created_at_ms": 1,
            "status": "accepted", "source": "human", "fault_verdicts": [], "submissions": [],
        }
        for split in ("train", "val", "test")
    ]
    index_path = tmp_path / "project_index.json"
    index_path.write_text(
        json.dumps({"videos": videos, "labels": labels, "settings": {}}), encoding="utf-8"
    )
    return index_path


def test_parser_defaults_and_config(tmp_path: Path) -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.config is None
    assert defaults.eval_only_bundle is None
    assert defaults.split == "val"
    assert defaults.out_dir is None  # falls back to --artifacts-dir in main()

    config_path = tmp_path / "method_config.json"
    config_path.write_text(json.dumps({"seed": 123, "lr": 0.001}), encoding="utf-8")
    args = parser.parse_args(
        ["--config", str(config_path), "--split", "test", "--out-dir", str(tmp_path / "out")]
    )
    assert args.config == config_path
    assert args.split == "test"
    assert args.out_dir == tmp_path / "out"

    # argparse itself rejects --split train for the CLI.
    with pytest.raises(SystemExit):
        parser.parse_args(["--split", "train"])


def test_validate_eval_split_rejects_train() -> None:
    assert validate_eval_split("val") == "val"
    assert validate_eval_split("TEST") == "test"
    with pytest.raises(ValueError, match="train"):
        validate_eval_split("train")


def test_eval_only_bundle_evaluates_val_and_rejects_train(tmp_path: Path) -> None:
    artifacts, bundle_dir, pose_path = _setup_export_inputs(tmp_path)
    _run_export(bundle_dir, artifacts, pose_path, [])
    index_path = _write_eval_index(tmp_path)

    # Function-level rejection of "train" before any eval_report is written.
    with pytest.raises(ValueError, match="train"):
        run_eval_only_bundle(
            bundle_dir, index_path, out_dir=tmp_path / "bad_out", split="train"
        )
    assert not (tmp_path / "bad_out" / "eval_report.json").exists()

    # CLI: evaluate on val without retraining.
    out_dir = tmp_path / "eval_out"
    proc = subprocess.run(
        [
            sys.executable, str(TRAINING_DIR / "train_and_eval.py"),
            "--eval-only-bundle", str(bundle_dir),
            "--index-path", str(index_path),
            "--split", "val",
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_ROOT / "rubrics"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"eval-only failed: {proc.stderr}\n{proc.stdout}"
    report = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    assert report["split"] == "val"
    assert report["num_samples"] == 4  # 1 val label x 4 phase windows
    for key in ("phase_accuracy", "quality_f1", "fault_f1", "rep_count_mae"):
        assert key in report and np.isfinite(report[key])
    assert 0.0 <= report["phase_accuracy"] <= 1.0
    assert report["rep_count_mae"] >= 0.0
    assert report["combined_score"] == pytest.approx(
        report["phase_accuracy"] + report["quality_f1"] + report["fault_f1"]
    )

    # CLI rejects --split train (argparse choices).
    proc_train = subprocess.run(
        [
            sys.executable, str(TRAINING_DIR / "train_and_eval.py"),
            "--eval-only-bundle", str(bundle_dir),
            "--index-path", str(index_path),
            "--split", "train",
            "--out-dir", str(tmp_path / "eval_out_train"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_train.returncode != 0
    assert not (tmp_path / "eval_out_train" / "eval_report.json").exists()
