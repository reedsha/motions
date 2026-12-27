"""Unit tests for label format v2 filtering, per-fault mapping, and provenance summaries."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import onnx
from onnx import TensorProto, helper
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

from dataset import (  # noqa: E402
    JOINT_FAULT_NAMES,
    RUBRIC_FAULT_TO_JOINTS,
    WindowDataset,
    encode_fault_vector,
    filter_and_summarize_labels,
    label_fault_joints,
    verify_no_person_leakage,
)
from models import MovementEncoder  # noqa: E402
from train_and_eval import load_samples_with_summary  # noqa: E402


def _videos() -> dict:
    return {
        "v_train_a": {"video_id": "v_train_a", "split": "train", "exercise_id": "squat"},
        "v_train_b": {"video_id": "v_train_b", "split": "train", "exercise_id": "squat"},
        "v_test_a": {"video_id": "v_test_a", "split": "test", "exercise_id": "squat"},
        "v_test_b": {"video_id": "v_test_b", "split": "test", "exercise_id": "squat"},
    }


def _label(label_id: str, video_id: str, **extra) -> dict:
    base = {
        "label_id": label_id,
        "video_id": video_id,
        "person_id": f"person_{video_id}",
        "exercise_id": "squat",
        "start_ms": 1500,
        "end_ms": 5500,
        "quality": "needs_work",
        "fault_joints": [],
        "notes": "",
        "created_at_ms": 1,
        "status": "accepted",
        "source": "human",
        "fault_verdicts": [],
        "submissions": [],
    }
    base.update(extra)
    return base


def test_filters_proposed_and_disputed_keeps_accepted_and_gold() -> None:
    labels = [
        _label("l_acc", "v_train_a", status="accepted"),
        _label("l_gold", "v_test_a", status="gold"),
        _label("l_prop", "v_train_a", status="proposed"),
        _label("l_disp", "v_train_b", status="disputed"),
    ]
    kept, summary = filter_and_summarize_labels(labels, _videos(), rubrics_dir=REPO_ROOT / "rubrics")

    assert {l["label_id"] for l in kept} == {"l_acc", "l_gold"}
    assert summary["skipped_proposed"] == 1
    assert summary["skipped_disputed"] == 1
    assert summary["total_in_index"] == 4
    assert summary["used_for_training"] == 2
    assert summary["counts_by_status"]["accepted"] == 1
    assert summary["counts_by_status"]["gold"] == 1
    assert summary["counts_by_status"]["proposed"] == 1
    assert summary["counts_by_status"]["disputed"] == 1


def test_legacy_labels_without_status_default_to_accepted() -> None:
    legacy = _label("l_legacy", "v_train_a", fault_joints=["left_knee", "torso"])
    del legacy["status"]
    del legacy["source"]

    kept, summary = filter_and_summarize_labels([legacy], _videos(), rubrics_dir=REPO_ROOT / "rubrics")

    assert len(kept) == 1
    assert kept[0]["status"] == "accepted"
    assert summary["counts_by_status"]["accepted"] == 1
    assert summary["used_for_training"] == 1
    assert summary["skipped_proposed"] == 0
    assert summary["skipped_disputed"] == 0
    # Legacy provenance defaults match Rust LabelSource default ("human").
    assert summary["counts_by_source"] == {"human": 1}


def test_test_split_gold_preference_excludes_non_gold_test_labels() -> None:
    labels = [
        _label("train_agent", "v_train_a", status="accepted", source="agent"),
        _label("test_agent_acc", "v_test_a", status="accepted", source="agent"),
        _label("test_gold", "v_test_b", status="gold", source="dataset_expert"),
        _label("test_proposed", "v_test_a", status="proposed", source="agent"),
    ]
    kept, summary = filter_and_summarize_labels(labels, _videos(), rubrics_dir=REPO_ROOT / "rubrics")

    assert {l["label_id"] for l in kept} == {"train_agent", "test_gold"}
    assert summary["test_split_used_gold_only"] is True
    assert summary["skipped_proposed"] == 1
    assert summary["skipped_disputed"] == 0


def test_test_split_falls_back_to_accepted_when_no_gold() -> None:
    labels = [
        _label("train_agent", "v_train_a", status="accepted", source="agent"),
        _label("test_agent_acc", "v_test_a", status="accepted", source="agent"),
    ]
    kept, summary = filter_and_summarize_labels(labels, _videos(), rubrics_dir=REPO_ROOT / "rubrics")

    assert {l["label_id"] for l in kept} == {"train_agent", "test_agent_acc"}
    assert summary["test_split_used_gold_only"] is False


def test_rubric_fault_ids_map_to_joint_fault_names(tmp_path: Path) -> None:
    # Isolate from repo rubrics so auto_label_enabled is purely from the test rubric.
    rubric = {
        "exercise_id": "squat",
        "rubric_version": "9.9.9",
        "title": "Test",
        "summary": "Test",
        "faults": [
            {
                "id": fid,
                "title": fid,
                "description": fid,
                "decided_by": "llm",
                "required_views": ["side"],
                "focus_phases": ["peak"],
                "auto_label_enabled": True,
            }
            for fid in RUBRIC_FAULT_TO_JOINTS
        ],
    }
    (tmp_path / "squat.json").write_text(json.dumps(rubric), encoding="utf-8")

    expected_cases = [
        ("shallow_depth", {"left_knee", "right_knee"}),
        ("knee_valgus", {"left_knee", "right_knee"}),
        ("knee_lr_asymmetry", {"left_knee", "right_knee"}),
        ("excessive_torso_lean", {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}),
        ("rounded_back", {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}),
        ("lumbar_hyperextension", {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}),
        ("lumbar_sag", {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}),
        ("heel_lift", {"left_ankle", "right_ankle"}),
        ("insufficient_hip_extension", {"left_hip", "right_hip"}),
        ("hip_lr_asymmetry", {"left_hip", "right_hip"}),
        ("pelvic_drop", {"left_hip", "right_hip"}),
        ("pelvis_rotation", {"left_hip", "right_hip"}),
        ("insufficient_limb_extension", {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}),
        ("jerky_limb_movement", {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}),
        ("neck_strain", {"left_shoulder", "right_shoulder"}),
    ]
    for fid, expected_joints in expected_cases:
        lbl = _label(
            f"lbl_{fid}",
            "v_train_a",
            fault_verdicts=[
                {
                    "fault_id": fid,
                    "decided_by": "llm",
                    "verdict": "yes",
                    "confidence": 0.9,
                    "evidence_frame": None,
                    "reason": "test",
                }
            ],
        )
        got = label_fault_joints(lbl, exercise_id="squat", rubrics_dir=tmp_path)
        assert set(got) == expected_joints, f"{fid}: {got} != {expected_joints}"

    # Only verdict == "yes" counts; "no" and "cant_tell" must not create positive targets.
    verdict_lbl = _label(
        "l_verdicts",
        "v_train_a",
        fault_verdicts=[
            {"fault_id": "heel_lift", "verdict": "yes"},
            {"fault_id": "knee_valgus", "verdict": "no"},
            {"fault_id": "rounded_back", "verdict": "cant_tell"},
        ],
    )
    assert set(label_fault_joints(verdict_lbl, "squat", tmp_path)) == {"left_ankle", "right_ankle"}

    # Legacy fault_joints and v2 fault_verdicts combine cleanly onto 12-dim JOINT_FAULT_NAMES.
    mixed = _label(
        "l_mixed",
        "v_train_a",
        fault_joints=["left_elbow", "torso"],
        fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}],
    )
    joints = label_fault_joints(mixed, "squat", tmp_path)
    vec = encode_fault_vector(joints)
    assert len(vec) == len(JOINT_FAULT_NAMES) == 12
    active = {JOINT_FAULT_NAMES[i] for i, v in enumerate(vec) if v == 1.0}
    assert active == {
        "left_elbow",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "left_ankle",
        "right_ankle",
    }


def test_disabled_rubric_faults_ignored_for_agent_but_honored_for_gold_and_human(
    tmp_path: Path,
) -> None:
    rubric = {
        "exercise_id": "squat",
        "rubric_version": "1.0.0",
        "title": "Squat",
        "summary": "Test rubric",
        "faults": [
            {
                "id": "knee_valgus",
                "title": "Knee valgus",
                "description": "Inward knees",
                "decided_by": "llm",
                "required_views": ["front"],
                "focus_phases": ["peak"],
                "auto_label_enabled": False,
            },
            {
                "id": "heel_lift",
                "title": "Heel lift",
                "description": "Heels rise",
                "decided_by": "llm",
                "required_views": ["side"],
                "focus_phases": ["peak"],
                "auto_label_enabled": True,
            },
        ],
    }
    (tmp_path / "squat.json").write_text(json.dumps(rubric), encoding="utf-8")

    def make_faults() -> list[dict]:
        return [
            {"fault_id": "knee_valgus", "verdict": "yes", "confidence": 0.9},
            {"fault_id": "heel_lift", "verdict": "yes", "confidence": 0.8},
        ]

    agent_lbl = _label(
        "agent_l",
        "v_train_a",
        status="accepted",
        source="agent",
        # Rust v2 mirrors `yes` verdict fault IDs into fault_joints too.
        fault_joints=["knee_valgus", "heel_lift"],
        fault_verdicts=make_faults(),
    )
    # Also runs cleanly through filter_and_summarize_labels.
    kept, _ = filter_and_summarize_labels([agent_lbl], _videos(), rubrics_dir=tmp_path)
    assert len(kept) == 1
    assert set(label_fault_joints(agent_lbl, "squat", tmp_path)) == {"left_ankle", "right_ankle"}

    human_lbl = _label(
        "human_l",
        "v_train_a",
        status="accepted",
        source="human",
        fault_joints=["knee_valgus", "heel_lift"],
        fault_verdicts=make_faults(),
    )
    assert set(label_fault_joints(human_lbl, "squat", tmp_path)) == {
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    }

    gold_lbl = _label(
        "gold_l",
        "v_train_a",
        status="gold",
        source="dataset_expert",
        fault_joints=["knee_valgus", "heel_lift"],
        fault_verdicts=make_faults(),
    )
    assert set(label_fault_joints(gold_lbl, "squat", tmp_path)) == {
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    }

    # A direct joint target in fault_joints (not a rubric fault ID) is never disabled by rubric flags.
    direct_joint_agent = _label(
        "direct_joint",
        "v_train_a",
        status="accepted",
        source="agent",
        fault_joints=["left_knee"],
    )
    assert label_fault_joints(direct_joint_agent, "squat", tmp_path) == ["left_knee"]


def test_label_summary_counts_models_and_rubric_versions() -> None:
    labels = [
        _label(
            "l1",
            "v_train_a",
            status="accepted",
            source="agent",
            rubric_version="1.0.0",
            submissions=[
                {"model": "model-b", "rubric_version": "1.0.0"},
                {"model": "model-a", "rubric_version": "1.0.0"},
                {"model": "model-b", "rubric_version": "1.0.0"},
            ],
        ),
        _label(
            "l2",
            "v_test_a",
            status="gold",
            source="dataset_expert",
            rubric_version="2.0.0",
            submissions=[],
        ),
        _label(
            "l3",
            "v_train_b",
            status="proposed",
            source="agent",
            rubric_version="1.0.0",
            submissions=[{"model": "skipped-model", "rubric_version": "1.0.0"}],
        ),
        _label(
            "l4",
            "v_train_b",
            status="disputed",
            source="agent",
            rubric_version="1.0.0",
            submissions=[{"model": "disputed-model", "rubric_version": "1.0.0"}],
        ),
    ]
    kept, summary = filter_and_summarize_labels(labels, _videos(), rubrics_dir=REPO_ROOT / "rubrics")

    assert {l["label_id"] for l in kept} == {"l1", "l2"}
    assert summary["total_in_index"] == 4
    assert summary["used_for_training"] == 2
    assert summary["skipped_proposed"] == 1
    assert summary["skipped_disputed"] == 1
    assert summary["counts_by_status"] == {
        "accepted": 1,
        "disputed": 1,
        "gold": 1,
        "proposed": 1,
    }
    assert summary["counts_by_source"] == {"agent": 1, "dataset_expert": 1}
    assert summary["models_used"] == ["model-a", "model-b"]
    assert summary["rubric_versions"] == ["1.0.0", "2.0.0"]
    assert summary["test_split_used_gold_only"] is True


def test_load_samples_with_summary_filters_and_maps_faults(tmp_path: Path) -> None:
    fx = json.loads((REPO_ROOT / "fixtures" / "reps_golden.json").read_text(encoding="utf-8"))
    table = fx["table"]
    dot_path = tmp_path / "dots_train.json"
    dot_path.write_text(json.dumps(table), encoding="utf-8")
    test_dot_path = tmp_path / "dots_test.json"
    test_dot_path.write_text(json.dumps(table), encoding="utf-8")

    videos = [
        {
            "video_id": "v_train_a",
            "person_id": "person_a",
            "exercise_id": "squat",
            "split": "train",
            "is_reference": False,
            "dot_table_path": str(dot_path),
        },
        {
            "video_id": "v_test_a",
            "person_id": "person_b",
            "exercise_id": "squat",
            "split": "test",
            "is_reference": False,
            "dot_table_path": str(test_dot_path),
        },
    ]
    labels = [
        _label(
            "train_ok",
            "v_train_a",
            status="accepted",
            source="agent",
            quality="needs_work",
            fault_joints=["left_knee"],
            fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}],
        ),
        _label("train_prop", "v_train_a", status="proposed", source="agent"),
        _label("test_agent", "v_test_a", status="accepted", source="agent", quality="good"),
        _label(
            "test_gold",
            "v_test_a",
            status="gold",
            source="dataset_expert",
            quality="good",
            fault_verdicts=[{"fault_id": "knee_valgus", "verdict": "yes"}],
        ),
    ]
    index = {"videos": videos, "labels": labels, "settings": {}}
    index_path = tmp_path / "project_index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    samples, summary = load_samples_with_summary(index_path, rubrics_dir=REPO_ROOT / "rubrics")
    # 2 labels kept x 4 phase windows each = 8 samples.
    assert len(samples) == 8
    assert summary["used_for_training"] == 2
    assert summary["test_split_used_gold_only"] is True

    split_info = verify_no_person_leakage(samples)
    assert split_info["total_recordings"] == 2

    train_samples = [s for s in samples if s["split"] == "train"]
    test_samples = [s for s in samples if s["split"] == "test"]
    assert len(train_samples) == 4 and len(test_samples) == 4
    expected_train_faults = encode_fault_vector(["left_knee", "left_ankle", "right_ankle"])
    expected_test_faults = encode_fault_vector(["left_knee", "right_knee"])
    assert train_samples[0]["fault"] == expected_train_faults
    assert test_samples[0]["fault"] == expected_test_faults
    assert train_samples[0]["quality_good"] == 0
    assert test_samples[0]["quality_good"] == 1

    # WindowDataset consumes the mapped fault vectors cleanly.
    ds = WindowDataset(samples)
    assert ds.fault.shape == (8, 12)


def test_export_bundle_writes_label_summary_to_manifest(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    bundle_dir = tmp_path / "bundle"
    artifacts.mkdir()
    bundle_dir.mkdir()

    encoder = MovementEncoder()
    torch.save(encoder.state_dict(), artifacts / "best_encoder.pt")

    # Minimal valid ONNX graph used only for SHA-256 + manifest registration.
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

    label_summary = {
        "total_in_index": 12,
        "used_for_training": 7,
        "skipped_proposed": 3,
        "skipped_disputed": 2,
        "counts_by_status": {"accepted": 5, "gold": 2, "proposed": 3, "disputed": 2},
        "counts_by_source": {"agent": 5, "dataset_expert": 2},
        "models_used": ["gemini-test"],
        "rubric_versions": ["1.0.0"],
        "test_split_used_gold_only": True,
    }
    (artifacts / "benchmark_report.json").write_text(
        json.dumps({"label_summary": label_summary}), encoding="utf-8"
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "export_bundle.py"),
            "--artifacts-dir",
            str(artifacts),
            "--bundle-dir",
            str(bundle_dir),
            "--pose-model",
            str(pose_path),
            "--pose-input-size",
            "1,3,64,64",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"export failed: {proc.stderr}\n{proc.stdout}"

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["label_summary"] == label_summary
    assert (bundle_dir / "movement_encoder.onnx").is_file()


def test_export_bundle_omits_label_summary_when_report_missing(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    bundle_dir = tmp_path / "bundle"
    artifacts.mkdir()
    bundle_dir.mkdir()

    encoder = MovementEncoder()
    torch.save(encoder.state_dict(), artifacts / "best_encoder.pt")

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
    pose_path = tmp_path / "pose.onnx"
    onnx.save(pose_model, str(pose_path))

    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "export_bundle.py"),
            "--artifacts-dir",
            str(artifacts),
            "--bundle-dir",
            str(bundle_dir),
            "--pose-model",
            str(pose_path),
            "--pose-input-size",
            "1,3,64,64",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"export failed: {proc.stderr}\n{proc.stdout}"
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "label_summary" not in manifest
