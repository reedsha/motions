"""Tests for fault-supervision pre-flight guardrail (WP2) and Protocol P3 full-train refit (WP4)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

from dataset import (  # noqa: E402
    JOINT_FAULT_NAMES,
    fault_target_stats,
    filter_and_summarize_labels,
    label_fault_supervision,
)
from models import MovementEncoder  # noqa: E402
import train_and_eval as tae  # noqa: E402
from train_and_eval import (  # noqa: E402
    determine_selection_split,
    fit_candidate,
    load_samples_with_summary,
    run_eval_only_bundle,
    select_and_refit,
    validate_fault_supervision_preflight,
)

REPO_RUBRICS = REPO_ROOT / "rubrics"


def _write_rubric(rubrics_dir: Path, faults: list[dict[str, Any]], exercise_id: str = "squat") -> Path:
    rubrics_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "exercise_id": exercise_id,
        "rubric_version": "9.9.9",
        "title": "Test Rubric",
        "summary": "Test rubric",
        "faults": faults,
    }
    path = rubrics_dir / f"{exercise_id}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return rubrics_dir


def _fault(fid: str, target_joints: list[str], auto_label_enabled: bool = True) -> dict[str, Any]:
    return {
        "id": fid,
        "title": fid,
        "description": fid,
        "decided_by": "llm",
        "required_views": ["side"],
        "focus_phases": ["peak"],
        "auto_label_enabled": auto_label_enabled,
        "target_joints": target_joints,
    }


def _label(label_id: str, video_id: str, split_person: str, **extra: Any) -> dict[str, Any]:
    base = {
        "label_id": label_id,
        "video_id": video_id,
        "person_id": split_person,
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


def _write_index(
    tmp_path: Path,
    videos: list[dict[str, Any]],
    labels: list[dict[str, Any]],
) -> Path:
    fx = json.loads((REPO_ROOT / "fixtures" / "reps_golden.json").read_text(encoding="utf-8"))
    dot_path = tmp_path / "dots.json"
    dot_path.write_text(json.dumps(fx["table"]), encoding="utf-8")
    enriched_videos = []
    for v in videos:
        item = dict(v)
        item.setdefault("dot_table_path", str(dot_path))
        item.setdefault("is_reference", False)
        enriched_videos.append(item)
    index_path = tmp_path / "project_index.json"
    index_path.write_text(
        json.dumps({"videos": enriched_videos, "labels": labels, "settings": {}}),
        encoding="utf-8",
    )
    return index_path


def _parse_guardrail_stderr(captured_err: str) -> dict[str, Any]:
    lines = [ln for ln in captured_err.splitlines() if ln.strip()]
    json_lines = []
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("reason_code") == "fault_supervision_guardrail":
                json_lines.append(obj)
    assert json_lines, f"No guardrail JSON line found in stderr:\n{captured_err}"
    assert json_lines[-1] == json.loads(json.dumps(json_lines[-1]))
    return json_lines[-1]


def _synthetic_window_sample(
    person: str, split: str, video: str, phase: int = 0, tag: str = "t"
) -> dict[str, Any]:
    coords = [[[0.01 * phase, -0.01 * phase]] * 17 for _ in range(4)]
    return {
        "person_id": person,
        "video_id": video,
        "exercise_id": "squat",
        "split": split,
        "label_id": f"l_{video}",
        "tags": [tag],
        "is_reference": False,
        "phase": phase % 4,
        "quality_good": 1,
        "fault": [0.0] * 12,
        "fault_mask": [1.0] * 12,
        "window": {
            "coords": coords,
            "visibility": [[1.0] * 17 for _ in range(4)],
            "torso_angle_rad": [0.0] * 4,
        },
    }


# ---------------------------------------------------------------------------
# Task 1: Fault-supervision guardrail
# ---------------------------------------------------------------------------


def test_guardrail_passes_on_repo_starter_rubrics(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    videos = [
        {"video_id": "v_train_a", "person_id": "p_train_a", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_train_b", "person_id": "p_train_b", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_test_a", "person_id": "p_test_a", "exercise_id": "squat", "split": "test"},
    ]
    labels = [
        _label(
            "l_tr_a",
            "v_train_a",
            "p_train_a",
            fault_verdicts=[
                {"fault_id": "shallow_depth", "verdict": "yes"},
                {"fault_id": "heel_lift", "verdict": "no"},
            ],
        ),
        _label(
            "l_tr_b",
            "v_train_b",
            "p_train_b",
            quality="good",
            fault_verdicts=[{"fault_id": "knee_valgus", "verdict": "no"}],
        ),
        _label(
            "l_te_a",
            "v_test_a",
            "p_test_a",
            status="gold",
            fault_verdicts=[{"fault_id": "excessive_torso_lean", "verdict": "yes"}],
        ),
    ]
    index_path = _write_index(tmp_path, videos, labels)
    samples, label_summary = load_samples_with_summary(index_path, rubrics_dir=REPO_RUBRICS)

    assert label_summary["unmapped_fault_ids"] == []
    stats = validate_fault_supervision_preflight(
        samples, label_summary, {}, rubrics_dir=REPO_RUBRICS
    )
    assert stats["ok"] is True
    assert stats["warnings"] == []
    assert stats["splits"]["train"]["needs_work_with_yes"] > 0
    assert stats["splits"]["train"]["pos_masked"] > 0
    assert stats["splits"]["train"]["pos_masked_samples"] > 0
    assert stats["splits"]["test"]["needs_work_with_yes"] > 0
    assert stats["splits"]["test"]["pos_masked"] > 0
    assert "WARNING" not in capsys.readouterr().err


def test_guardrail_unmapped_fault_ids_fails_with_stderr_json_and_opt_in_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    rubrics_dir = _write_rubric(
        tmp_path / "rubrics",
        [_fault("heel_lift", ["left_ankle", "right_ankle"])],
    )
    videos = [
        {"video_id": "v_train_a", "person_id": "p_train_a", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_test_a", "person_id": "p_test_a", "exercise_id": "squat", "split": "test"},
    ]
    labels = [
        _label(
            "l_tr",
            "v_train_a",
            "p_train_a",
            fault_verdicts=[
                {"fault_id": "heel_lift", "verdict": "yes"},
                {"fault_id": "mystery_fault_xyz", "verdict": "yes"},
            ],
        ),
        _label(
            "l_te",
            "v_test_a",
            "p_test_a",
            status="gold",
            fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}],
        ),
    ]
    index_path = _write_index(tmp_path, videos, labels)
    samples, label_summary = load_samples_with_summary(index_path, rubrics_dir=rubrics_dir)
    assert label_summary["unmapped_fault_ids"] == ["mystery_fault_xyz"]
    # heel_lift is still mapped, so pos_masked > 0; only unmapped_fault_ids triggers.
    assert fault_target_stats(samples, rubrics_dir)["train"]["pos_masked"] > 0

    with pytest.raises(SystemExit) as exc_info:
        validate_fault_supervision_preflight(samples, label_summary, {}, rubrics_dir=rubrics_dir)
    assert exc_info.value.code  # non-empty short human message -> non-zero exit
    captured = capsys.readouterr()
    payload = _parse_guardrail_stderr(captured.err)
    assert payload["reason_code"] == "fault_supervision_guardrail"
    assert isinstance(payload["error"], str) and payload["error"]
    details = payload["details"]
    assert "mystery_fault_xyz" in details["unmapped_fault_ids"]
    assert "mystery_fault_xyz" in details["offending_fault_ids"]
    assert "squat" in details["offending_exercises"]
    assert set(("train", "val", "test")).issubset(details["splits"].keys())
    # Confirm exactly one compact JSON line was emitted for a pure failure.
    assert len(captured.err.strip().splitlines()) == 1

    # Opt-in via config: passes, prints loud WARNING to stderr, records warning in stats.
    stats = validate_fault_supervision_preflight(
        samples, label_summary, {"allow_unmapped_faults": True}, rubrics_dir=rubrics_dir
    )
    captured_opt = capsys.readouterr()
    assert "WARNING:" in captured_opt.err
    assert "allow_unmapped_faults" in captured_opt.err
    assert len(stats["warnings"]) == 1
    assert stats["warnings"][0].startswith("WARNING:")
    assert stats["unmapped_fault_ids"] == ["mystery_fault_xyz"]


def test_guardrail_zero_fault_supervision_on_train_explicit_empty_and_masked_targets(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    rubrics_dir = _write_rubric(
        tmp_path / "rubrics",
        [
            _fault("qualitative_only", []),
            _fault("knee_thing", ["left_knee", "right_knee"]),
            _fault("heel_lift", ["left_ankle", "right_ankle"]),
        ],
    )
    videos = [
        {"video_id": "v_train_a", "person_id": "p_train_a", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_test_a", "person_id": "p_test_a", "exercise_id": "squat", "split": "test"},
    ]
    labels = [
        _label(
            "l_tr",
            "v_train_a",
            "p_train_a",
            quality="needs_work",
            fault_verdicts=[
                {"fault_id": "qualitative_only", "verdict": "yes"},
                # cant_tell supervises knees in the mask as masked/ignored (no positive target).
                {"fault_id": "knee_thing", "verdict": "cant_tell"},
            ],
        ),
        _label(
            "l_te",
            "v_test_a",
            "p_test_a",
            status="gold",
            fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}],
        ),
    ]
    index_path = _write_index(tmp_path, videos, labels)
    samples, label_summary = load_samples_with_summary(index_path, rubrics_dir=rubrics_dir)
    # Explicit target_joints: [] is intentional mapping, NOT unmapped_fault_ids.
    assert label_summary["unmapped_fault_ids"] == []
    tr = fault_target_stats(samples, rubrics_dir)["train"]
    assert tr["needs_work_with_yes"] == 4  # 1 label -> 4 phase windows
    assert tr["pos_masked"] == 0
    assert tr["pos_masked_samples"] == 0

    with pytest.raises(SystemExit):
        validate_fault_supervision_preflight(samples, label_summary, {}, rubrics_dir=rubrics_dir)
    captured = capsys.readouterr()
    payload = _parse_guardrail_stderr(captured.err)
    assert payload["reason_code"] == "fault_supervision_guardrail"
    assert "train_zero_fault_supervision" in payload["details"]["failures"]
    assert "test_zero_fault_supervision" not in payload["details"]["failures"]
    assert "qualitative_only" in payload["details"]["offending_fault_ids"]
    assert "squat" in payload["details"]["offending_exercises"]
    assert payload["details"]["splits"]["train"]["pos_masked"] == 0

    stats = validate_fault_supervision_preflight(
        samples, label_summary, {"allow_zero_fault_supervision": True}, rubrics_dir=rubrics_dir
    )
    assert any("allow_zero_fault_supervision" in w for w in stats["warnings"])
    assert "WARNING:" in capsys.readouterr().err


def test_guardrail_zero_fault_supervision_on_test_split_and_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    rubrics_dir = _write_rubric(
        tmp_path / "rubrics",
        [
            _fault("qualitative_only", []),
            _fault("heel_lift", ["left_ankle", "right_ankle"]),
        ],
    )
    videos = [
        {"video_id": "v_train_a", "person_id": "p_train_a", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_test_a", "person_id": "p_test_a", "exercise_id": "squat", "split": "test"},
    ]
    labels = [
        _label(
            "l_tr",
            "v_train_a",
            "p_train_a",
            fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}],
        ),
        _label(
            "l_te",
            "v_test_a",
            "p_test_a",
            status="gold",
            fault_verdicts=[{"fault_id": "qualitative_only", "verdict": "yes"}],
        ),
    ]
    index_path = _write_index(tmp_path, videos, labels)
    samples, label_summary = load_samples_with_summary(index_path, rubrics_dir=rubrics_dir)
    assert fault_target_stats(samples, rubrics_dir)["train"]["pos_masked"] > 0
    assert fault_target_stats(samples, rubrics_dir)["test"]["pos_masked"] == 0

    with pytest.raises(SystemExit):
        validate_fault_supervision_preflight(samples, label_summary, {}, rubrics_dir=rubrics_dir)
    payload = _parse_guardrail_stderr(capsys.readouterr().err)
    assert payload["reason_code"] == "fault_supervision_guardrail"
    assert payload["details"]["failures"] == ["test_zero_fault_supervision"]

    stats = validate_fault_supervision_preflight(
        samples, label_summary, {"allow_zero_fault_supervision": True}, rubrics_dir=rubrics_dir
    )
    assert stats["ok"] is True
    assert len(stats["warnings"]) == 1


def test_guardrail_handles_agent_disabled_faults_legacy_fault_joints_and_val_split(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    rubrics_dir = _write_rubric(
        tmp_path / "rubrics",
        [_fault("heel_lift", ["left_ankle", "right_ankle"], auto_label_enabled=False)],
    )
    # Non-gold agent label whose only 'yes' fault is auto_label_enabled=false is ignored
    # consistently -> NOT counted in needs_work_with_yes (so guardrail does not false-positive).
    agent_disabled = _label(
        "ag",
        "v_train_a",
        "p_train_a",
        source="agent",
        status="accepted",
        quality="needs_work",
        fault_joints=["heel_lift"],
        fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}],
    )
    # Legacy human fault_joints with direct joint name IS positive supervision.
    legacy_joint = _label(
        "lg",
        "v_val_a",
        "p_val_a",
        quality="needs_work",
        fault_joints=["left_knee"],
        fault_verdicts=[],
    )
    # Legacy unknown positive fault_joints token on needs_work -> needs_work_with_yes > 0, pos_masked == 0.
    legacy_unknown = _label(
        "lu",
        "v_test_a",
        "p_test_a",
        quality="needs_work",
        fault_joints=["unknown_legacy_fault_token"],
        fault_verdicts=[],
    )

    def mk(lbl: dict[str, Any], split: str) -> dict[str, Any]:
        t, m = label_fault_supervision(lbl, rubrics_dir=rubrics_dir)
        return {
            "split": split,
            "exercise_id": "squat",
            "label": lbl,
            "quality_good": 1 if t == [0.0] * 12 and sum(m) == 12 else 0,
            "fault": t,
            "fault_mask": m,
        }

    s_agent = mk(agent_disabled, "train")
    s_legacy_ok = mk(legacy_joint, "val")
    s_legacy_bad = mk(legacy_unknown, "test")

    st = fault_target_stats([s_agent, s_legacy_ok, s_legacy_bad], rubrics_dir)
    assert st["train"]["needs_work_with_yes"] == 0  # disabled agent fault ignored
    # mk() builds single samples, so val has 1 sample:
    assert st["val"]["needs_work_with_yes"] == 1
    assert st["val"]["pos_masked"] == 1.0
    assert st["test"]["needs_work_with_yes"] == 1
    assert st["test"]["pos_masked"] == 0

    kept, summary = filter_and_summarize_labels(
        [agent_disabled, legacy_joint],
        {
            "v_train_a": {"video_id": "v_train_a", "split": "train"},
            "v_val_a": {"video_id": "v_val_a", "split": "val"},
        },
        rubrics_dir=rubrics_dir,
    )
    assert summary["unmapped_fault_ids"] == []
    # train (agent ignored) + val (legacy left_knee positive) pass cleanly; no test needs_work_with_yes.
    ok_stats = validate_fault_supervision_preflight(
        [s_agent, s_legacy_ok], summary, {}, rubrics_dir=rubrics_dir
    )
    assert ok_stats["ok"] is True

    # Legacy unknown positive token on test triggers test zero-supervision failure.
    _, bad_summary = filter_and_summarize_labels(
        [legacy_unknown], {"v_test_a": {"video_id": "v_test_a", "split": "test"}}, rubrics_dir=rubrics_dir
    )
    with pytest.raises(SystemExit):
        validate_fault_supervision_preflight(
            [s_agent, s_legacy_ok, s_legacy_bad], bad_summary, {}, rubrics_dir=rubrics_dir
        )
    payload = _parse_guardrail_stderr(capsys.readouterr().err)
    assert payload["details"]["failures"] == ["test_zero_fault_supervision"]


def test_guardrail_cli_fails_fast_before_training_and_without_writing_report(tmp_path: Path) -> None:
    rubrics_dir = _write_rubric(
        tmp_path / "rubrics",
        [
            _fault("qualitative_only", []),
            _fault("heel_lift", ["left_ankle", "right_ankle"]),
        ],
    )
    videos = [
        {"video_id": "v_train_a", "person_id": "p_train_a", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_train_b", "person_id": "p_train_b", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_test_a", "person_id": "p_test_a", "exercise_id": "squat", "split": "test"},
    ]
    labels = [
        _label("l_tr1", "v_train_a", "p_train_a", fault_verdicts=[{"fault_id": "qualitative_only", "verdict": "yes"}]),
        _label("l_tr2", "v_train_b", "p_train_b", fault_verdicts=[{"fault_id": "qualitative_only", "verdict": "yes"}]),
        _label("l_te", "v_test_a", "p_test_a", status="gold", fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}]),
    ]
    index_path = _write_index(tmp_path, videos, labels)
    out_dir = tmp_path / "artifacts"

    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "train_and_eval.py"),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(rubrics_dir),
            "--epochs", "1",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    payload = _parse_guardrail_stderr(proc.stderr)
    assert payload["reason_code"] == "fault_supervision_guardrail"
    assert not (out_dir / "benchmark_report.json").exists()
    assert not (out_dir / "best_encoder.pt").exists()

    # With allow_zero_fault_supervision=True in method config, main() proceeds and records stats.
    cfg_path = tmp_path / "method_config.json"
    cfg_path.write_text(json.dumps({"allow_zero_fault_supervision": True, "epochs": 1}), encoding="utf-8")
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "train_and_eval.py"),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(rubrics_dir),
            "--config", str(cfg_path),
            "--epochs", "1",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"{proc_ok.stderr}\n{proc_ok.stdout}"
    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    gs = report["fault_supervision_guardrail"]
    assert gs["ok"] is True
    assert len(gs["warnings"]) == 1
    # label_summary keys unchanged.
    assert "unmapped_fault_ids" in report["label_summary"]
    assert "fault_supervision_counts" in report["label_summary"]


def _export_tiny_bundle(tmp_path: Path) -> Path:
    artifacts = tmp_path / "export_artifacts"
    bundle_dir = tmp_path / "bundle"
    artifacts.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    encoder = MovementEncoder()
    torch.save(encoder.state_dict(), artifacts / "best_encoder.pt")
    (artifacts / "references.json").write_text(
        json.dumps({"embedding_dim": 64, "exercises": {"squat": {"centroid": [0.0] * 64, "phase_centroids": {}}}}),
        encoding="utf-8",
    )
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

    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "export_bundle.py"),
            "--artifacts-dir", str(artifacts),
            "--bundle-dir", str(bundle_dir),
            "--pose-model", str(pose_path),
            "--pose-input-size", "1,3,64,64",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return bundle_dir


def test_run_eval_only_bundle_adds_warning_without_failing_on_zero_fault_targets(tmp_path: Path) -> None:
    rubrics_dir = _write_rubric(
        tmp_path / "rubrics",
        [
            _fault("qualitative_only", []),
            _fault("heel_lift", ["left_ankle", "right_ankle"]),
        ],
    )
    bundle_dir = _export_tiny_bundle(tmp_path)
    videos = [
        {"video_id": "v_train_a", "person_id": "p_train_a", "exercise_id": "squat", "split": "train"},
        {"video_id": "v_val_a", "person_id": "p_val_a", "exercise_id": "squat", "split": "val"},
        {"video_id": "v_test_a", "person_id": "p_test_a", "exercise_id": "squat", "split": "test"},
    ]
    labels = [
        _label("l_tr", "v_train_a", "p_train_a", fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}]),
        _label("l_val", "v_val_a", "p_val_a", quality="good", fault_verdicts=[{"fault_id": "heel_lift", "verdict": "no"}]),
        _label("l_te", "v_test_a", "p_test_a", status="gold", fault_verdicts=[{"fault_id": "qualitative_only", "verdict": "yes"}]),
    ]
    index_path = _write_index(tmp_path, videos, labels)

    rep_test = run_eval_only_bundle(
        bundle_dir, index_path, rubrics_dir=rubrics_dir, out_dir=tmp_path / "ev_test", split="test"
    )
    assert "fault_supervision_warning" in rep_test
    assert "needs_work_with_yes" in rep_test["fault_supervision_warning"]
    on_disk = json.loads((tmp_path / "ev_test" / "eval_report.json").read_text(encoding="utf-8"))
    assert on_disk["fault_supervision_warning"] == rep_test["fault_supervision_warning"]

    rep_val = run_eval_only_bundle(
        bundle_dir, index_path, rubrics_dir=rubrics_dir, out_dir=tmp_path / "ev_val", split="val"
    )
    assert "fault_supervision_warning" not in rep_val


# ---------------------------------------------------------------------------
# Task 2: fit_candidate + Protocol P3 full-train refit
# ---------------------------------------------------------------------------


def test_fit_candidate_trains_fresh_movement_encoder_deterministically() -> None:
    samples = [_synthetic_window_sample("p1", "train", f"v{i}", phase=i % 4) for i in range(4)]
    device = torch.device("cpu")

    m1 = fit_candidate("baseline_2_supervised_tcn", samples, samples, epochs=1, seed=123, device=device)
    m2 = fit_candidate("baseline_2_supervised_tcn", samples, samples, epochs=1, seed=123, device=device)
    assert isinstance(m1, MovementEncoder)
    assert next(m1.parameters()).device.type == "cpu"
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)

    jepa_enc = fit_candidate("candidate_3a_jepa_sigreg", samples, samples, epochs=1, seed=123, device=device)
    mae_enc = fit_candidate("candidate_3b_mae", samples, samples, epochs=1, seed=123, device=device)
    assert isinstance(jepa_enc, MovementEncoder)
    assert isinstance(mae_enc, MovementEncoder)
    for m in (jepa_enc, mae_enc):
        assert all(torch.isfinite(p).all() for p in m.parameters())

    with pytest.raises(ValueError):
        fit_candidate("not_a_real_model", samples, samples, epochs=1, seed=1, device=device)


class _FakeFitModel(torch.nn.Module):
    def __init__(self, tag: tuple[Any, ...], is_refit: bool) -> None:
        super().__init__()
        self._tag = tag
        self._is_refit = is_refit


def _install_fake_training(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Monkeypatches fit_candidate & scorers on train_and_eval for fast deterministic tests.

    - Selection quality (`val_combined_score`) is highest for `candidate_3a_jepa_sigreg`
      so it deterministically wins at budget 1.0 (even though its test score is lower).
    - The refit model (10th fit, marked `is_refit=True`) gets distinct locked-test metrics
      and terrible selection scores — verifying `val_*` stay pre-refit and `test_*`
      / per-exercise / per-tag come from the refit model.
    """
    calls: list[dict[str, Any]] = []
    models: list[_FakeFitModel] = []

    # model_kind -> pre-refit selection combined score at budget 1.0
    sel_scores = {
        "baseline_2_supervised_tcn": 0.80,
        "candidate_3a_jepa_sigreg": 0.90,
        "candidate_3b_mae": 0.70,
    }

    def fake_fit_candidate(
        model_kind: str,
        train_samples_for_supervised: list[dict[str, Any]],
        pretrain_samples_for_ssl: list[dict[str, Any]],
        epochs: int,
        seed: int,
        device: torch.device | None = None,
    ) -> MovementEncoder:
        # Distinguish budget 1.0 (full fit_pool slice) vs budget<1 refit check via tag index.
        idx = len(calls)
        is_refit = idx == 9  # 3 model kinds x 3 budgets = 9 selection calls
        tag = (model_kind, idx, is_refit)
        model = _FakeFitModel(tag, is_refit)
        calls.append(
            {
                "model_kind": model_kind,
                "train": list(train_samples_for_supervised),
                "pretrain": list(pretrain_samples_for_ssl),
                "epochs": epochs,
                "seed": seed,
                "model": model,
                "is_refit": is_refit,
            }
        )
        models.append(model)
        return model  # type: ignore[return-value]

    def fake_evaluate_encoder(model: MovementEncoder, loader: Any, device: torch.device | None = None) -> dict[str, float]:
        items = loader.dataset.samples
        is_selection = not (bool(items) and items[0].get("split") == "test")
        if is_selection:
            if model._is_refit:
                pa = 0.05
            else:
                kind, idx, _ = model._tag
                budget = 1.0 if idx < 3 else (0.5 if idx < 6 else 0.25)
                pa = sel_scores[kind] * budget
            return {
                "phase_accuracy": pa,
                "rep_count_mae": 0.1,
                "quality_f1": 0.0,
                "fault_f1": 0.0,
            }
        # Locked-test evaluation.
        if model._is_refit:
            return {
                "phase_accuracy": 0.61,
                "rep_count_mae": 0.22,
                "quality_f1": 0.71,
                "fault_f1": 0.81,
            }
        kind, idx, _ = model._tag
        # Give supervised_tcn higher TEST metrics than the winner to prove test isn't used to select.
        boost = 0.30 if kind == "baseline_2_supervised_tcn" else 0.0
        budget_offset = 0.0 if idx < 3 else (0.03 if idx < 6 else 0.06)
        return {
            "phase_accuracy": 0.31 + boost + budget_offset,
            "rep_count_mae": 0.12 + budget_offset,
            "quality_f1": 0.41 + boost + budget_offset,
            "fault_f1": 0.51 + boost + budget_offset,
        }

    def fake_per_exercise(model: MovementEncoder, test_samples: list[dict[str, Any]], device: torch.device | None = None) -> dict[str, Any]:
        pa = 0.61 if model._is_refit else 0.31
        return {"squat": {"samples": len(test_samples), "phase_accuracy": pa}}

    def fake_per_tag(model: MovementEncoder, test_samples: list[dict[str, Any]], device: torch.device | None = None) -> dict[str, Any]:
        pa = 0.61 if model._is_refit else 0.31
        return {"tag_a": {"labels": 1, "samples": len(test_samples), "phase_accuracy": pa, "quality_f1": 0.5, "fault_f1": 0.5}}

    monkeypatch.setattr(tae, "fit_candidate", fake_fit_candidate)
    monkeypatch.setattr(tae, "evaluate_encoder", fake_evaluate_encoder)
    monkeypatch.setattr(tae, "evaluate_encoder_per_exercise", fake_per_exercise)
    monkeypatch.setattr(tae, "evaluate_encoder_per_tag", fake_per_tag)
    return {"calls": calls, "models": models}


def test_select_and_refit_internal_holdout_refits_on_all_train_and_keeps_val_scores(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    # 5 train people -> 1 held out (~20%), 4 inner-fit; 1 test person.
    train_samples = [
        {**_synthetic_window_sample(f"p{i}", "train", f"v{i}", phase=k), "_is_selection": False}
        for i in range(5)
        for k in range(2)
    ]
    test_samples = [
        {**_synthetic_window_sample("test_p", "test", "v_test", phase=k), "_is_selection": False}
        for k in range(4)
    ]
    samples = train_samples + test_samples
    plan = determine_selection_split(samples, seed=42)
    assert plan["selected_on"] == "internal_train_holdout"
    holdout_people = set(plan["internal_holdout_person_ids"])
    fit_people = set(plan["fit_person_ids"])
    assert holdout_people and holdout_people.isdisjoint(fit_people)

    state = _install_fake_training(monkeypatch)
    train_all = [s for s in samples if s["split"] == "train"]
    out = select_and_refit(
        train_all, test_samples, plan, epochs=2, seed=42, device=torch.device("cpu")
    )
    cap = capsys.readouterr()

    assert out["best_name"] == "candidate_3a_jepa_sigreg"  # chosen by val_combined, not test!
    assert len(state["calls"]) == 10  # 9 selection fits + 1 refit
    # Selection fits only ever receive inner-fit people (never holdout people, never test people).
    for c in state["calls"][:9]:
        c_people = {s["person_id"] for s in c["train"]}
        p_people = {s["person_id"] for s in c["pretrain"]}
        assert c_people.issubset(fit_people)
        assert p_people == fit_people

    # Refit call trains fresh model of best_name on 100% of train_all for BOTH supervised & SSL pretrain.
    refit_call = state["calls"][9]
    assert refit_call["is_refit"] is True
    assert refit_call["model_kind"] == "candidate_3a_jepa_sigreg"
    assert refit_call["train"] == train_all
    assert refit_call["pretrain"] == train_all
    assert refit_call["epochs"] == 2 and refit_call["seed"] == 42
    assert {s["person_id"] for s in refit_call["train"]} == fit_people | holdout_people

    sel = out["selection"]
    assert sel["refit_on_full_train"] is True
    assert sel["refit_fit_samples"] == len(train_all)
    assert sel["refit_person_ids"] == sorted(fit_people | holdout_people)
    # Selection-stage metadata preserved.
    assert sel["fit_samples"] == len(plan["fit_samples"])
    assert sel["fit_person_ids"] == plan["fit_person_ids"]
    assert sel["internal_holdout_person_ids"] == plan["internal_holdout_person_ids"]
    assert sel["selection_person_ids"] == plan["selection_person_ids"]
    assert "Refitting selected candidate" in cap.out
    assert "val_* scores remain pre-refit holdout metrics" in cap.out

    # Exported model IS the refit model.
    assert out["best_model"] is refit_call["model"]

    # Selected row in results (model == best_name and label_budget == 1.0): what Rust promotion reads.
    rows_sel = [
        r for r in out["results"]
        if r.get("model") == out["best_name"] and r.get("label_budget") == 1.0
    ]
    assert len(rows_sel) == 1
    row = rows_sel[0]
    assert row["phase_accuracy"] == pytest.approx(0.61)
    assert row["rep_count_mae"] == pytest.approx(0.22)
    assert row["quality_f1"] == pytest.approx(0.71)
    assert row["fault_f1"] == pytest.approx(0.81)
    assert row["refit_on_full_train"] is True
    # val_combined_score is pre-refit selection score (0.90), NOT refit's 0.05 and NOT overwritten.
    assert row["val_phase_accuracy"] == pytest.approx(0.90)
    assert row["val_quality_f1"] == pytest.approx(0.0)
    assert row["val_fault_f1"] == pytest.approx(0.0)
    assert row["val_combined_score"] == pytest.approx(0.90)
    assert row["per_exercise"] == out["selected_per_exercise"]
    assert row["per_exercise"]["squat"]["phase_accuracy"] == pytest.approx(0.61)
    assert row["metrics_by_tag"] == out["selected_per_tag"]
    assert out["selected_per_tag"]["tag_a"]["phase_accuracy"] == pytest.approx(0.61)

    # Pre-refit test metrics captured before overwriting.
    pre = sel["pre_refit_test_metrics"]
    assert pre is not None
    # Pre-refit winner was budget 1.0 candidate_3a_jepa_sigreg -> test phase_accuracy 0.31.
    assert pre["phase_accuracy"] == pytest.approx(0.31)
    assert pre["quality_f1"] == pytest.approx(0.41)
    assert pre["fault_f1"] == pytest.approx(0.51)
    assert pre["combined_score"] == pytest.approx(0.31 + 0.41 + 0.51)

    # Non-selected budget 0.5/0.25 rows were NOT touched.
    other_budget_rows = [
        r for r in out["results"]
        if r.get("model") == out["best_name"] and r.get("label_budget") != 1.0
    ]
    assert len(other_budget_rows) == 2
    for r in other_budget_rows:
        assert "refit_on_full_train" not in r
        assert r["phase_accuracy"] != pytest.approx(0.61)


def test_select_and_refit_not_called_extra_when_selected_on_val(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    train_samples = [
        {**_synthetic_window_sample(f"p{i}", "train", f"v{i}", phase=k), "_is_selection": False}
        for i in range(3)
        for k in range(2)
    ]
    val_samples = [
        {**_synthetic_window_sample("vp", "val", "vv", phase=k), "_is_selection": True}
        for k in range(4)
    ]
    test_samples = [
        {**_synthetic_window_sample("tp", "test", "vt", phase=k), "_is_selection": False}
        for k in range(4)
    ]
    samples = train_samples + val_samples + test_samples
    plan = determine_selection_split(samples, seed=42)
    assert plan["selected_on"] == "val"

    state = _install_fake_training(monkeypatch)
    out = select_and_refit(
        train_samples, test_samples, plan, epochs=2, seed=42, device=torch.device("cpu")
    )
    cap = capsys.readouterr()

    # Only the 9 selection fits — NO extra refit call.
    assert len(state["calls"]) == 9
    assert all(not c["is_refit"] for c in state["calls"])
    # All selection fits on 'val' use train_all (budget-sliced prefix for supervised, full pool for pretrain).
    for idx, c in enumerate(state["calls"]):
        budget = 1.0 if idx < 3 else (0.5 if idx < 6 else 0.25)
        n_keep = min(len(train_samples), max(2, int(round(len(train_samples) * budget))))
        assert c["train"] == train_samples[:n_keep]
        assert c["pretrain"] == train_samples
        assert {s["person_id"] for s in c["train"]}.issubset({"p0", "p1", "p2"})

    sel = out["selection"]
    assert sel["refit_on_full_train"] is False
    assert sel["refit_fit_samples"] == len(train_samples)
    assert sel["refit_person_ids"] == ["p0", "p1", "p2"]
    assert sel["pre_refit_test_metrics"] is None
    assert "Refitting selected candidate" not in cap.out

    row = next(
        r for r in out["results"]
        if r.get("model") == out["best_name"] and r.get("label_budget") == 1.0
    )
    assert "refit_on_full_train" not in row
    assert row["phase_accuracy"] == pytest.approx(0.31)


def test_select_and_refit_single_person_single_clip_skips_refill_when_no_fit_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1 train person, 1 clip: carve_clip_holdout returns all clips for fit -> len(fit_pool) == len(train_all).
    train_samples = [
        _synthetic_window_sample("only_p", "train", "only_v", phase=k) for k in range(4)
    ]
    test_samples = [_synthetic_window_sample("tp", "test", "vt", phase=k) for k in range(4)]
    plan = determine_selection_split(train_samples + test_samples, seed=42)
    assert plan["selected_on"] == "single_train_person_no_holdout"

    state = _install_fake_training(monkeypatch)
    out = select_and_refit(train_samples, test_samples, plan, epochs=1, seed=42, device=torch.device("cpu"))
    assert len(state["calls"]) == 9
    assert out["selection"]["refit_on_full_train"] is False
    assert out["selection"]["refit_fit_samples"] == len(train_samples)


def test_main_internal_holdout_end_to_end_records_refit_and_guardrail(tmp_path: Path) -> None:
    videos = [
        {"video_id": f"v_train_{i}", "person_id": f"p_train_{i}", "exercise_id": "squat", "split": "train"}
        for i in range(5)
    ] + [
        {"video_id": "v_test_0", "person_id": "p_test_0", "exercise_id": "squat", "split": "test"}
    ]
    labels = [
        _label(
            f"l_tr_{i}",
            f"v_train_{i}",
            f"p_train_{i}",
            quality="needs_work" if i % 2 == 0 else "good",
            fault_verdicts=[{"fault_id": "shallow_depth", "verdict": "yes" if i % 2 == 0 else "no"}],
        )
        for i in range(5)
    ] + [
        _label(
            "l_te_0",
            "v_test_0",
            "p_test_0",
            status="gold",
            fault_verdicts=[{"fault_id": "heel_lift", "verdict": "yes"}],
        )
    ]
    index_path = _write_index(tmp_path, videos, labels)
    out_dir = tmp_path / "out"

    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "train_and_eval.py"),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_RUBRICS),
            "--epochs", "1",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"

    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["selected_on"] == "internal_train_holdout"
    gs = report["fault_supervision_guardrail"]
    assert gs["ok"] is True and gs["warnings"] == []
    assert set(gs["splits"]) >= {"train", "val", "test"}

    sel = report["selection"]
    assert sel["selected_on"] == "internal_train_holdout"
    assert sel["refit_on_full_train"] is True
    assert sel["refit_fit_samples"] == sel["train_samples"]
    assert sel["refit_person_ids"] == sorted({f"p_train_{i}" for i in range(5)})
    assert set(sel["internal_holdout_person_ids"]).issubset(set(sel["refit_person_ids"]))
    assert sel["fit_samples"] < sel["train_samples"]  # inner-fit count preserved
    assert sel["pre_refit_test_metrics"] is not None

    best_name = report["selected_model"]
    rows = [r for r in report["results"] if r.get("model") == best_name and r.get("label_budget") == 1.0]
    assert len(rows) == 1
    assert rows[0]["refit_on_full_train"] is True
    assert rows[0]["metrics_by_tag"] == report["selected_per_tag"]
    assert (out_dir / "best_encoder.pt").is_file()
    assert (out_dir / "references.json").is_file()
