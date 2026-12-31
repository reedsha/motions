"""ADR-038 v2 Slice 2 tests for training/train_and_eval.py `continue` strategy.

Covers:
- `continue` loads parent weights, warm-starts training from them (initial vs
  continued state), selects strictly on untouched `val`, and records
  `inherited_epochs`, `parent_run_ids`, `optimizer_resume: False`,
  `parent_comparisons`, and a Rust-compatible budget-1.0 `results` row
  (mirroring `parse_benchmark_summary` in motions-workbench routes.rs).
- `continue` rejects a 0-val dataset with
  `reason_code="validation_required_for_lineage"` and 0 test evals.
- `continue` rejects a val person overlapping the parent's train people with
  `reason_code="validation_required_for_lineage"`.
- `continue` rejects mismatched parent checkpoint shapes with
  `reason_code="incompatible_parent_models"`.
- `from_scratch` behavior unchanged (defaults + end-to-end report shape).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import bridge  # noqa: E402
import train_and_eval as tae  # noqa: E402
from models import MovementEncoder  # noqa: E402
from train_and_eval import build_parser, load_parent_continue_context  # noqa: E402

REPO_RUBRICS = REPO_ROOT / "rubrics"

# Tiny (but real) encoder dims: fast CPU training, distinct from defaults so a
# shape mismatch is detectable. Hidden 16 / embed 8 trains in milliseconds.
DIMS = {"num_joints": 17, "hidden_dim": 16, "embed_dim": 8}


def _stderr_json(text: str, reason_code: str) -> dict[str, Any]:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("reason_code") == reason_code:
                return obj
    raise AssertionError(f"No stderr JSON with reason_code={reason_code!r}:\n{text}")


def _write_index(
    tmp_path: Path,
    people: list[tuple[str, str, str]],
    *,
    name: str = "project_index.json",
) -> Path:
    """Builds an index from (video_id, person_id, split) triples."""
    fx = json.loads((REPO_ROOT / "fixtures" / "reps_golden.json").read_text(encoding="utf-8"))
    dot_path = tmp_path / "dots.json"
    dot_path.write_text(json.dumps(fx["table"]), encoding="utf-8")
    videos, labels = [], []
    for vid, pid, split in people:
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
                "person_id": pid,
                "exercise_id": "squat",
                "start_ms": 1500,
                "end_ms": 5500,
                "quality": "good",
                "status": "accepted" if split != "test" else "gold",
                "source": "human",
                "fault_verdicts": [],
                "fault_joints": [],
                "tags": ["alpha"],
            }
        )
    index_path = tmp_path / name
    index_path.write_text(
        json.dumps({"videos": videos, "labels": labels, "settings": {}}), encoding="utf-8"
    )
    return index_path


def _make_parent_run(
    tmp_path: Path,
    name: str = "run_parent",
    *,
    seed_value: int = 11,
    hidden_dim: int = DIMS["hidden_dim"],
    embed_dim: int = DIMS["embed_dim"],
    fit_people: tuple[str, ...] = ("p_train",),
    selected_model: str = "baseline_2_supervised_tcn",
    parent_epochs: int = 3,
    inherited_epochs: int = 4,
    with_report: bool = True,
    corrupt_shape_key: bool = False,
) -> Path:
    torch.manual_seed(seed_value)
    model = MovementEncoder(num_joints=DIMS["num_joints"], hidden_dim=hidden_dim, embed_dim=embed_dim)
    run_dir = tmp_path / name
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    if corrupt_shape_key:
        # A valid MovementEncoder state_dict with one tensor resized: strict
        # load must fail with incompatible_parent_models downstream.
        sd = dict(model.state_dict())
        key = "backbone.net.3.weight"
        sd[key] = torch.zeros(int(sd[key].shape[0]) + 2, *sd[key].shape[1:])
        torch.save(sd, artifacts / "best_encoder.pt")
    else:
        torch.save(model.state_dict(), artifacts / "best_encoder.pt")
    if with_report:
        report: dict[str, Any] = {
            "bridge_version": bridge.bridge_version(),
            "selected_model": selected_model,
            "epochs": parent_epochs,
            "inherited_epochs": inherited_epochs,
            "split_summary": {"unique_people": 3},
            "label_summary": {"used_for_training": 3},
            "selection": {
                "selected_on": "val",
                "fit_person_ids": list(fit_people),
                "refit_person_ids": list(fit_people),
                "train_person_ids": list(fit_people),
            },
            "results": [
                {
                    "model": selected_model,
                    "label_budget": 1.0,
                    "phase_accuracy": 0.5,
                    "rep_count_mae": 0.25,
                    "quality_f1": 0.6,
                    "fault_f1": 0.7,
                    "val_phase_accuracy": 0.55,
                    "val_quality_f1": 0.65,
                    "val_fault_f1": 0.75,
                    "val_combined_score": 1.95,
                }
            ],
        }
        (artifacts / "benchmark_report.json").write_text(json.dumps(report), encoding="utf-8")
    return run_dir


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TRAINING_DIR / "train_and_eval.py"), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def _assert_rust_compatible(report: dict[str, Any], selected_model: str) -> None:
    # Mirrors parse_benchmark_summary requirements in motions-workbench routes.rs.
    assert report["bridge_version"] == bridge.bridge_version()
    assert isinstance(report["split_summary"], dict)
    assert isinstance(report["split_summary"]["unique_people"], int)
    assert isinstance(report["label_summary"]["used_for_training"], int)
    row = next(
        (
            r
            for r in report["results"]
            if r.get("model") == selected_model and float(r.get("label_budget", 0)) == 1.0
        ),
        None,
    )
    assert row is not None, f"no budget-1.0 row for selected model {selected_model!r}"
    for key in ("phase_accuracy", "rep_count_mae", "quality_f1", "fault_f1"):
        assert isinstance(row[key], float), key
        assert np.isfinite(row[key])
    assert isinstance(row["val_combined_score"], float)


# --------------------------------------------------------------------------- #
# Parser defaults (clean defaults so existing callers/tests are unchanged)
# --------------------------------------------------------------------------- #


def test_parser_strategy_defaults_are_clean() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.strategy == "from_scratch"
    assert defaults.parent_run_dir is None
    assert defaults.parent_encoder is None
    assert defaults.line_id is None
    assert defaults.session_id is None

    args = parser.parse_args(
        [
            "--strategy", "continue",
            "--parent-run-dir", "/tmp/run_x",
            "--line-id", "line_0002",
            "--session-id", "session_0001",
        ]
    )
    assert args.strategy == "continue"
    assert args.parent_run_dir == Path("/tmp/run_x")
    assert args.line_id == "line_0002"
    assert args.session_id == "session_0001"

    with pytest.raises(SystemExit):
        parser.parse_args(["--strategy", "ensemble"])


# --------------------------------------------------------------------------- #
# load_parent_continue_context unit checks
# --------------------------------------------------------------------------- #


def test_load_parent_context_reads_lineage_and_people(tmp_path: Path) -> None:
    parent = _make_parent_run(tmp_path, fit_people=("p_train", "p_extra"))
    ctx = load_parent_continue_context(parent, None)
    assert ctx["parent_run_id"] == "run_parent"
    assert ctx["checkpoint_path"] == parent / "artifacts" / "best_encoder.pt"
    assert ctx["parent_selected_model"] == "baseline_2_supervised_tcn"
    assert ctx["parent_epochs"] == 3
    assert ctx["parent_inherited_epochs"] == 4
    assert ctx["inherited_epochs_total"] == 7
    assert ctx["parent_train_person_ids"] == ["p_extra", "p_train"]
    assert ctx["dims"]["hidden_dim"] == DIMS["hidden_dim"]
    assert ctx["dims"]["embed_dim"] == DIMS["embed_dim"]
    assert ctx["parent_val_metrics"]["combined_score"] == pytest.approx(1.95)
    assert ctx["parent_test_metrics"]["combined_score"] == pytest.approx(0.5 + 0.6 + 0.7)


def test_load_parent_context_missing_checkpoint_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    empty = tmp_path / "run_empty"
    (empty / "artifacts").mkdir(parents=True)
    with pytest.raises(SystemExit):
        load_parent_continue_context(empty, None)
    payload = _stderr_json(capsys.readouterr().err, "incompatible_parent_models")
    assert payload["details"]["parent_run_id"] == "run_empty"


# --------------------------------------------------------------------------- #
# continue happy path (CLI end-to-end)
# --------------------------------------------------------------------------- #


def test_continue_loads_parent_trains_from_it_and_selects_on_val(tmp_path: Path) -> None:
    people = [
        ("v_train", "p_train", "train"),
        ("v_val", "p_val", "val"),
        ("v_test", "p_test", "test"),
    ]
    index_path = _write_index(tmp_path, people)
    parent = _make_parent_run(tmp_path, fit_people=("p_train",))
    parent_sd_path = parent / "artifacts" / "best_encoder.pt"
    parent_sd = torch.load(parent_sd_path, map_location="cpu", weights_only=True)
    out_dir = tmp_path / "continue_out"

    proc = _run_cli(
        [
            "--strategy", "continue",
            "--parent-run-dir", str(parent),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_RUBRICS),
            "--epochs", "1",
            "--device", "cpu",
            "--line-id", "line_0002",
            "--session-id", "session_0001",
            "--seed", "7",
        ]
    )
    assert proc.returncode == 0, f"continue failed:\n{proc.stderr}\n{proc.stdout}"

    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["strategy"] == "continue"
    assert report["parent_run_ids"] == ["run_parent"]
    assert report["parent_run_id"] == "run_parent"
    assert report["inherited_epochs"] == 7  # 3 own + 4 inherited
    assert report["parent_epochs"] == 3
    assert report["parent_inherited_epochs"] == 4
    assert report["line_id"] == "line_0002"
    assert report["session_id"] == "session_0001"
    assert report["optimizer_resume"] is False
    assert report["weight_init_from_parent"] is True
    assert report["selected_on"] == "val"
    assert report["selection"]["selected_on"] == "val"
    assert report["selection"]["optimizer_resume"] is False
    assert report["selection"]["weight_init_from_parent"] is True
    assert report["selection"]["train_person_ids"] == ["p_train"]
    assert report["selection"]["fit_person_ids"] == ["p_train"]
    assert report["selection"]["selection_person_ids"] == ["p_val"]

    _assert_rust_compatible(report, report["selected_model"])
    assert (out_dir / "best_encoder.pt").is_file()
    assert (out_dir / "references.json").is_file()
    assert (out_dir / "parity_windows.json").is_file()

    # Proves warm start: the continued checkpoint initialized from parent
    # weights (initial == parent state) and training actually moved it.
    continued_sd = torch.load(out_dir / "best_encoder.pt", map_location="cpu", weights_only=True)
    assert set(continued_sd.keys()) == set(parent_sd.keys())
    moved = any(
        not torch.equal(continued_sd[k], parent_sd[k]) for k in parent_sd if continued_sd[k].is_floating_point()
    )
    assert moved, "continued model weights never moved from the parent initialization"

    # Parent comparison on identical current splits.
    assert len(report["parent_comparisons"]) == 1
    comp = report["parent_comparisons"][0]
    assert comp["parent_run_id"] == "run_parent"
    for split_key in ("val", "test"):
        assert set(comp[split_key]) >= {
            "phase_accuracy", "quality_f1", "fault_f1", "combined_score"
        }
        assert np.isfinite(comp[split_key]["combined_score"])


def test_continue_training_proves_initial_state_uses_parent(tmp_path: Path) -> None:
    """Direct unit proof: initial (pre-training) state == parent, continued != parent."""
    parent = _make_parent_run(tmp_path, fit_people=("p_train",))
    parent_sd = torch.load(
        parent / "artifacts" / "best_encoder.pt", map_location="cpu", weights_only=True
    )
    ctx = load_parent_continue_context(parent, None)

    # Build realistic samples through the real bridge pipeline.
    people = [
        ("v_train", "p_train", "train"),
        ("v_train2", "p_train2", "train"),
        ("v_val", "p_val", "val"),
        ("v_test", "p_test", "test"),
    ]
    index_path = _write_index(tmp_path, people, name="index2.json")
    samples, _ = tae.load_samples_with_summary(index_path, rubrics_dir=REPO_RUBRICS)
    train_samples = [s for s in samples if s["split"] == "train"]
    val_samples = [s for s in samples if s["split"] == "val"]
    test_samples = [s for s in samples if s["split"] == "test"]

    out = tae.run_continue_training(
        ctx=ctx,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        epochs=1,
        seed=3,
        device=torch.device("cpu"),
    )
    # Initial state used for warm start is exactly the parent checkpoint.
    initial = out["parent_initial_state"]
    assert set(initial.keys()) == set(parent_sd.keys())
    for key in parent_sd:
        assert torch.equal(initial[key], parent_sd[key]), key
    # Continued model started from parent and training moved the weights.
    final_sd = out["best_model"].state_dict()
    assert set(final_sd.keys()) == set(parent_sd.keys())
    moved = any(
        not torch.equal(final_sd[k], parent_sd[k])
        for k in parent_sd
        if parent_sd[k].is_floating_point()
    )
    assert moved
    assert out["selected_on"] == "val"
    assert out["selection"]["selected_on"] == "val"
    assert out["selection"]["optimizer_resume"] is False
    assert out["selection"]["weight_init_from_parent"] is True
    assert len(out["parent_comparisons"]) == 1
    row = next(r for r in out["results"] if float(r.get("label_budget", 0)) == 1.0)
    assert row["model"] == out["best_name"]
    for key in ("phase_accuracy", "rep_count_mae", "quality_f1", "fault_f1", "val_combined_score"):
        assert np.isfinite(row[key])


# --------------------------------------------------------------------------- #
# Untouched-val guardrail rejections (0 fits, 0 test evals)
# --------------------------------------------------------------------------- #


def test_continue_rejects_zero_val_with_zero_test_evals(tmp_path: Path) -> None:
    # No val split at all -> from_scratch would fall back to internal holdout,
    # but continue must fail closed BEFORE any fit / test evaluation.
    people = [("v_train", "p_train", "train"), ("v_test", "p_test", "test")]
    index_path = _write_index(tmp_path, people)
    parent = _make_parent_run(tmp_path, fit_people=("p_train",))
    out_dir = tmp_path / "no_val_out"

    proc = _run_cli(
        [
            "--strategy", "continue",
            "--parent-run-dir", str(parent),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_RUBRICS),
            "--epochs", "1",
            "--device", "cpu",
        ]
    )
    assert proc.returncode != 0
    payload = _stderr_json(proc.stderr, "validation_required_for_lineage")
    assert payload["details"]["overlapping_person_ids"] == []
    assert payload["details"]["test_evaluations_consumed"] == 0
    assert not (out_dir / "benchmark_report.json").exists()
    assert not (out_dir / "best_encoder.pt").exists()
    # No training/selection output was produced before the guardrail fired.
    assert "phase_acc=" not in proc.stdout


def test_continue_rejects_val_person_in_parent_train_people(tmp_path: Path) -> None:
    people = [
        ("v_train", "p_train", "train"),
        ("v_val", "p_val", "val"),
        ("v_test", "p_test", "test"),
    ]
    index_path = _write_index(tmp_path, people)
    # Parent trained on p_val too -> val is not untouched for this child.
    parent = _make_parent_run(tmp_path, fit_people=("p_train", "p_val"))
    out_dir = tmp_path / "leaky_out"

    proc = _run_cli(
        [
            "--strategy", "continue",
            "--parent-run-dir", str(parent),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_RUBRICS),
            "--epochs", "1",
            "--device", "cpu",
        ]
    )
    assert proc.returncode != 0
    payload = _stderr_json(proc.stderr, "validation_required_for_lineage")
    assert "p_val" in payload["details"]["overlapping_person_ids"]
    assert payload["details"]["test_evaluations_consumed"] == 0
    assert not (out_dir / "benchmark_report.json").exists()
    assert not (out_dir / "best_encoder.pt").exists()
    assert "phase_acc=" not in proc.stdout


# --------------------------------------------------------------------------- #
# Incompatible parent checkpoint rejection
# --------------------------------------------------------------------------- #


def test_continue_rejects_mismatched_checkpoint_shapes(tmp_path: Path) -> None:
    people = [
        ("v_train", "p_train", "train"),
        ("v_val", "p_val", "val"),
        ("v_test", "p_test", "test"),
    ]
    index_path = _write_index(tmp_path, people)
    parent = _make_parent_run(tmp_path, fit_people=("p_train",), corrupt_shape_key=True)
    out_dir = tmp_path / "bad_shape_out"

    proc = _run_cli(
        [
            "--strategy", "continue",
            "--parent-run-dir", str(parent),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_RUBRICS),
            "--epochs", "1",
            "--device", "cpu",
        ]
    )
    assert proc.returncode != 0
    payload = _stderr_json(proc.stderr, "incompatible_parent_models")
    assert payload["details"]["parent_run_id"] == "run_parent"
    assert not (out_dir / "benchmark_report.json").exists()


def test_continue_rejects_missing_checkpoint(tmp_path: Path) -> None:
    people = [
        ("v_train", "p_train", "train"),
        ("v_val", "p_val", "val"),
        ("v_test", "p_test", "test"),
    ]
    index_path = _write_index(tmp_path, people)
    parent = tmp_path / "run_missing"
    (parent / "artifacts").mkdir(parents=True)
    out_dir = tmp_path / "missing_out"

    proc = _run_cli(
        [
            "--strategy", "continue",
            "--parent-run-dir", str(parent),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_RUBRICS),
            "--epochs", "1",
            "--device", "cpu",
        ]
    )
    assert proc.returncode != 0
    payload = _stderr_json(proc.stderr, "incompatible_parent_models")
    assert payload["details"]["parent_run_id"] == "run_missing"
    assert not (out_dir / "benchmark_report.json").exists()


# --------------------------------------------------------------------------- #
# from_scratch behavior unchanged
# --------------------------------------------------------------------------- #


def test_from_scratch_behavior_unchanged(tmp_path: Path) -> None:
    # Classic 5-train-person internal-holdout setup used by the P3 refit tests:
    # without val, from_scratch still selects on internal_train_holdout and
    # refits on 100% of train (never `test`).
    people = [(f"v_train_{i}", f"p_train_{i}", "train") for i in range(5)] + [
        ("v_test", "p_test", "test")
    ]
    index_path = _write_index(tmp_path, people)
    out_dir = tmp_path / "scratch_out"

    proc = _run_cli(
        [
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--rubrics-dir", str(REPO_RUBRICS),
            "--epochs", "1",
            "--device", "cpu",
            "--line-id", "line_0001",
            "--session-id", "session_0001",
        ]
    )
    assert proc.returncode == 0, f"from_scratch failed:\n{proc.stderr}\n{proc.stdout}"

    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["strategy"] == "from_scratch"
    assert report["parent_run_ids"] == []
    assert report["inherited_epochs"] == 0
    assert report["line_id"] == "line_0001"
    assert report["session_id"] == "session_0001"
    assert report["selected_on"] == "internal_train_holdout"
    sel = report["selection"]
    assert sel["selected_on"] == "internal_train_holdout"
    assert sel["refit_on_full_train"] is True
    assert sel["refit_person_ids"] == sorted({f"p_train_{i}" for i in range(5)})
    # train_person_ids now recorded (union) while existing fields stay intact.
    assert sel["train_person_ids"] == sorted({f"p_train_{i}" for i in range(5)})
    assert sel["fit_person_ids"]
    assert set(sel["fit_person_ids"]).issubset(set(sel["train_person_ids"]))
    _assert_rust_compatible(report, report["selected_model"])
    assert (out_dir / "best_encoder.pt").is_file()
    assert (out_dir / "references.json").is_file()
    assert (out_dir / "parity_windows.json").is_file()
