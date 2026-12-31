"""ADR-035 Slice 3 tests (training/ only):

- Samples carry a merged `"tags"` list: sorted unique union of
  `label["tags"]` and the parent video's `video["tags"]`
  (lowercased/trimmed), attached by `load_samples_with_summary`.
- Locked-test `metrics_by_tag` (via `evaluate_encoder_per_tag`, alias
  `compute_metrics_by_tag`) scores each tag group with the exact masked
  `evaluate_encoder`, reporting accurate `phase_accuracy`, `quality_f1`,
  masked `fault_f1`, and distinct `labels` / `samples` counts — while
  respecting the gold/test label preference applied upstream to
  `test_samples` (dropped non-gold test labels never appear in a slice).
- `main()` attaches `metrics_by_tag` to the selected contender row in
  `results[]` and emits the same dict as top-level `selected_per_tag`
  in `benchmark_report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

from dataset import merged_sample_tags, normalize_tags  # noqa: E402
from train_and_eval import (  # noqa: E402
    attach_selected_metrics_by_tag,
    compute_metrics_by_tag,
    evaluate_encoder_per_tag,
    load_samples_with_summary,
)


class _ConstantModel(torch.nn.Module):
    """Deterministic stub: phase pred 0, quality pred 1, fault preds joints 0/1."""

    def forward(self, coords, vis, torso):
        b = coords.shape[0]
        fault_logits = torch.full((b, 12), -10.0, dtype=torch.float32)
        fault_logits[:, 0] = 10.0
        fault_logits[:, 1] = 10.0
        return (
            torch.zeros(b, 64),
            torch.zeros(b, 4),
            torch.full((b, 1), 10.0),
            fault_logits,
        )


def _sample(label_id, tags, phase, quality_good, fault_on, fault_mask=None):
    fault = [0.0] * 12
    for idx in fault_on:
        fault[idx] = 1.0
    return {
        "video_id": f"v_{label_id}",
        "person_id": "p_test",
        "exercise_id": "squat",
        "split": "test",
        "label_id": label_id,
        "tags": tags,
        "phase": phase,
        "quality_good": quality_good,
        "fault": fault,
        "fault_mask": fault_mask if fault_mask is not None else [1.0] * 12,
        "window": {
            "coords": [[[0.0, 0.0]] * 17 for _ in range(60)],
            "visibility": [[1.0] * 17 for _ in range(60)],
            "torso_angle_rad": [0.0] * 60,
        },
    }


def test_normalize_and_merged_tags_lowercase_trim_and_dedup() -> None:
    assert normalize_tags([" B ", "a", "A", "", "  "]) == ["a", "b"]
    assert normalize_tags(None) == []
    assert normalize_tags(" Solo ") == ["solo"]
    label = {"tags": ["Label:Train", "shared", " video_train "]}
    video = {"tags": [" Video:Train ", "SHARED"]}
    assert merged_sample_tags(label, video) == [
        "label:train",
        "shared",
        "video:train",
        "video_train",
    ]
    assert merged_sample_tags({}, {}) == []
    assert merged_sample_tags({"tags": ["x"]}, None) == ["x"]


def test_evaluate_encoder_per_tag_masked_metrics_and_counts() -> None:
    # Alpha group: a1..a4 (labels L-alpha-1 x2 windows, L-alpha-2 x2 windows).
    #   phase preds all 0 vs [0, 0, 1, 1]            -> accuracy 0.5
    #   quality preds all 1 vs [1, 0, 1, 0]          -> TP2 FP2 -> F1 2/3
    #   fault preds joints {0,1}; masked totals:
    #     a1 fault{0} mask all      -> TP1 FP1
    #     a2 fault{}  mask all      -> FP2
    #     a3 fault{0,1} mask all    -> TP2
    #     a4 fault{1} mask joint0=0 -> TP1 (joint0 FP ignored by the mask)
    #   => TP4 FP3 FN0 -> masked F1 8/11 (unmasked would be 8/12).
    # Beta group overlaps a1 (a1 carries both tags) plus b1, b2:
    #   phase [0,0,0] -> 1.0; quality all 1 -> F1 1.0;
    #   fault: b1/b2 fault{0,1} mask {0,1} -> TP2 each; a1 -> TP1 FP1
    #   => TP5 FP1 FN0 -> F1 10/11. Labels {L-alpha-1, L-beta-1} = 2, samples 3.
    samples = [
        _sample("L-alpha-1", [" Alpha ", "BETA"], 0, 1, [0]),
        _sample("L-alpha-1", ["alpha"], 0, 0, []),
        _sample("L-alpha-2", ["alpha"], 1, 1, [0, 1]),
        _sample("L-alpha-2", ["alpha"], 1, 0, [1], fault_mask=[0.0, 1.0] + [1.0] * 10),
        _sample("L-beta-1", ["beta"], 0, 1, [0, 1], fault_mask=[1.0, 1.0] + [0.0] * 10),
        _sample("L-beta-1", ["beta"], 0, 1, [0, 1], fault_mask=[1.0, 1.0] + [0.0] * 10),
        _sample("L-none", [], 0, 1, [0, 1]),  # untagged: must not form a "" group
    ]

    by_tag = evaluate_encoder_per_tag(_ConstantModel(), samples)

    assert list(by_tag) == ["alpha", "beta"]
    for entry in by_tag.values():
        assert set(entry) == {
            "labels",
            "samples",
            "phase_accuracy",
            "quality_f1",
            "fault_f1",
        }
    alpha = by_tag["alpha"]
    assert alpha["labels"] == 2
    assert alpha["samples"] == 4
    assert alpha["phase_accuracy"] == pytest.approx(0.5)
    assert alpha["quality_f1"] == pytest.approx(2 / 3)
    assert alpha["fault_f1"] == pytest.approx(8 / 11)

    beta = by_tag["beta"]
    assert beta["labels"] == 2
    assert beta["samples"] == 3
    assert beta["phase_accuracy"] == pytest.approx(1.0)
    assert beta["quality_f1"] == pytest.approx(1.0)
    assert beta["fault_f1"] == pytest.approx(10 / 11)

    # The alias computes the identical slicing.
    assert compute_metrics_by_tag(_ConstantModel(), samples) == by_tag


def test_per_tag_label_count_falls_back_to_four_windows_per_label() -> None:
    # Samples without any label_id (hand-built fixtures): labels follow the
    # load_samples expansion invariant of 4 phase windows per label.
    samples = [
        {**_sample(None, ["gamma"], 0, 1, []), "label_id": None} for _ in range(8)
    ]
    by_tag = evaluate_encoder_per_tag(_ConstantModel(), samples)
    assert by_tag["gamma"]["labels"] == 2
    assert by_tag["gamma"]["samples"] == 8


def _label(label_id, video_id, **extra):
    base = {
        "label_id": label_id,
        "video_id": video_id,
        "person_id": f"person_{video_id}",
        "exercise_id": "squat",
        "start_ms": 1500,
        "end_ms": 5500,
        "quality": "good",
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


def _write_tagged_index(tmp_path: Path) -> Path:
    fx = json.loads((REPO_ROOT / "fixtures" / "reps_golden.json").read_text(encoding="utf-8"))
    dot_path = tmp_path / "dots.json"
    dot_path.write_text(json.dumps(fx["table"]), encoding="utf-8")

    videos = [
        {
            "video_id": "v_train",
            "person_id": "person_train",
            "exercise_id": "squat",
            "split": "train",
            "is_reference": False,
            "dot_table_path": str(dot_path),
            "tags": [" Video:Train ", "SHARED"],
        },
        {
            "video_id": "v_test_gold",
            "person_id": "person_test_gold",
            "exercise_id": "squat",
            "split": "test",
            "is_reference": False,
            "dot_table_path": str(dot_path),
            "tags": ["video_test", " GOLD_ONLY_VIDEO "],
        },
        {
            "video_id": "v_test_acc",
            "person_id": "person_test_acc",
            "exercise_id": "squat",
            "split": "test",
            "is_reference": False,
            "dot_table_path": str(dot_path),
            "tags": ["acc_only_video"],
        },
    ]
    labels = [
        _label(
            "train_label",
            "v_train",
            tags=["Label:Train", "shared", " video_train "],
        ),
        _label(
            "test_gold_label",
            "v_test_gold",
            status="gold",
            source="dataset_expert",
            fault_verdicts=[{"fault_id": "knee_valgus", "verdict": "yes"}],
            tags=["gold_tag", "Shared"],
        ),
        # Non-gold test label: dropped by the gold/test preference because a
        # gold test label exists, so its tags must never reach a test slice.
        _label(
            "test_acc_label",
            "v_test_acc",
            source="agent",
            tags=["acc_tag"],
        ),
    ]
    index_path = tmp_path / "project_index.json"
    index_path.write_text(
        json.dumps({"videos": videos, "labels": labels, "settings": {}}), encoding="utf-8"
    )
    return index_path


def test_load_samples_merges_label_and_video_tags_and_gold_preference(tmp_path: Path) -> None:
    index_path = _write_tagged_index(tmp_path)
    samples, summary = load_samples_with_summary(
        index_path, rubrics_dir=REPO_ROOT / "rubrics"
    )
    assert summary["test_split_used_gold_only"] is True

    train_samples = [s for s in samples if s["split"] == "train"]
    test_samples = [s for s in samples if s["split"] == "test"]
    assert len(train_samples) == 4  # 1 label x 4 phase windows
    assert len(test_samples) == 4  # gold label only; accepted test label dropped

    # Train sample tags = sorted unique union of label tags + video tags.
    expected_train_tags = ["label:train", "shared", "video:train", "video_train"]
    for s in train_samples:
        assert s["tags"] == expected_train_tags
        assert s["label_id"] == "train_label"

    expected_test_tags = ["gold_only_video", "gold_tag", "shared", "video_test"]
    for s in test_samples:
        assert s["tags"] == expected_test_tags
        assert s["label_id"] == "test_gold_label"

    for s in samples:
        assert "acc_tag" not in s["tags"]
        assert "acc_only_video" not in s["tags"]

    # Per-tag slicing over the (already gold-filtered) test samples: slices
    # contain only gold-test tags, with 1 label / 4 windows each.
    by_tag = evaluate_encoder_per_tag(_ConstantModel(), test_samples)
    assert set(by_tag) == set(expected_test_tags)
    for entry in by_tag.values():
        assert entry["labels"] == 1
        assert entry["samples"] == 4
        # Stub predicts phase 0 / quality 1; windows are phases 0..3, quality good.
        assert entry["phase_accuracy"] == pytest.approx(0.25)
        assert entry["quality_f1"] == pytest.approx(1.0)
        # Gold faults are knee joints (never predicted) with a full mask:
        # shoulder FPs + knee FNs only, so masked fault F1 is exactly 0.
        assert entry["fault_f1"] == pytest.approx(0.0)


def test_attach_selected_metrics_by_tag_only_on_selected_budget_row() -> None:
    results = [
        {"model": "baseline_1_rust_angle_rules", "label_budget": 0.0},
        {"model": "candidate_3b_mae", "label_budget": 0.5},
        {"model": "candidate_3b_mae", "label_budget": 1.0},
        {"model": "candidate_3a_jepa_sigreg", "label_budget": 1.0},
    ]
    metrics = {"gold_tag": {"labels": 1, "samples": 4}}

    returned = attach_selected_metrics_by_tag(results, "candidate_3b_mae", metrics)

    assert returned == metrics
    assert results[2]["metrics_by_tag"] == metrics
    for row in (results[0], results[1], results[3]):
        assert "metrics_by_tag" not in row


def test_main_emits_selected_per_tag_and_selected_row_metrics_by_tag(tmp_path: Path) -> None:
    index_path = _write_tagged_index(tmp_path)
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "train_and_eval.py"),
            "--index-path", str(index_path),
            "--out-dir", str(out_dir),
            "--epochs", "1",
            "--device", "cpu",
            "--rubrics-dir", str(REPO_ROOT / "rubrics"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"train_and_eval failed: {proc.stderr}\n{proc.stdout}"

    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["selected_per_tag"]
    assert set(report["selected_per_tag"]) == {
        "gold_only_video",
        "gold_tag",
        "shared",
        "video_test",
    }
    for entry in report["selected_per_tag"].values():
        assert set(entry) == {
            "labels",
            "samples",
            "phase_accuracy",
            "quality_f1",
            "fault_f1",
        }
        assert entry["labels"] == 1
        assert entry["samples"] == 4
        for key in ("phase_accuracy", "quality_f1", "fault_f1"):
            assert 0.0 <= entry[key] <= 1.0

    selected_rows = [
        r
        for r in report["results"]
        if r.get("model") == report["selected_model"] and r.get("label_budget") == 1.0
    ]
    assert len(selected_rows) == 1
    assert selected_rows[0]["metrics_by_tag"] == report["selected_per_tag"]

    # No other contender row carries per-tag metrics.
    rows_with_tag_metrics = [r for r in report["results"] if "metrics_by_tag" in r]
    assert rows_with_tag_metrics == selected_rows
