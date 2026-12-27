"""PyTorch dataset wrapper enforcing person-level split hygiene via `motions_py`,
plus label-v2 status filtering, per-fault target mapping, and provenance summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

import bridge

# Matches `JOINT_FAULT_NAMES` in crates/motions-inference/src/judging.rs exactly.
JOINT_FAULT_NAMES = [
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
FAULT_INDEX = {name: i for i, name in enumerate(JOINT_FAULT_NAMES)}

TORSO_FAULT_JOINTS = [
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
]

# Maps starter rubric fault IDs (`rubrics/<exercise>.json`) onto core 12 joint targets.
RUBRIC_FAULT_TO_JOINTS: dict[str, list[str]] = {
    "shallow_depth": ["left_knee", "right_knee"],
    "knee_valgus": ["left_knee", "right_knee"],
    "knee_lr_asymmetry": ["left_knee", "right_knee"],
    "excessive_torso_lean": list(TORSO_FAULT_JOINTS),
    "rounded_back": list(TORSO_FAULT_JOINTS),
    "lumbar_hyperextension": list(TORSO_FAULT_JOINTS),
    "lumbar_sag": list(TORSO_FAULT_JOINTS),
    "heel_lift": ["left_ankle", "right_ankle"],
    "insufficient_hip_extension": ["left_hip", "right_hip"],
    "hip_lr_asymmetry": ["left_hip", "right_hip"],
    "pelvic_drop": ["left_hip", "right_hip"],
    "pelvis_rotation": ["left_hip", "right_hip"],
    "jerky_repetition": ["left_hip", "right_hip"],
    "insufficient_limb_extension": list(TORSO_FAULT_JOINTS),
    "jerky_limb_movement": list(TORSO_FAULT_JOINTS),
    "rushed_tempo": list(TORSO_FAULT_JOINTS),
    "neck_strain": ["left_shoulder", "right_shoulder"],
}

VALID_TRAIN_STATUSES = frozenset({"accepted", "gold"})
KNOWN_STATUSES = ("accepted", "proposed", "disputed", "gold")
DEFAULT_RUBRICS_DIR = Path(__file__).resolve().parent.parent / "rubrics"


def label_status(label: dict[str, Any]) -> str:
    """Normalized lifecycle status; legacy labels without `status` default to `accepted`."""
    raw = label.get("status")
    if raw is None or str(raw).strip() == "":
        return "accepted"
    return str(raw).strip().lower()


def label_source(label: dict[str, Any]) -> str:
    """Normalized provenance source; legacy labels default to `human` (Rust `LabelSource` default)."""
    raw = label.get("source")
    if raw is None or str(raw).strip() == "":
        return "human"
    return str(raw).strip().lower()


def label_quality(label: dict[str, Any]) -> str:
    """Returns `good` or `needs_work` from v1/v2 `quality` (or gold reference / fault fallback)."""
    q = label.get("quality")
    if q in ("good", "needs_work"):
        return q
    gold = label.get("gold_reference")
    if isinstance(gold, dict) and gold.get("overall") in ("good", "needs_work"):
        return str(gold["overall"])
    for sub in label.get("submissions") or []:
        if isinstance(sub, dict) and sub.get("overall") in ("good", "needs_work"):
            return str(sub["overall"])
    has_yes_fault = any(
        isinstance(fv, dict) and str(fv.get("verdict", "")).lower() == "yes"
        for fv in (label.get("fault_verdicts") or [])
    )
    return "needs_work" if has_yes_fault else "good"


def _load_rubric_fault_flags(
    rubrics_dir: Path | None, exercise_id: str | None
) -> dict[str, bool]:
    """Reads `auto_label_enabled` per fault ID from `rubrics/<exercise_id>.json` (empty if absent)."""
    if not exercise_id:
        return {}
    base = Path(rubrics_dir) if rubrics_dir is not None else DEFAULT_RUBRICS_DIR
    path = base / f"{exercise_id}.json"
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    flags: dict[str, bool] = {}
    for fault in (data or {}).get("faults") or []:
        if isinstance(fault, dict) and fault.get("id"):
            flags[str(fault["id"])] = bool(fault.get("auto_label_enabled", True))
    return flags


def _map_fault_token(token: str) -> set[str]:
    if token == "torso":
        return set(TORSO_FAULT_JOINTS)
    if token in FAULT_INDEX:
        return {token}
    mapped = RUBRIC_FAULT_TO_JOINTS.get(token)
    return set(mapped) if mapped else set()


def label_fault_joints(
    label: dict[str, Any],
    exercise_id: str | None = None,
    rubrics_dir: Path | None = None,
    _flags_cache: dict[str, dict[str, bool]] | None = None,
) -> list[str]:
    """Maps legacy `fault_joints` and v2 `fault_verdicts` (`verdict == "yes"`) onto `JOINT_FAULT_NAMES`.

    For `source == "agent"` labels (except `status == "gold"`), any rubric fault marked
    `auto_label_enabled: false` in `rubrics/<exercise>.json` is excluded. Direct joint names
    (`left_knee`, ...) and `"torso"` in `fault_joints` are always honored.
    Returns target joint names in canonical `JOINT_FAULT_NAMES` order.
    """
    status = label_status(label)
    source = label_source(label)
    ex_id = exercise_id or label.get("exercise_id")
    if _flags_cache is not None and ex_id:
        key = str(ex_id)
        if key not in _flags_cache:
            _flags_cache[key] = _load_rubric_fault_flags(rubrics_dir, str(ex_id))
        flags = _flags_cache[key]
    else:
        flags = _load_rubric_fault_flags(rubrics_dir, str(ex_id) if ex_id else None)

    ignore_disabled = source == "agent" and status != "gold"

    def is_enabled(fault_id: str) -> bool:
        return not (ignore_disabled and flags.get(fault_id) is False)

    collected: set[str] = set()
    verdicts = label.get("fault_verdicts") or []
    if not verdicts:
        gold = label.get("gold_reference")
        if isinstance(gold, dict) and isinstance(gold.get("fault_verdicts"), list):
            verdicts = gold["fault_verdicts"]

    explicit_verdicts: dict[str, str] = {}
    for fv in verdicts:
        if not isinstance(fv, dict):
            continue
        fid = str(fv.get("fault_id") or "").strip()
        if not fid:
            continue
        verdict = str(fv.get("verdict") or "").strip().lower()
        explicit_verdicts[fid] = verdict
        if verdict == "yes" and is_enabled(fid):
            collected.update(_map_fault_token(fid))

    for raw_joint in label.get("fault_joints") or []:
        token = str(raw_joint or "").strip()
        if not token:
            continue
        # An explicit non-yes verdict in fault_verdicts overrides a mirrored legacy entry.
        if token in explicit_verdicts and explicit_verdicts[token] != "yes":
            continue
        if not is_enabled(token):
            continue
        collected.update(_map_fault_token(token))

    return [name for name in JOINT_FAULT_NAMES if name in collected]


def encode_fault_vector(fault_joints: list[str]) -> list[float]:
    """Encodes joint names / `torso` / rubric fault IDs into the 12-dim multi-hot target."""
    vec = [0.0] * len(JOINT_FAULT_NAMES)
    for joint in fault_joints or []:
        for name in _map_fault_token(str(joint)):
            vec[FAULT_INDEX[name]] = 1.0
    return vec


def filter_and_summarize_labels(
    labels: list[dict],
    videos_by_id: dict,
    rubrics_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    """Filters labels for training and summarizes label provenance.

    Rules:
    - Keeps only `accepted` and `gold` labels (`status` defaults to `accepted` when missing).
      `proposed` and `disputed` labels are skipped and counted.
    - Test-split gold preference: when test videos (split == `test`) have at least one `gold`
      label, test labels are restricted to `gold` only (non-gold `accepted` test labels dropped).
      Otherwise test falls back to `accepted` labels and `test_split_used_gold_only` is `False`.
    - Returned label dicts are shallow copies with `status` normalized (`setdefault`).

    Summary fields:
    - `total_in_index`: number of input labels.
    - `used_for_training`: number of returned labels after filtering.
    - `skipped_proposed`, `skipped_disputed`: counts skipped by lifecycle status.
    - `counts_by_status`: status counts across all input labels (sums to `total_in_index`).
    - `counts_by_source`, `models_used` (submission models), `rubric_versions`: provenance of
      the returned labels used for training.
    - `test_split_used_gold_only`: whether test labels were restricted to gold-only.
    """
    labels = list(labels or [])
    videos_by_id = videos_by_id or {}

    total_in_index = len(labels)
    counts_by_status: dict[str, int] = {s: 0 for s in KNOWN_STATUSES}
    skipped_proposed = 0
    skipped_disputed = 0

    status_kept: list[tuple[dict, str]] = []
    for label in labels:
        if not isinstance(label, dict):
            continue
        status = label_status(label)
        counts_by_status[status] = counts_by_status.get(status, 0) + 1
        if status == "proposed":
            skipped_proposed += 1
        elif status == "disputed":
            skipped_disputed += 1

        if status not in VALID_TRAIN_STATUSES:
            continue

        vid_id = label.get("video_id")
        video = videos_by_id.get(vid_id) or {}
        split = str(video.get("split") or label.get("split") or "train").strip().lower()
        item = dict(label)
        item.setdefault("status", status)
        status_kept.append((item, split))

    test_split_used_gold_only = any(
        item["status"] == "gold" for item, split in status_kept if split == "test"
    )

    kept: list[dict] = []
    for item, split in status_kept:
        if split == "test" and test_split_used_gold_only and item["status"] != "gold":
            continue
        kept.append(item)

    counts_by_source: dict[str, int] = {}
    models_used: set[str] = set()
    rubric_versions: set[str] = set()
    for item in kept:
        src = label_source(item)
        counts_by_source[src] = counts_by_source.get(src, 0) + 1
        top_model = item.get("model")
        if isinstance(top_model, str) and top_model.strip():
            models_used.add(top_model.strip())
        for sub in item.get("submissions") or []:
            if isinstance(sub, dict):
                m = sub.get("model")
                if isinstance(m, str) and m.strip():
                    models_used.add(m.strip())
        rv = item.get("rubric_version")
        if isinstance(rv, str) and rv.strip():
            rubric_versions.add(rv.strip())

    summary = {
        "total_in_index": total_in_index,
        "used_for_training": len(kept),
        "skipped_proposed": skipped_proposed,
        "skipped_disputed": skipped_disputed,
        "counts_by_status": {k: counts_by_status[k] for k in sorted(counts_by_status)},
        "counts_by_source": {k: counts_by_source[k] for k in sorted(counts_by_source)},
        "models_used": sorted(models_used),
        "rubric_versions": sorted(rubric_versions),
        "test_split_used_gold_only": bool(test_split_used_gold_only),
    }
    return kept, summary


class WindowDataset(Dataset):
    """Stores pre-bridged `BridgeWindow` samples produced by compiled Rust `motions_py`."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples
        self.coords = torch.tensor(
            np.asarray([s["window"]["coords"] for s in samples], dtype=np.float32)
        )
        self.visibility = torch.tensor(
            np.asarray([s["window"]["visibility"] for s in samples], dtype=np.float32)
        )
        self.torso_angle = torch.tensor(
            np.asarray([s["window"]["torso_angle_rad"] for s in samples], dtype=np.float32)
        )
        self.phase = torch.tensor([int(s["phase"]) for s in samples], dtype=torch.long)
        self.quality = torch.tensor(
            [float(s["quality_good"]) for s in samples], dtype=torch.float32
        )
        self.fault = torch.tensor(
            np.asarray([s["fault"] for s in samples], dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "coords": self.coords[idx],
            "visibility": self.visibility[idx],
            "torso_angle": self.torso_angle[idx],
            "phase": self.phase[idx],
            "quality": self.quality[idx],
            "fault": self.fault[idx],
        }


def verify_no_person_leakage(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Deduplicates recordings and runs compiled Rust split validation (hard error on leak)."""
    seen: dict[str, dict[str, Any]] = {}
    for s in samples:
        vid = s["video_id"]
        if vid not in seen:
            seen[vid] = {
                "video_id": vid,
                "person_id": s["person_id"],
                "exercise_id": s["exercise_id"],
                "split": s["split"],
            }
    return bridge.validate_person_splits(list(seen.values()))
