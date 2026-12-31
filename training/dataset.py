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


def normalize_tags(raw_tags: Any) -> list[str]:
    """Normalizes tags to sorted unique trimmed lowercase strings (empty entries dropped)."""
    if raw_tags is None:
        return []
    if isinstance(raw_tags, str):
        raw_tags = [raw_tags]
    if not isinstance(raw_tags, (list, tuple, set, frozenset)):
        return []
    normalized = {str(tag).strip().lower() for tag in raw_tags if tag is not None}
    normalized.discard("")
    return sorted(normalized)


def merged_sample_tags(
    label: dict[str, Any] | None, video: dict[str, Any] | None = None
) -> list[str]:
    """Returns the sorted unique union of `label["tags"]` and the parent video's `video["tags"]`."""
    label_tags = label.get("tags", []) if isinstance(label, dict) else []
    video_tags = video.get("tags", []) if isinstance(video, dict) else []
    return sorted(set(normalize_tags(label_tags)) | set(normalize_tags(video_tags)))


# Aliases under the other natural names for the same tag-union helper.
merge_sample_tags = merged_sample_tags
sample_tags = merged_sample_tags


def _label_submission_counts(submissions: Any) -> tuple[int, int]:
    """Returns `(model_count, prompt_count)`: distinct model / prompt_version counts in `submissions`."""
    subs = submissions if isinstance(submissions, list) else []
    model_count = len({s.get("model") for s in subs if isinstance(s, dict) and s.get("model")})
    prompt_count = len(
        {s.get("prompt_version") for s in subs if isinstance(s, dict) and s.get("prompt_version")}
    )
    return model_count, prompt_count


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


def _safe_exercise_slug(exercise_id: str) -> bool:
    return bool(exercise_id) and all(c.isalnum() or c in "-_" for c in exercise_id)


def _load_rubric_fault_targets(
    rubrics_dir: Path | None, exercise_id: str | None
) -> dict[str, list[str] | None]:
    """Reads per-fault `target_joints` from `rubrics/<exercise_id>.json`.

    Returns `dict[fault_id, list[str] | None]`:
    - `list[str]` when `target_joints` is explicitly present (may be empty = intentional no-joint target).
    - `None` when `target_joints` is omitted (legacy file → fall back to `RUBRIC_FAULT_TO_JOINTS`).
    """
    if not exercise_id or not _safe_exercise_slug(str(exercise_id)):
        return {}
    base = Path(rubrics_dir) if rubrics_dir is not None else DEFAULT_RUBRICS_DIR
    path = base / f"{exercise_id}.json"
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    targets: dict[str, list[str] | None] = {}
    for fault in (data or {}).get("faults") or []:
        if not isinstance(fault, dict) or not fault.get("id"):
            continue
        if "target_joints" in fault and isinstance(fault.get("target_joints"), list):
            targets[str(fault["id"])] = [str(j) for j in fault["target_joints"]]
        else:
            targets[str(fault["id"])] = None
    return targets


def _fault_target_joints(
    token: str, targets: dict[str, list[str] | None]
) -> tuple[set[str], bool]:
    """Maps one token to `(joint_set, is_declared_or_known)`."""
    if token == "torso":
        return set(TORSO_FAULT_JOINTS), True
    if token in FAULT_INDEX:
        return {token}, True
    if token in targets and targets[token] is not None:
        raw = targets[token] or []
        return {j for j in raw if j in FAULT_INDEX}, True
    mapped = RUBRIC_FAULT_TO_JOINTS.get(token)
    return (set(mapped) if mapped else set()), mapped is not None


def _map_fault_token(token: str, targets: dict[str, list[str] | None] | None = None) -> set[str]:
    if targets is not None:
        joints, _ = _fault_target_joints(token, targets)
        return joints
    if token == "torso":
        return set(TORSO_FAULT_JOINTS)
    if token in FAULT_INDEX:
        return {token}
    mapped = RUBRIC_FAULT_TO_JOINTS.get(token)
    return set(mapped) if mapped else set()


def _rubric_targets_cached(
    exercise_id: str | None,
    rubrics_dir: Path | None,
    cache: dict[tuple[str, str], dict[str, list[str] | None]] | None,
) -> dict[str, list[str] | None]:
    base_key = str(Path(rubrics_dir) if rubrics_dir is not None else DEFAULT_RUBRICS_DIR)
    ex_key = str(exercise_id or "")
    if cache is not None and (base_key, ex_key) in cache:
        return cache[(base_key, ex_key)]
    targets = _load_rubric_fault_targets(rubrics_dir, exercise_id)
    if cache is not None:
        cache[(base_key, ex_key)] = targets
    return targets


def _explicit_verdicts_for_label(label: dict[str, Any]) -> dict[str, str]:
    verdicts = label.get("fault_verdicts") or []
    if not verdicts:
        gold = label.get("gold_reference")
        if isinstance(gold, dict) and isinstance(gold.get("fault_verdicts"), list):
            verdicts = gold["fault_verdicts"]
    out: dict[str, str] = {}
    for fv in verdicts:
        if isinstance(fv, dict):
            fid = str(fv.get("fault_id") or "").strip()
            if fid:
                out[fid] = str(fv.get("verdict") or "").strip().lower()
    return out


def label_fault_joints(
    label: dict[str, Any],
    exercise_id: str | None = None,
    rubrics_dir: Path | None = None,
    _flags_cache: dict[str, dict[str, bool]] | None = None,
    _targets_cache: dict[tuple[str, str], dict[str, list[str] | None]] | None = None,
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

    targets = _rubric_targets_cached(ex_id, rubrics_dir, _targets_cache)
    ignore_disabled = source == "agent" and status != "gold"

    def is_enabled(fault_id: str) -> bool:
        return not (ignore_disabled and flags.get(fault_id) is False)

    collected: set[str] = set()
    explicit_verdicts = _explicit_verdicts_for_label(label)
    for fid, verdict in explicit_verdicts.items():
        if verdict == "yes" and is_enabled(fid):
            collected.update(_map_fault_token(fid, targets))

    for raw_joint in label.get("fault_joints") or []:
        token = str(raw_joint or "").strip()
        if not token:
            continue
        # An explicit non-yes verdict in fault_verdicts overrides a mirrored legacy entry.
        if token in explicit_verdicts and explicit_verdicts[token] != "yes":
            continue
        if not is_enabled(token):
            continue
        collected.update(_map_fault_token(token, targets))

    return [name for name in JOINT_FAULT_NAMES if name in collected]


def label_fault_supervision(
    label: dict[str, Any],
    exercise_id: str | None = None,
    rubrics_dir: Path | None = None,
    _flags_cache: dict[str, dict[str, bool]] | None = None,
    _targets_cache: dict[tuple[str, str], dict[str, list[str] | None]] | None = None,
) -> tuple[list[float], list[float]]:
    """Returns `(target12, mask12)` for masked multi-label fault supervision (ADR-034 A6).

    `target12` matches `encode_fault_vector(label_fault_joints(...))` for positive supervision.
    `mask12` marks joints that this label actually supervises:
    - `yes` and explicit `no` verdicts supervise their mapped `target_joints`.
    - `cant_tell` and unanswered or `auto_label_enabled: false` (for non-gold agent labels) faults
      leave their joints masked out — never treated as `no`.
    - Legacy `fault_joints` entries supervise their mapped joints.
    - `quality == "good"` supervises all 12 joints (all negative unless explicitly marked `yes`).
    - `needs_work` with no fault details supervises nothing (`mask` all 0) rather than teaching
      a "Needs Work" rep has zero joint faults.
    """
    ex_id = exercise_id or label.get("exercise_id")
    joints_pos = label_fault_joints(
        label,
        exercise_id=ex_id,
        rubrics_dir=rubrics_dir,
        _flags_cache=_flags_cache,
        _targets_cache=_targets_cache,
    )
    target = encode_fault_vector(joints_pos)
    mask = [0.0] * len(JOINT_FAULT_NAMES)

    status = label_status(label)
    source = label_source(label)
    if _flags_cache is not None and ex_id:
        flags = _flags_cache.get(str(ex_id)) or _load_rubric_fault_flags(rubrics_dir, str(ex_id))
    else:
        flags = _load_rubric_fault_flags(rubrics_dir, str(ex_id) if ex_id else None)
    targets = _rubric_targets_cached(ex_id, rubrics_dir, _targets_cache)
    ignore_disabled = source == "agent" and status != "gold"
    explicit_verdicts = _explicit_verdicts_for_label(label)

    for fid, verdict in explicit_verdicts.items():
        if ignore_disabled and flags.get(fid) is False:
            continue
        jset, _ = _fault_target_joints(fid, targets)
        if verdict in ("yes", "no"):
            for name in jset:
                mask[FAULT_INDEX[name]] = 1.0

    for raw_joint in label.get("fault_joints") or []:
        token = str(raw_joint or "").strip()
        if not token:
            continue
        if token in explicit_verdicts and explicit_verdicts[token] != "yes":
            continue
        if ignore_disabled and flags.get(token) is False:
            continue
        jset, _ = _fault_target_joints(token, targets)
        for name in jset:
            mask[FAULT_INDEX[name]] = 1.0

    if label_quality(label) == "good":
        mask = [1.0] * len(JOINT_FAULT_NAMES)

    return target, mask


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
    - `label_quality`: provenance aggregates over the returned labels — submission counts by
      distinct model diversity (`single_model_consensus_labels` / `multi_model_consensus_labels`),
      `direct_create_labels` (`rep_id` empty with no submissions), `per_fault` verdict distribution
      (view-excluded `cant_tell` with `not_applicable:` reason counted under `not_applicable`,
      not `cant_tell`), and `fault_yes_counts`.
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

    # Surface any `yes` fault IDs that cannot be mapped to joint targets (prevents silent dropout).
    unmapped_fault_ids: set[str] = set()
    flags_cache: dict[str, dict[str, bool]] = {}
    targets_cache: dict[tuple[str, str], dict[str, list[str] | None]] = {}
    mask_counts = {"full": 0, "partial": 0, "none": 0}
    for item in kept:
        ex_id = str(item.get("exercise_id") or "")
        status = label_status(item)
        src = label_source(item)
        if ex_id:
            if ex_id not in flags_cache:
                flags_cache[ex_id] = _load_rubric_fault_flags(rubrics_dir, ex_id)
            flags = flags_cache[ex_id]
        else:
            flags = {}
        ignore_disabled = src == "agent" and status != "gold"
        targets = _rubric_targets_cached(ex_id or None, rubrics_dir, targets_cache)
        for fid, verdict in _explicit_verdicts_for_label(item).items():
            if verdict != "yes" or (ignore_disabled and flags.get(fid) is False):
                continue
            jset, known = _fault_target_joints(fid, targets)
            raw_t = targets.get(fid)
            explicit_empty_bad = (
                isinstance(raw_t, list) and len(raw_t) > 0 and not jset
            )
            if not known or explicit_empty_bad:
                unmapped_fault_ids.add(fid)
        _, m = label_fault_supervision(
            item,
            exercise_id=ex_id or None,
            rubrics_dir=rubrics_dir,
            _flags_cache=flags_cache,
            _targets_cache=targets_cache,
        )
        s = sum(m)
        if s >= len(JOINT_FAULT_NAMES):
            mask_counts["full"] += 1
        elif s > 0:
            mask_counts["partial"] += 1
        else:
            mask_counts["none"] += 1

    # Protocol P1 `label_quality`: submission provenance + per-fault verdict distribution
    # over used labels only. Model diversity is derived from `submissions` (no schema churn);
    # a view-excluded fault stored as `cant_tell` + `not_applicable:` reason counts under
    # `not_applicable` (and `total`), keeping real `cant_tell` uncertainty separate.
    labels_with_submissions = 0
    labels_without_submissions = 0
    direct_create_labels = 0
    single_model_consensus_labels = 0
    multi_model_consensus_labels = 0
    per_fault: dict[str, dict[str, int]] = {}
    fault_yes_counts: dict[str, int] = {}
    for item in kept:
        submissions = item.get("submissions") or []
        if not isinstance(submissions, list):
            submissions = []
        if submissions:
            labels_with_submissions += 1
            model_count, _prompt_count = _label_submission_counts(submissions)
            if model_count == 1:
                single_model_consensus_labels += 1
            elif model_count >= 2:
                multi_model_consensus_labels += 1
        else:
            labels_without_submissions += 1
            if not str(item.get("rep_id") or "").strip():
                direct_create_labels += 1
        for fv in item.get("fault_verdicts") or []:
            if not isinstance(fv, dict):
                continue
            fid = str(fv.get("fault_id") or "").strip()
            if not fid:
                continue
            verdict = str(fv.get("verdict") or "").strip().lower()
            if verdict not in ("yes", "no", "cant_tell"):
                continue
            entry = per_fault.setdefault(
                fid, {"yes": 0, "no": 0, "cant_tell": 0, "not_applicable": 0, "total": 0}
            )
            entry["total"] += 1
            if verdict == "yes":
                entry["yes"] += 1
                fault_yes_counts[fid] = fault_yes_counts.get(fid, 0) + 1
            elif verdict == "no":
                entry["no"] += 1
            elif str(fv.get("reason") or "").strip().lower().startswith("not_applicable:"):
                entry["not_applicable"] += 1
            else:
                entry["cant_tell"] += 1

    label_quality_summary = {
        "labels_with_submissions": labels_with_submissions,
        "labels_without_submissions": labels_without_submissions,
        "direct_create_labels": direct_create_labels,
        "single_model_consensus_labels": single_model_consensus_labels,
        "multi_model_consensus_labels": multi_model_consensus_labels,
        "per_fault": {fid: per_fault[fid] for fid in sorted(per_fault)},
        "fault_yes_counts": {fid: fault_yes_counts[fid] for fid in sorted(fault_yes_counts)},
    }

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
        "unmapped_fault_ids": sorted(unmapped_fault_ids),
        "fault_supervision_counts": mask_counts,
        "label_quality": label_quality_summary,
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
        self.fault_mask = torch.tensor(
            np.asarray(
                [s.get("fault_mask", [1.0] * len(JOINT_FAULT_NAMES)) for s in samples],
                dtype=np.float32,
            )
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
            "fault_mask": self.fault_mask[idx],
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
