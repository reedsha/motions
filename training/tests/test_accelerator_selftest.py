"""ADR-036 Python accelerator self-test and Apple Metal fallback defaults.

Offline CPU tests for `run_device_selftest` and the `--selftest` CLI flags.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_DIR))

from models import MovementEncoder  # noqa: E402
from train_and_eval import build_parser, run_device_selftest  # noqa: E402

BUILD_INFO_KEYS = (
    "torch_version",
    "torch_cuda_build",
    "cuda_available",
    "cuda_device_count",
    "cuda_device_name",
    "mps_built",
    "mps_available",
    "device_name",
)


def test_selftest_cpu_passes_with_real_encoder() -> None:
    result = run_device_selftest("cpu")
    assert result["ok"] is True
    assert result["selftest"] == "pass"
    assert result["device"] == "cpu"
    assert result["device_name"] == "CPU"
    assert result["selftest_error"] is None
    assert result["torch_version"]
    assert isinstance(result["torch_cuda_build"], (str, type(None)))
    for key in BUILD_INFO_KEYS:
        assert key in result


def test_selftest_auto_resolves_cpu_on_cpu_only_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    result = run_device_selftest("auto")
    assert result["device"] == "cpu"
    assert result["selftest"] == "pass"
    assert result["ok"] is True


@pytest.mark.parametrize("target", ["matmul", "encoder"])
def test_selftest_catches_broken_device_operation(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated device kernel failure")

    if target == "matmul":
        monkeypatch.setattr(torch.Tensor, "__matmul__", _boom)
    else:
        monkeypatch.setattr(MovementEncoder, "forward", _boom)

    result = run_device_selftest("cpu")
    assert result["ok"] is False
    assert result["selftest"] == "fail"
    assert result["device"] == "cpu"
    assert "simulated" in (result["selftest_error"] or "")
    assert "RuntimeError" in (result["selftest_error"] or "")


def test_selftest_explicit_unavailable_cuda_and_mps_fail_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cuda_result = run_device_selftest("cuda")
    assert cuda_result["selftest"] == "fail"
    assert cuda_result["ok"] is False
    assert cuda_result["device"] == "cuda"
    assert "cuda" in (cuda_result["selftest_error"] or "").lower()

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    mps_result = run_device_selftest("mps")
    assert mps_result["selftest"] == "fail"
    assert mps_result["ok"] is False
    assert mps_result["device"] == "mps"
    assert mps_result["device_name"] == "Apple Silicon (Metal)"
    assert "mps" in (mps_result["selftest_error"] or "").lower()


def test_selftest_invalid_device_string() -> None:
    result = run_device_selftest("tpu")
    assert result["selftest"] == "fail"
    assert result["ok"] is False
    assert result["selftest_error"]
    assert "invalid" in result["selftest_error"].lower()


def test_selftest_cli_subprocess_outputs_json_and_exit_zero() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "train_and_eval.py"),
            "--selftest",
            "--selftest-device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(TRAINING_DIR),
    )
    assert proc.returncode == 0, proc.stderr
    json_lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert json_lines
    payload = json.loads(json_lines[-1])
    assert payload["selftest"] == "pass"
    assert payload["device"] == "cpu"

    if not torch.cuda.is_available():
        cuda_proc = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "train_and_eval.py"),
                "--selftest",
                "--selftest-device",
                "cuda",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(TRAINING_DIR),
        )
        assert cuda_proc.returncode == 0, cuda_proc.stderr
        cuda_lines = [line for line in cuda_proc.stdout.splitlines() if line.startswith("{")]
        assert cuda_lines
        cuda_payload = json.loads(cuda_lines[-1])
        assert cuda_payload["selftest"] == "fail"
        assert cuda_payload["device"] == "cuda"
        assert "cuda" in (cuda_payload["selftest_error"] or "").lower()


def test_mps_fallback_env_default_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    run_device_selftest("cpu")
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"


def test_main_training_parser_accepts_device_and_selftest_flags() -> None:
    args = build_parser().parse_args(
        ["--device", "cuda", "--selftest", "--selftest-device", "mps"]
    )
    assert args.device == "cuda"
    assert args.selftest is True
    assert args.selftest_device == "mps"
