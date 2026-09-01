"""Tests for the sweep launcher: job expansion, GPU admission control, and one real run."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from run_all_bo import GpuStat, build_jobs, main, parse_args, query_gpus, select_device

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_nvidia_smi(tmp_path: Path, rows: str) -> str:
    script = tmp_path / "fake_nvidia_smi.sh"
    script.write_text(f"#!/bin/sh\ncat <<'EOF'\n{rows}\nEOF\n")
    script.chmod(0o755)
    return str(script)


def test_query_gpus_parses_nvidia_smi(tmp_path, monkeypatch):
    rows = "0, 12, 2048, 40960\n1, 95, 39000, 40960"
    monkeypatch.setenv("KERMUT_NVIDIA_SMI", _fake_nvidia_smi(tmp_path, rows))

    stats = query_gpus()

    assert [stat.index for stat in stats] == [0, 1]
    assert stats[0].utilization == 12.0
    assert stats[1].memory_utilization == pytest.approx(95.2, abs=0.1)


def test_busy_gpus_are_not_given_more_work():
    stats = [
        GpuStat(0, utilization=85.0, memory_used=1_000, memory_total=40_000),  # too busy
        GpuStat(1, utilization=10.0, memory_used=35_000, memory_total=40_000),  # too full
        GpuStat(2, utilization=30.0, memory_used=1_000, memory_total=40_000),
        GpuStat(3, utilization=20.0, memory_used=1_000, memory_total=40_000),
    ]
    kwargs = dict(
        allowed=[0, 1, 2, 3],
        max_utilization=80.0,
        max_memory_utilization=80.0,
        max_jobs_per_gpu=1,
        blocked_until={},
    )

    # The least loaded GPU that is under both caps wins.
    assert select_device(stats, jobs_per_device={}, **kwargs) == 3
    # GPUs already running one of our jobs are skipped.
    assert select_device(stats, jobs_per_device={3: 1}, **kwargs) == 2
    # Nothing is launched while every GPU is either busy, full, or occupied.
    assert select_device(stats, jobs_per_device={2: 1, 3: 1}, **kwargs) is None


def test_cooldown_blocks_a_just_launched_gpu():
    stats = [GpuStat(0, utilization=5.0, memory_used=0, memory_total=40_000)]
    kwargs = dict(
        allowed=[0],
        max_utilization=80.0,
        max_memory_utilization=80.0,
        max_jobs_per_gpu=2,
        jobs_per_device={},
    )

    assert select_device(stats, blocked_until={0: 1_000.0}, now=999.0, **kwargs) is None
    assert select_device(stats, blocked_until={0: 1_000.0}, now=1_001.0, **kwargs) == 0


def test_sweep_dimensions_get_separate_output_folders():
    args = parse_args(
        [
            "--acquisitions",
            "ei,random",
            "--sweep",
            "bo.lambda_zero_shot=0.0,1.0",
            "--output-folder",
            "outputs/test",
        ]
    )
    jobs = build_jobs(args)

    assert len(jobs) == 4
    # Results of different lambdas must not overwrite each other.
    assert len({job.result_path for job in jobs}) == 4
    assert all(job.result_path.parts[:2] == ("outputs", "test") for job in jobs)

    ei_lambda_one = next(job for job in jobs if "ei" in job.name and "1.0" in job.name)
    assert "bo.lambda_zero_shot=1.0" in ei_lambda_one.overrides
    assert "bo.acquisition=ei" in ei_lambda_one.overrides


def test_dry_run_launches_nothing(capsys):
    assert main(["--dry-run", "--acquisitions", "ei,ucb"]) == 0
    assert "job(s)" in capsys.readouterr().out


@pytest.mark.skipif(
    not (REPO_ROOT / "data/structures/coords/GB1_FLIP_sampled.npy").exists(),
    reason="requires the GB1 FLIP assay and its coordinates",
)
def test_end_to_end_cpu_sweep(tmp_path):
    """Runs the launcher for real (on CPU) to check the subprocess wiring and aggregation."""
    result = subprocess.run(
        [
            sys.executable,
            "run_all_bo.py",
            "--devices",
            "cpu",
            "--max-parallel",
            "2",
            "--kernels",
            "kermut_d_only",
            "--acquisitions",
            "ei,random",
            "--n-replicates",
            "1",
            "--poll-interval",
            "1",
            "--output-folder",
            str(tmp_path / "outputs"),
            "--log-dir",
            str(tmp_path / "logs"),
            "--override",
            "bo.n_rounds=1",
            "--override",
            "bo.n_init=5",
            "--override",
            "bo.batch_size=2",
            "--override",
            "optim.n_steps=1",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    for acquisition in ("ei", "random"):
        assert (
            tmp_path / "outputs" / "kermut_d_only" / acquisition / "GB1_FLIP_sampled.csv"
        ).exists()
    assert (tmp_path / "outputs" / "aggregate.csv").exists()
