"""Runs a sweep of BO campaigns across several GPUs, keeping each GPU below a utilization cap.

Each job is one `run_bo.py` process pinned to a single GPU via CUDA_VISIBLE_DEVICES. A job is
only started on a GPU whose utilization and memory use are below the caps, so the sweep leaves
headroom for other users instead of filling the cards.

What the caps can and cannot do:
  - memory is enforced: each process gets `torch.cuda.set_per_process_memory_fraction`
    (`--mem-fraction`), so it cannot allocate more than that share of its card.
  - SM utilization is not enforceable per process. The scheduler only *gates admission*: it
    waits until a card reports headroom before adding work to it. A single job that saturates
    a card on its own will still do so; the cap then stops anything else from being added.

Examples:
    # Default sweep: one job per acquisition function, one GPU each
    python run_all_bo.py --kernels kermut

    # Add a lambda sweep for the DeltaLogP penalty, 5 seeds per job
    python run_all_bo.py --kernels kermut --n-replicates 5 \
        --sweep bo.lambda_zero_shot=0.0,0.5,1.0

    # See what would run, without launching anything
    python run_all_bo.py --dry-run
"""

import argparse
import itertools
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

NVIDIA_SMI_QUERY = [
    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
    "--format=csv,noheader,nounits",
]


@dataclass(frozen=True)
class Job:
    """A single `run_bo.py` invocation."""

    name: str
    overrides: List[str]
    log_path: Path
    result_path: Path

    def command(self, python: str = sys.executable) -> List[str]:
        return [python, "run_bo.py", *self.overrides]


@dataclass
class GpuStat:
    index: int
    utilization: float
    memory_used: float
    memory_total: float

    @property
    def memory_utilization(self) -> float:
        return 100.0 * self.memory_used / self.memory_total if self.memory_total else 100.0


@dataclass
class RunningJob:
    job: Job
    process: subprocess.Popen
    device: Optional[int]
    log_file: object
    started_at: float = field(default_factory=time.time)


def query_gpus() -> List[GpuStat]:
    """Reads utilization and memory of every visible GPU via nvidia-smi.

    The command can be replaced through KERMUT_NVIDIA_SMI, which is what the tests use to
    feed the scheduler synthetic GPU states.
    """
    smi = shlex.split(os.environ.get("KERMUT_NVIDIA_SMI", "nvidia-smi"))
    try:
        output = subprocess.run(
            [*smi, *NVIDIA_SMI_QUERY], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Could not query GPUs with {smi[0]}: {error}") from error

    stats = []
    for line in output.strip().splitlines():
        if not line.strip():
            continue
        index, utilization, memory_used, memory_total = (part.strip() for part in line.split(","))
        stats.append(
            GpuStat(int(index), float(utilization), float(memory_used), float(memory_total))
        )
    return stats


def select_device(
    stats: Sequence[GpuStat],
    jobs_per_device: Dict[int, int],
    allowed: Sequence[int],
    max_utilization: float,
    max_memory_utilization: float,
    max_jobs_per_gpu: int,
    blocked_until: Dict[int, float],
    now: Optional[float] = None,
) -> Optional[int]:
    """Picks the least loaded GPU that has room for one more job, or None if all are busy.

    A GPU qualifies when it is in `allowed`, is not in its post-launch cooldown, runs fewer
    than `max_jobs_per_gpu` of our jobs, and reports both utilization and memory use below
    the caps.
    """
    now = time.time() if now is None else now
    candidates = [
        stat
        for stat in stats
        if stat.index in allowed
        and blocked_until.get(stat.index, 0.0) <= now
        and jobs_per_device.get(stat.index, 0) < max_jobs_per_gpu
        and stat.utilization < max_utilization
        and stat.memory_utilization < max_memory_utilization
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda stat: (stat.utilization, stat.memory_utilization)).index


def _slug(text: str) -> str:
    return re.sub(r"[^0-9a-zA-Z.+-]+", "_", text).strip("_")


def build_jobs(args: argparse.Namespace) -> List[Job]:
    """Expands the sweep into one job per combination.

    `--sweep key=v1,v2` adds an arbitrary Hydra override as a sweep dimension. Because
    `run_bo.py` writes to `<output_folder>/<kernel>/<acquisition>/<DMS_id>.csv`, extra
    dimensions get their own subdirectory so that they cannot overwrite each other.
    """
    extra_sweeps = []
    for entry in args.sweep:
        key, _, values = entry.partition("=")
        if not values:
            raise ValueError(f"--sweep expects key=v1,v2 but got '{entry}'")
        extra_sweeps.append([(key, value) for value in values.split(",")])

    jobs = []
    for kernel, dataset, acquisition, extra in itertools.product(
        args.kernels, args.datasets, args.acquisitions, itertools.product(*extra_sweeps)
    ):
        # Without extra sweep dimensions the output layout stays the same as for run_bo.py.
        subdir = "_".join(_slug(f"{key}={value}") for key, value in extra)
        output_folder = f"{args.output_folder}/{subdir}" if subdir else args.output_folder

        name = "__".join(part for part in [kernel, dataset, acquisition, subdir] if part)
        overrides = [
            f"kernel={kernel}",
            f"dataset={dataset}",
            f"bo.acquisition={acquisition}",
            f"seed={args.seed}",
            f"n_replicates={args.n_replicates}",
            f"output_folder={output_folder}",
            f"use_gpu={'false' if args.devices == 'cpu' else 'true'}",
            "bo.progress_bar=false",
            f"overwrite={'true' if args.overwrite else 'false'}",
            *[f"{key}={value}" for key, value in extra],
            *args.override,
        ]
        jobs.append(
            Job(
                name=name,
                overrides=overrides,
                log_path=Path(args.log_dir) / f"{name}.log",
                result_path=Path(output_folder) / kernel / acquisition / f"{dataset}.csv",
            )
        )
    return jobs


def _launch(job: Job, device: Optional[int], args: argparse.Namespace) -> RunningJob:
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = job.log_path.open("w")

    env = os.environ.copy()
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(device)
        env["KERMUT_GPU_MEM_FRACTION"] = str(args.mem_fraction)

    process = subprocess.Popen(
        job.command(), stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=Path.cwd()
    )
    where = "CPU" if device is None else f"GPU {device}"
    print(f"[launch] {job.name} -> {where} (pid {process.pid}, log {job.log_path})", flush=True)
    return RunningJob(job=job, process=process, device=device, log_file=log_file)


def _reap(running: List[RunningJob], results: Dict[str, Dict]) -> List[RunningJob]:
    still_running = []
    for entry in running:
        code = entry.process.poll()
        if code is None:
            still_running.append(entry)
            continue
        entry.log_file.close()
        duration = time.time() - entry.started_at
        results[entry.job.name] = {
            "job": entry.job.name,
            "device": entry.device,
            "returncode": code,
            "minutes": round(duration / 60.0, 2),
            "log": str(entry.job.log_path),
        }
        status = "done" if code == 0 else f"FAILED (exit {code})"
        print(f"[{status}] {entry.job.name} in {duration / 60.0:.1f} min", flush=True)
    return still_running


def run_sweep(jobs: List[Job], args: argparse.Namespace) -> pd.DataFrame:
    """Schedules the jobs, waiting for GPU headroom before each launch."""
    pending = list(jobs)
    running: List[RunningJob] = []
    results: Dict[str, Dict] = {}
    blocked_until: Dict[int, float] = {}
    cpu_only = args.devices == "cpu"
    allowed = [] if cpu_only else [int(index) for index in args.devices.split(",")]

    interrupted = False

    def _handle_signal(signum, _frame):
        nonlocal interrupted
        interrupted = True
        print(f"\nReceived signal {signum}, terminating {len(running)} running job(s)", flush=True)
        for entry in running:
            entry.process.terminate()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    while (pending or running) and not interrupted:
        running = _reap(running, results)

        while pending and not interrupted:
            if cpu_only:
                if len(running) >= args.max_parallel:
                    break
                device = None
            else:
                if len(running) >= args.max_parallel:
                    break
                jobs_per_device = {}
                for entry in running:
                    jobs_per_device[entry.device] = jobs_per_device.get(entry.device, 0) + 1
                device = select_device(
                    stats=query_gpus(),
                    jobs_per_device=jobs_per_device,
                    allowed=allowed,
                    max_utilization=args.max_util,
                    max_memory_utilization=args.max_mem_util,
                    max_jobs_per_gpu=args.jobs_per_gpu,
                    blocked_until=blocked_until,
                )
                if device is None:
                    break
                # A freshly launched job needs time before it shows up in nvidia-smi.
                blocked_until[device] = time.time() + args.warmup

            running.append(_launch(pending.pop(0), device, args))

        if pending or running:
            time.sleep(args.poll_interval)

    while running:
        time.sleep(1.0)
        running = _reap(running, results)

    for job in jobs:
        results.setdefault(
            job.name,
            {
                "job": job.name,
                "device": None,
                "returncode": None,
                "minutes": None,
                "log": str(job.log_path),
            },
        )
    return pd.DataFrame([results[job.name] for job in jobs])


def aggregate_results(jobs: List[Job], out_path: Path) -> Optional[pd.DataFrame]:
    """Collects the final best-so-far of every campaign into a single table."""
    frames = []
    for job in jobs:
        if not job.result_path.exists():
            continue
        df = pd.read_csv(job.result_path)
        summary = (
            df.sort_values(["seed", "round"])
            .groupby("seed", as_index=False)
            .agg(
                n_measurements=("y", "size"),
                y_best=("y_best", "last"),
                regret=("regret", "last"),
                mean_n_mutations=("n_mutations", "mean"),
            )
        )
        summary.insert(0, "job", job.name)
        summary.insert(1, "kernel", df["kernel"].iloc[0])
        summary.insert(2, "DMS_id", df["DMS_id"].iloc[0])
        summary.insert(3, "acquisition", df["acquisition_fn"].iloc[0])
        frames.append(summary)

    if not frames:
        return None

    df_all = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_path, index=False)
    return df_all


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--kernels", default="kermut", help="Comma-separated kernel configs")
    parser.add_argument(
        "--datasets",
        default="GB1_FLIP_sampled",
        help="Comma-separated DMS ids. The five GB1_FLIP files share the same variants and "
        "fitness values and differ only in their CV fold column, which BO does not use.",
    )
    parser.add_argument("--acquisitions", default="ei,pi,ucb,greedy,random")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--n-replicates", type=int, default=5, help="Seeds per job")
    parser.add_argument(
        "--sweep",
        action="append",
        default=[],
        metavar="KEY=V1,V2",
        help="Extra Hydra override to sweep over. Repeatable.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra Hydra override applied to every job. Repeatable.",
    )
    parser.add_argument("--output-folder", default="outputs/bo")
    parser.add_argument("--log-dir", default="logs/bo")
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument(
        "--devices", default="0,1,2,3", help="GPU indices to use, or 'cpu' to run without GPUs"
    )
    parser.add_argument(
        "--max-util", type=float, default=80.0, help="Do not add work to a GPU busier than this"
    )
    parser.add_argument(
        "--max-mem-util", type=float, default=80.0, help="Same, for the fraction of memory in use"
    )
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=0.8,
        help="Hard cap on the share of a GPU's memory one job may allocate",
    )
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument(
        "--max-parallel", type=int, default=4, help="Upper bound on concurrent jobs overall"
    )
    parser.add_argument("--poll-interval", type=float, default=20.0)
    parser.add_argument(
        "--warmup",
        type=float,
        default=60.0,
        help="Seconds a GPU is skipped after a launch, so its utilization can settle",
    )
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    args.kernels = args.kernels.split(",")
    args.datasets = args.datasets.split(",")
    args.acquisitions = args.acquisitions.split(",")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    jobs = build_jobs(args)

    print(f"{len(jobs)} job(s), {args.n_replicates} seed(s) each:")
    for job in jobs:
        print(f"  {job.name}: {' '.join(job.overrides)}")
    if args.dry_run:
        return 0

    if args.devices != "cpu":
        stats = query_gpus()
        print(
            "GPUs: "
            + ", ".join(
                f"{s.index}: {s.utilization:.0f}% util, {s.memory_utilization:.0f}% mem"
                for s in stats
            )
        )

    df_status = run_sweep(jobs, args)
    print("\n--- Jobs ---")
    print(df_status.to_string(index=False))

    df_results = aggregate_results(jobs, Path(args.output_folder) / "aggregate.csv")
    if df_results is not None:
        print("\n--- Best-so-far per campaign ---")
        print(
            df_results.groupby(["kernel", "DMS_id", "acquisition"], as_index=False)
            .agg(
                y_best_mean=("y_best", "mean"),
                y_best_std=("y_best", "std"),
                n_seeds=("seed", "size"),
            )
            .to_string(index=False)
        )
        print(f"\nWrote {Path(args.output_folder) / 'aggregate.csv'}")

    failures = df_status[df_status["returncode"] != 0]
    return 1 if len(failures) else 0


if __name__ == "__main__":
    sys.exit(main())
