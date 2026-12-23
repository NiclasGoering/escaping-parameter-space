"""Run many single-GPU jobs in parallel, one process per GPU."""

from __future__ import annotations

import os
import subprocess
import sys
import time


def run_jobs(jobs: dict[str, list[str]], gpus: list[str], poll_seconds: float = 2.0) -> None:
    """Run every job as ``python <arguments>``, with at most one job on each GPU at a time.

    ``jobs`` maps a readable name to the arguments. With an empty ``gpus`` list the jobs run one
    after the other on whatever device they pick themselves. Failures are collected and reported
    at the end, so one crashed job does not stop the sweep.
    """
    slots = gpus or [None]
    queue = list(jobs.items())
    active: dict[str | None, tuple[str, subprocess.Popen]] = {}
    failed = []
    print(f"{len(queue)} jobs on {'GPUs ' + ','.join(gpus) if gpus else 'the default device'}", flush=True)

    while queue or active:
        for slot in slots:
            if slot in active:
                name, process = active[slot]
                if process.poll() is None:
                    continue
                print(f"[{'done' if process.returncode == 0 else 'FAILED'}] {name}", flush=True)
                if process.returncode != 0:
                    failed.append(name)
                del active[slot]
            if queue:
                name, arguments = queue.pop(0)
                env = os.environ.copy()
                if slot is not None:
                    env["CUDA_VISIBLE_DEVICES"] = slot
                active[slot] = (name, subprocess.Popen([sys.executable, *arguments], env=env))
                print(f"[start] {name}", flush=True)
        time.sleep(poll_seconds)

    if failed:
        raise SystemExit("These jobs failed:\n  " + "\n  ".join(failed))


def parse_gpus(value: str) -> list[str]:
    """Parse the ``--gpus`` option, e.g. ``0,1,3``."""
    return [gpu.strip() for gpu in value.split(",") if gpu.strip()]
