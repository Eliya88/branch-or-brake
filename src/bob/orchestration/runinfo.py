"""Run directories and the facts a RunManifest records about where a run happened.

Everything here works without a GPU. GPU queries return empty results when
`nvidia-smi` is missing, so the same code runs in tests and on the cluster.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, BinaryIO, Self

REPO_DIR = Path(__file__).resolve().parents[3]
LIBRARIES = ("torch", "transformers", "vllm", "math-verify", "datasets", "accelerate")


def runs_root() -> Path:
    """`$BOB_RUNS_DIR` (set by the Slurm job), else `runs/` in the repo (gitignored)."""
    return Path(os.environ.get("BOB_RUNS_DIR") or REPO_DIR / "runs")


def new_run_dir(root: Path, run_id: str, debug: bool = False) -> Path:
    """`<root>/<run_id>/<UTC time>[-j<slurm job>][-debug]`, created empty."""
    name = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        name += f"-j{job}"
    if debug:
        name += "-debug"
    path = root / run_id / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_info(repo_dir: Path = REPO_DIR) -> dict[str, Any]:
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo_dir)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo_dir)
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def library_versions(names: Iterable[str] = LIBRARIES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_info() -> list[dict[str, Any]]:
    """One entry per visible GPU, from nvidia-smi. Empty without a GPU."""
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "memory_total_mib": int(parts[1]), "driver": parts[2]})
    return gpus


def gpu_memory_used_mib() -> list[int]:
    out = _run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return [int(x) for x in (out or "").split() if x.isdigit()]


def slurm_info() -> dict[str, str | None]:
    keys = {
        "job_id": "SLURM_JOB_ID",
        "array_job_id": "SLURM_ARRAY_JOB_ID",
        "array_task_id": "SLURM_ARRAY_TASK_ID",
        "partition": "SLURM_JOB_PARTITION",
    }
    info = {k: os.environ.get(v) for k, v in keys.items()}
    info["host"] = platform.node()
    return info


class GpuMemorySampler:
    """Polls nvidia-smi in a thread and keeps the highest memory.used seen (MiB).

    This counts every process on the GPU, which is what matters for vLLM, whose engine
    runs in a child process and preallocates its KV cache. Inside a Slurm job only the
    job's own GPU is visible.
    """

    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> None:
        used = gpu_memory_used_mib()
        if used:
            self.peak_mib = max(self.peak_mib or 0, max(used))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self) -> Self:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def write_json(path: Path, obj: Any) -> None:
    """Write through a temporary file, so a killed job never leaves half a JSON file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _repair_tail(fh: BinaryIO) -> None:
    """Fix a last line without a newline, left by a job killed mid-write. A record that is
    whole gets its newline. Half a record is cut off, or the next one would be glued to it
    and both would be unreadable. Leaves the position at the end of the file."""
    end = fh.seek(0, os.SEEK_END)
    if end == 0:
        return
    fh.seek(end - 1)
    if fh.read(1) == b"\n":
        return
    fh.seek(0)
    start = 0
    for line in fh:
        tail = line
        start += len(line)
    start -= len(tail)
    try:
        json.loads(tail)
    except ValueError:  # bad JSON, or cut inside a UTF-8 character
        fh.truncate(start)
        fh.seek(start)
    else:
        fh.write(b"\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
    path.touch()
    with path.open("r+b") as fh:
        _repair_tail(fh)
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Records in order. A truncated last line (job killed mid-write) is skipped."""
    if not path.exists():
        return
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:  # bad JSON, or cut inside a UTF-8 character
                continue
