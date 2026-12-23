"""T10: a run that is killed and resumed leaves the same results as one that never stopped.

Every session is a separate process running a real driver (`resume_worker.py`), and a kill
is `os._exit` in the middle of saving. The fake model's output depends only on the request,
so these tests cover the drivers. On a GPU a resumed batch has other rows in it, and bf16
rounding can then change a sampled token.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import resume_worker as worker

from bob.orchestration import runinfo

GEN = Path(worker.GEN_RUN) / "main"
OUTPUT = {
    "generate": GEN / "shard-000",
    "annotate": GEN / "annot" / "shard-000",
    "online": Path(worker.ONLINE_RUN) / "main" / "bob" / "shard-000",
}
# Files that hold results. Manifests, summary.json and timing.jsonl also record wall time.
RECORDS = {
    "generate": ("generations.jsonl", "samples.jsonl"),
    "annotate": (),
    "online": ("results.jsonl",),
}
KILLS = [("before", 2), ("torn", 1), ("torn", 3), ("no-eol", 2)]


def session(root: Path, driver: str, *kill) -> None:
    proc = subprocess.run(
        [sys.executable, worker.__file__, driver, *map(str, kill)],
        env={**os.environ, "BOB_RUNS_DIR": str(root)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == (worker.KILLED if kill else 0), proc.stderr


def results(root: Path, driver: str) -> dict:
    """File name -> content. A leftover temporary file shows up as an extra name."""
    out = root / OUTPUT[driver]
    found = {name: (out / name).read_bytes() for name in RECORDS[driver]}
    for path in out.iterdir():
        if path.suffix == ".npz":
            with np.load(path) as z:
                found[path.name] = {k: z[k].tolist() for k in z.files}
        elif driver == "annotate" and path.name not in ("manifest.json", "timing.jsonl"):
            found[path.name] = path.read_bytes()
    return found


def manifest(root: Path, driver: str) -> dict:
    return json.loads((root / OUTPUT[driver] / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory):
    root = tmp_path_factory.mktemp("uninterrupted")
    for driver in ("generate", "annotate", "online"):
        session(root, driver)
    return root


@pytest.mark.parametrize("driver", ["generate", "annotate", "online"])
def test_killed_and_resumed_run_is_identical(driver, uninterrupted, tmp_path):
    want = results(uninterrupted, driver)
    assert manifest(uninterrupted, driver)["status"] == "complete"
    if driver == "annotate":  # its input is a finished generation run
        session(tmp_path, "generate")
    for kill in KILLS:
        session(tmp_path, driver, *kill)
        assert manifest(tmp_path, driver)["status"] == "running"
    session(tmp_path, driver)
    assert results(tmp_path, driver) == want
    assert manifest(tmp_path, driver)["status"] == "complete"


def test_append_after_a_kill_keeps_every_record(tmp_path):
    path = tmp_path / "x.jsonl"
    runinfo.append_jsonl(path, {"a": 1})
    clean = path.read_bytes()

    path.write_bytes(clean + b'{"a": "\xd7')  # cut inside a UTF-8 character
    runinfo.append_jsonl(path, {"a": 2})
    assert path.read_bytes() == clean + b'{"a": 2}\n'

    path.write_bytes(clean + b'{"a": 2}')  # only the newline is missing
    runinfo.append_jsonl(path, {"a": 3})
    assert [r["a"] for r in runinfo.read_jsonl(path)] == [1, 2, 3]
