"""Row 6a online branch sweep (spec D row 6a, P3, P5), sharded and resumable.

    slurm/submit.sh --array=0-19%5 --job-name=bob-row6a -- \\
        python -m bob.orchestration.branch_sweep

Pass 1 is tasks 0-15 (8 configurations), pass 2 tasks 16-19 (2 configurations appended to
the grid, see `bob.analysis.branch_grid`). `--list` prints the mapping.

Test runs after FREEZE-1 (P5, P6) use the same driver with the frozen configurations:

    slurm/submit.sh --array=0-5%5 --job-name=bob-p5 -- \\
        python -m bob.orchestration.branch_sweep --run-id p5-aime-s1 --method bob

`--method` is bob (Branch-or-Brake), eager (EAGer-style), brake (brake-only ours, row 7b) or
an ablation of bob: bob_entropy (row 10) or bob_noprune (row 11). Array task t is shard t. AIME runs take the AIME shape (`BRANCH_PICK_AIME`,
`EAGER_PICK_AIME`), every other dataset the MATH-500 picks.

Runs every configuration of the label-free grid (`bob.analysis.branch_grid`, read from the
pilot's `analysis/branch_grid.json`) on the 40 pilot level 4-5 problems of the
`row6a-branch-sweep` registry entry, one sample each. Every configuration uses the same
sample seeds, so configurations are paired, and Branch-or-Brake uses the FREEZE-1 brake.
Array task t runs configuration t // shards on shard t % shards, so the array has
(configurations x shards) tasks.

    <BOB_RUNS_DIR>/row6a-branch-sweep/<tag>/<config>/shard-<k>/
        results.jsonl   one line per problem: the engine result without per-token arrays
        <trace>.npz     per branch: generated ids, token entropy and confidence
        manifest.json   configuration, grid, engine settings and one entry per session
                        (wall time, peak memory, throughput: the early Gate G3 check)

A problem counts as done when its line is in results.jsonl, so a rerun only does the rest.
The memory guard refuses a configuration whose single problem could outgrow the cached
token cap (a lone problem is never evicted). The session entry is rewritten after every
problem, so a job killed at its time limit still records its GPU time and peak memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from bob.orchestration import runinfo
from bob.orchestration.annotate_run import trace_name
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root, shard_problems
from bob.orchestration.registry import load_registry_entry
from bob.orchestration.seeding import derive_seed

RUN_ID = "row6a-branch-sweep"
GRID_SOURCE = "p2-pilot-gen"
RESULTS = "results.jsonl"
# Cache budget on a 24 GB card: P-Annot peaked at 21.0 GB with an 80k cap. The online loop
# keeps 72k for the batch and copies probe prefixes in micro-batches of at most 12k.
CACHED_TOKEN_CAP = 72_000
PROBE_TOKEN_CAP = 12_000
ARRAY_KEYS = ("gen_ids", "entropy", "conf")
# bob_entropy is the row 10 ablation (P7): Branch-or-Brake with the entropy-only branch gate.
# bob_noprune is the row 11 ablation: no pruning, and every branch votes with weight 1.
FROZEN_METHODS = ("bob", "eager", "brake", "bob_entropy", "bob_noprune")


def frozen_entry(method: str, dataset: str) -> dict[str, Any]:
    """The FREEZE-1 configuration of `method` for `dataset`, as a grid-style entry.

    `bob_entropy` is the frozen Branch-or-Brake with `probe_gate=False` (row 10).
    `bob_noprune` is the frozen Branch-or-Brake with pruning off and a uniform vote (row 11),
    where a tie goes to the answer of the lowest branch id, as in every vote. The frozen
    entries leave `probe_gate` out (its default, True), so they stay identical to the ones
    the seed 1 runs recorded."""
    from bob.analysis.branch_grid import (
        BRANCH_PICK,
        BRANCH_PICK_AIME,
        EAGER_PICK,
        EAGER_PICK_AIME,
    )

    aime = dataset == "aime"
    entry: dict[str, Any] = {"name": method, "method": method, "branch": None, "eager": None}
    if method in ("bob", "bob_entropy", "bob_noprune"):
        branch = asdict(BRANCH_PICK_AIME if aime else BRANCH_PICK)
        branch.pop("probe_gate")
        if method == "bob_entropy":
            entry["method"] = "bob"
            branch["probe_gate"] = False
        elif method == "bob_noprune":
            entry["method"] = "bob"
            branch["prune_s"] = None
            branch["vote_weight"] = "uniform"
        entry["branch"] = branch
    elif method == "eager":
        entry["eager"] = asdict(EAGER_PICK_AIME if aime else EAGER_PICK)
    elif method != "brake":
        raise ValueError(f"method must be one of {FROZEN_METHODS}")
    return entry


def task_split(task: int, n_configs: int, shards: int) -> tuple[int, int]:
    """(configuration index, shard) of array task `task`."""
    if not 0 <= task < n_configs * shards:
        raise ValueError(f"task {task} out of range for {n_configs} configs x {shards} shards")
    return task // shards, task % shards


def max_rows_per_problem(entry: dict[str, Any]) -> int:
    """The most rows one problem of this configuration can hold at once."""
    if entry.get("branch"):
        return int(entry["branch"]["b_max"])
    if entry.get("eager"):
        e = entry["eager"]
        return int(e.get("max_concurrent") or e["max_sequences"])
    return 1


def check_memory(
    entry: dict[str, Any], max_prompt: int, max_new: int, reserve: int, cap: int, slack: int = 0
) -> int:
    """Refuse a configuration whose single problem could outgrow `cap` allocated cache
    columns: its most rows, each at full length plus the buffer growth `slack`."""
    worst = max_rows_per_problem(entry) * (max_prompt + max_new + slack) + reserve
    if worst > cap:
        raise SystemExit(
            f"{entry['name']}: one problem can reach {worst} cached tokens, over the cap {cap}"
        )
    return worst


def split_arrays(result: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The result without per-token arrays (and without the root copies at the top level),
    plus the arrays by `b<branch>_<key>`."""
    arrays: dict[str, np.ndarray] = {}
    branches = []
    for b in result["branches"]:
        b = dict(b)
        for k in ARRAY_KEYS:
            dtype = np.int32 if k == "gen_ids" else np.float32
            arrays[f"b{b['branch_id']}_{k}"] = np.asarray(b.pop(k), dtype=dtype)
        branches.append(b)
    light = {
        k: v for k, v in result.items() if k not in (*ARRAY_KEYS, "text", "checkpoints", "branches")
    }
    light["branches"] = branches
    return light, arrays


def sanitize(obj):
    """NaN and inf become None, numpy values become Python values (strict JSON)."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def grid_path(tag: str = DEFAULT_TAG) -> Path:
    return run_root(load_registry_entry(GRID_SOURCE), tag) / "analysis" / "branch_grid.json"


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    return {(r["problem_id"], r["seed"], r["sample_idx"]) for r in runinfo.read_jsonl(path)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--run-id", default=RUN_ID, help="registry entry (default: row 6a)")
    ap.add_argument(
        "--method", choices=FROZEN_METHODS, help="run the FREEZE-1 configuration (test runs)"
    )
    ap.add_argument("--grid", type=Path, help="default: the pilot's analysis/branch_grid.json")
    ap.add_argument("--task", type=int, help="array task (default: SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--config", help="run this configuration name instead of a task's")
    ap.add_argument("--shard", type=int, help="with --config: the shard (default 0)")
    ap.add_argument("--limit", type=int, help="run at most this many problems of the shard")
    ap.add_argument("--cached-token-cap", type=int, default=CACHED_TOKEN_CAP)
    ap.add_argument("--probe-token-cap", type=int, default=PROBE_TOKEN_CAP)
    ap.add_argument("--max-rows", type=int, default=64)
    ap.add_argument("--list", action="store_true", help="print the tasks and exit")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.time()
    cfg = load_registry_entry(args.run_id)
    if args.method is not None:
        _main_frozen(args, cfg, started)
        return
    if args.run_id != RUN_ID:
        raise SystemExit("a run other than row 6a needs --method (the frozen configurations)")
    gpath = args.grid or grid_path(args.tag)
    blob = gpath.read_bytes()
    grid = json.loads(blob)
    configs = grid["configs"]
    if args.list:
        for t in range(len(configs) * cfg.shards):
            c, s = task_split(t, len(configs), cfg.shards)
            print(t, configs[c]["name"], f"shard {s}")
        return
    if args.config is not None:
        names = [c["name"] for c in configs]
        if args.config not in names:
            raise SystemExit(f"unknown config {args.config!r}, choose from {names}")
        entry, shard = configs[names.index(args.config)], args.shard or 0
    else:
        task = args.task
        if task is None:
            env = os.environ.get("SLURM_ARRAY_TASK_ID")
            if env is None:
                raise SystemExit("give --task, --config or run as a Slurm array task")
            task = int(env)
        ci, shard = task_split(task, len(configs), cfg.shards)
        entry = configs[ci]

    settings = {
        "config": entry,
        "brake": grid["brake"],
        "grid_sha256": hashlib.sha256(blob).hexdigest(),
        "cached_token_cap": args.cached_token_cap,
        "probe_token_cap": args.probe_token_cap,
        "max_rows": args.max_rows,
        "shards": cfg.shards,
    }
    _shard_run(args, cfg, entry, settings, shard, str(gpath), started)


def _main_frozen(args: argparse.Namespace, cfg, started: float) -> None:
    from bob.analysis.branch_grid import BRAKE_PICK

    entry = frozen_entry(args.method, cfg.dataset.name)
    if args.list:
        for s in range(cfg.shards):
            print(s, entry["name"], f"shard {s}")
        return
    shard = args.shard if args.shard is not None else args.task
    if shard is None:
        env = os.environ.get("SLURM_ARRAY_TASK_ID")
        if env is None:
            raise SystemExit("give --shard, --task or run as a Slurm array task")
        shard = int(env)
    if not 0 <= shard < cfg.shards:
        raise SystemExit(f"shard {shard} out of range for {cfg.shards} shards")
    settings = {
        "config": entry,
        "brake": asdict(BRAKE_PICK),
        "frozen": "FREEZE-1",
        "cached_token_cap": args.cached_token_cap,
        "probe_token_cap": args.probe_token_cap,
        "max_rows": args.max_rows,
        "shards": cfg.shards,
    }
    _shard_run(args, cfg, entry, settings, shard, None, started)


def _shard_run(args, cfg, entry, settings, shard: int, gpath: str | None, started) -> None:
    problems = shard_problems(load_problems(cfg), shard, cfg.shards)
    out = run_root(cfg, args.tag) / entry["name"] / f"shard-{shard:03d}"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["settings"] != settings:
            raise SystemExit(f"{out} was run with other settings. Use another --tag.")
    else:
        manifest = {
            "run_id": cfg.run_id,
            "tag": args.tag,
            "model": asdict(cfg.model),
            "sampling": asdict(cfg.sampling),
            "grid_path": gpath,
            "problem_ids": [p.problem_id for p in problems],
            "settings": settings,
            "sessions": [],
            "status": "running",
        }
    seed = cfg.sampling.seeds[0]
    have = done_keys(out / RESULTS)
    todo = [p for p in problems if (p.problem_id, seed, 0) not in have]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{entry['name']} shard {shard}: {len(problems)} problems, {len(todo)} to do -> {out}")
    session: dict[str, Any] = {
        "started_unix": started,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "git": runinfo.git_info(),
        "libraries": runinfo.library_versions(),
        "gpus": runinfo.gpu_info(),
        "slurm": runinfo.slurm_info(),
        "n_todo": len(todo),
    }
    manifest["sessions"].append(session)
    runinfo.write_json(manifest_path, manifest)
    if todo:
        _run(
            cfg,
            entry,
            settings["brake"],
            args,
            todo,
            out,
            seed,
            session,
            lambda: runinfo.write_json(manifest_path, manifest),
        )
    session["ended_unix"] = time.time()
    n_have = len(done_keys(out / RESULTS) & {(p.problem_id, seed, 0) for p in problems})
    manifest["n_done"] = n_have
    manifest["status"] = "complete" if n_have == len(problems) else "partial"
    runinfo.write_json(manifest_path, manifest)
    print(json.dumps({k: session.get(k) for k in ("n_done", "wall_s", "peak_alloc_gib")}))


def _run(cfg, entry, brake, args, todo, out: Path, seed: int, session: dict, flush) -> None:
    """Run the problems, saving each as it finishes. `session` (timing, memory, tokens) is
    updated and the manifest written after every problem, so a job killed by Slurm still
    leaves its GPU time on record."""
    # The cache is many per-layer buffers whose sizes change at every fork, merge and
    # eviction. With the default allocator the first canary (a33a299) ran out of memory at
    # 20.0 GiB allocated, with 3.2 GiB reserved but fragmented. Must be set before CUDA starts.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    session["cuda_alloc_conf"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    import torch
    from transformers import AutoTokenizer

    from bob.analysis.branch_grid import load_config
    from bob.controller.policy import BrakeParams
    from bob.data.prompts import prompt_token_ids
    from bob.runtime.hf import GROWTH_SLACK, Runtime
    from bob.runtime.online import OnlineConfig, OnlineEngine, OnlineRequest

    tok = AutoTokenizer.from_pretrained(cfg.model.id, revision=cfg.model.revision)
    ocfg = OnlineConfig(
        temperature=cfg.sampling.temperature,
        top_p=cfg.sampling.top_p,
        top_k=cfg.sampling.top_k,
        max_new_tokens=cfg.sampling.max_new_tokens,
        cached_token_cap=args.cached_token_cap,
        probe_token_cap=args.probe_token_cap,
        max_rows=args.max_rows,
    )
    level = {p.problem_id: p.level for p in todo}
    reqs = []
    for p in todo:
        ids = tuple(prompt_token_ids(tok, cfg.prompt_template_id, p.question))
        reqs.append(OnlineRequest(p.problem_id, seed, 0, derive_seed(seed, p.problem_id, 0), ids))
    rt = Runtime.from_pretrained(
        cfg.model.id,
        cfg.model.revision,
        dtype=cfg.model.dtype,
        attn_impl=cfg.model.attn_impl,
        capture_layers=(ocfg.drift_layer,),
        vocab_limit=len(tok),
        pad_id=tok.pad_token_id or 0,
    )
    engine = OnlineEngine(rt, tok, [tok.eos_token_id], ocfg)
    reserve = engine.prober.reserve_for([ocfg.template_id])
    worst = check_memory(
        entry,
        max(len(r.prompt_ids) for r in reqs),
        ocfg.max_new_tokens,
        reserve,
        ocfg.cached_token_cap,
        GROWTH_SLACK,
    )
    branch, eager = load_config(entry)
    policy = BrakeParams(**brake) if entry["method"] in ("bob", "brake") else None
    stats = {"n_done": 0, "generated": 0, "processed": 0}

    def record(mem_peak_mib) -> None:
        wall = time.time() - t0
        session.update(
            stats,
            wall_s=wall,
            generated_tok_per_s=stats["generated"] / wall if wall > 0 else None,
            peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_nvidia_smi_mib=mem_peak_mib,
            worst_case_cached_tokens=worst,
        )
        flush()

    def save(res: dict[str, Any]) -> None:
        light, arrays = split_arrays(res)
        light["level"] = level[res["problem_id"]]
        light["config"] = entry["name"]
        name = trace_name(res)
        tmp = out / f"{name}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, out / f"{name}.npz")
        runinfo.append_jsonl(out / RESULTS, sanitize(light))
        stats["n_done"] += 1
        stats["generated"] += res["total_generated"]
        stats["processed"] += res["total_generated"] + res["probe_prompt_tokens"]
        print(
            f"[{stats['n_done']}/{len(reqs)}] {res['problem_id']} {res['stop_reason']} "
            f"{res['total_generated']} tok, {res['n_branches']} branches "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        record(mem.peak_mib)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    mem = runinfo.GpuMemorySampler()
    with mem:
        engine.run(reqs, policy, branch=branch, eager=eager, on_result=save)
    record(mem.peak_mib)


if __name__ == "__main__":
    main()
