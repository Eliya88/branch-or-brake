"""Runs one session of a real run driver with a fake model, for `test_resume.py` (T10).

    python resume_worker.py <driver> [<kill mode> <n>]

The driver's `main` is the real one: sharding, manifests, skipping finished work, saving.
Only the model side is replaced (vLLM, torch, the tokenizer and the engines), by fakes whose
output depends on the request alone. A kill ends the process with `os._exit`, which skips
every cleanup step, as SIGKILL does. Kill modes, at the n-th record of the session:

    before  the record is lost, but files written before it are on disk
    torn    half of its line reaches the disk
    no-eol  the whole line except its newline reaches the disk
"""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import numpy as np

from bob.data.loaders import Problem
from bob.orchestration import annotate_run, branch_sweep, generate, runinfo

KILLED = 9
GEN_RUN = "p2-math500-gen"
ONLINE_RUN = "p5-aime-s1"
SHARD = 0


def problems_for(cfg) -> list[Problem]:
    """Eight problems on shard 0, whatever the entry's shard count."""
    return [
        Problem(f"p/{i}", cfg.dataset.name, "q" * (i + 1), str(i), level=1 + i % 5)
        for i in range(8 * cfg.shards)
    ]


def arm_kill(mode: str, n: int) -> None:
    append = runinfo.append_jsonl
    seen = 0

    def killing_append(path, record):
        nonlocal seen
        seen += 1
        if seen < n:
            return append(path, record)
        if mode != "before":
            append(path, record)
            blob = path.read_bytes()
            start = blob.rstrip(b"\n").rfind(b"\n") + 1
            end = len(blob) - 1 if mode == "no-eol" else (start + len(blob)) // 2
            with path.open("r+b") as fh:
                fh.truncate(end)
        os._exit(KILLED)

    runinfo.append_jsonl = killing_append


def module(name: str, **attrs) -> None:
    mod = types.ModuleType(name)
    vars(mod).update(attrs)
    sys.modules[name] = mod


class Tokenizer:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 2

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __len__(self):
        return 100

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [1, len(text)]}


class LLM:
    def __init__(self, **kwargs):
        pass

    def generate(self, prompts, params, use_tqdm):
        out = []
        for ids, p in zip(prompts, params, strict=True):
            tokens = [int(t) for t in np.random.default_rng(p["seed"]).integers(3, 100, 5)]
            comp = SimpleNamespace(
                token_ids=tokens, text=rf"\boxed{{{tokens[0] % 3}}}", finish_reason="stop"
            )
            out.append(SimpleNamespace(prompt_token_ids=ids, outputs=[comp]))
        return out


class Annotator:
    def __init__(self, *args):
        pass

    def annotate(self, prompt_ids, token_ids, meta):
        meta = {**meta, "timing": {"total_s": 0.0}, "n_positions": 1, "n_detector_checkpoints": 1}
        return SimpleNamespace(
            meta=meta,
            checkpoints=[{"position": len(token_ids), "answer": token_ids[-1]}],
            arrays={"entropy": np.asarray(token_ids, dtype=np.float32)},
        )


class OnlineEngine:
    def __init__(self, *args):
        self.prober = SimpleNamespace(reserve_for=lambda templates: 60)

    def run(self, reqs, policy, branch=None, eager=None, on_result=None):
        for r in reqs:
            rng = np.random.default_rng(r.sample_seed)
            arrays = {
                "gen_ids": rng.integers(3, 100, 6).tolist(),
                "entropy": rng.random(6),
                "conf": rng.random(6),
            }
            on_result(
                {
                    "problem_id": r.problem_id,
                    "seed": r.seed,
                    "sample_idx": r.sample_idx,
                    **arrays,
                    "text": "x",
                    "checkpoints": [],
                    "stop_reason": "eos",
                    "total_generated": 6,
                    "probe_prompt_tokens": 0,
                    "n_branches": 1,
                    "branches": [{"branch_id": 0, **arrays}],
                }
            )


def install_fakes() -> None:
    cuda = SimpleNamespace(
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        is_available=lambda: False,
    )
    runtime = SimpleNamespace(from_pretrained=lambda *a, **k: None)
    module("torch", cuda=cuda)
    module("transformers", AutoTokenizer=Tokenizer)
    module("vllm", LLM=LLM, SamplingParams=lambda **kw: kw)
    module("vllm.inputs", TokensPrompt=lambda prompt_token_ids: prompt_token_ids)
    module("bob.runtime.hf", Runtime=runtime, GROWTH_SLACK=512)
    module(
        "bob.runtime.online",
        OnlineConfig=lambda **kw: SimpleNamespace(drift_layer=18, template_id="deer", **kw),
        OnlineEngine=OnlineEngine,
        OnlineRequest=lambda pid, seed, k, sample_seed, ids: SimpleNamespace(
            problem_id=pid, seed=seed, sample_idx=k, sample_seed=sample_seed, prompt_ids=ids
        ),
    )
    module(
        "bob.signals.annotate",
        Annotator=Annotator,
        AnnotatorConfig=lambda **kw: SimpleNamespace(**kw),
        CANDIDATE_LAYERS=(18,),
    )
    generate.load_problems = branch_sweep.load_problems = problems_for


def main(argv: list[str]) -> None:
    driver = argv[0]
    install_fakes()
    if len(argv) > 1:
        arm_kill(argv[1], int(argv[2]))
    if driver == "generate":
        generate.main(
            ["--run-id", GEN_RUN, "--shard", str(SHARD)]
            + ["--chunk-size", "5", "--grader-workers", "1"]
        )
    elif driver == "annotate":
        annotate_run.main(["--gen-run-id", GEN_RUN, "--shards", "1"])
    elif driver == "online":
        branch_sweep.main(["--run-id", ONLINE_RUN, "--method", "bob", "--shard", str(SHARD)])
    else:
        raise SystemExit(f"unknown driver {driver!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
