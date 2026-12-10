"""Smoke-run plumbing without a GPU: a fake backend stands in for vLLM and HF."""

import argparse
import json

import pytest

from bob.data.loaders import Problem
from bob.data.prompts import prompt_token_ids
from bob.orchestration import runinfo
from bob.orchestration.registry import parse_run
from bob.orchestration.seeding import derive_seed
from bob.orchestration.smoke import (
    GENERATIONS,
    MANIFEST,
    SAMPLES,
    SUMMARY,
    apply_overrides,
    build_requests,
    generation_record,
    run,
    summarize,
)

CFG = {
    "run_id": "p0-smoke-hf",
    "spec_row": "1",
    "method": "cot",
    "backend": "hf",
    "model": {"id": "m", "revision": "a" * 40},
    "dataset": {"name": "math500", "limit": 3},
    "sampling": {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 100, "seeds": [0, 1]},
    "prompt_template_id": "r1-math-v1",
}
PROBLEMS = [
    Problem("p/1", "math500", "1+1?", "2", level=1),
    Problem("p/2", "math500", "2+2?", "4", level=1),
    Problem("p/3", "math500", "3+3?", "6", level=5),
]


def fake_prompt_ids(problem):
    return [151646, 7, len(problem.question)]


class FakeBackend:
    """Answers p/1 and p/3 correctly, p/2 wrongly, and truncates p/3 at the token cap."""

    name = "hf"

    def __init__(self, max_new_tokens=100):
        self.max_new_tokens = max_new_tokens
        self.loaded = 0

    def load(self, requests):
        self.loaded += 1
        return {"load_s": 0.0}

    def generate(self, requests, emit, should_stop):
        for req in requests:
            if should_stop():
                return {"gen_wall_s": 1.0, "stopped_early": True}
            pid = req.problem.problem_id
            answer = "5" if pid == "p/2" else req.problem.gold
            tokens = self.max_new_tokens if pid == "p/3" else 10
            emit(
                generation_record(
                    req,
                    gen_tokens=tokens,
                    finish_reason="length" if pid == "p/3" else "stop",
                    text=f"thinking</think>The answer is \\boxed{{{answer}}}.",
                    gen_s=tokens / 20,
                    peak_alloc_bytes=1000 + tokens,
                )
            )
        return {"gen_wall_s": 2.0, "stopped_early": False}


def test_derive_seed_is_stable_and_distinct():
    assert derive_seed(0, "p/1", 0) == derive_seed(0, "p/1", 0)
    seeds = {derive_seed(s, p, k) for s in (0, 1) for p in ("p/1", "p/2") for k in (0, 1)}
    assert len(seeds) == 8
    assert all(0 <= s < 2**31 for s in seeds)


def test_build_requests_is_seed_major():
    reqs = build_requests(parse_run(CFG), PROBLEMS, fake_prompt_ids)
    assert [r.key for r in reqs] == [
        ("p/1", 0, 0),
        ("p/2", 0, 0),
        ("p/3", 0, 0),
        ("p/1", 1, 0),
        ("p/2", 1, 0),
        ("p/3", 1, 0),
    ]
    assert reqs[0].sample_seed == derive_seed(0, "p/1", 0)
    assert reqs[0].prompt_ids == (151646, 7, 4)


def test_full_run_writes_outputs(tmp_path):
    summary = run(
        parse_run(CFG), FakeBackend(), PROBLEMS, fake_prompt_ids, run_dir=tmp_path, grader_workers=2
    )
    assert summary["n_done"] == summary["n_expected"] == 6
    assert summary["accuracy"] == pytest.approx(4 / 6)
    assert summary["truncation_rate"] == pytest.approx(2 / 6)
    assert summary["by_level"]["5"]["truncation_rate"] == 1.0
    assert summary["throughput"]["total_gen_tokens"] == 4 * 10 + 2 * 100
    assert summary["throughput"]["tok_per_s"] == pytest.approx(240 / 2.0)
    assert summary["memory"]["torch_peak_alloc_bytes"] == 1100
    assert summary["memory"]["torch_peak_alloc_seq_tokens"] == 103

    manifest = json.loads((tmp_path / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert len(manifest["sessions"]) == 1
    samples = [json.loads(x) for x in (tmp_path / SAMPLES).read_text(encoding="utf-8").splitlines()]
    assert {s["grade_status"] for s in samples} == {"ok"}
    assert json.loads((tmp_path / SUMMARY).read_text(encoding="utf-8"))["run_id"] == "p0-smoke-hf"


def test_stop_and_resume(tmp_path):
    cfg = parse_run(CFG)
    first = run(
        cfg,
        FakeBackend(),
        PROBLEMS,
        fake_prompt_ids,
        run_dir=tmp_path,
        stop_after_s=-1,
        grader_workers=2,
    )
    assert first["n_done"] == 0
    assert json.loads((tmp_path / MANIFEST).read_text(encoding="utf-8"))["status"] == "partial"

    backend = FakeBackend()
    second = run(cfg, backend, PROBLEMS, fake_prompt_ids, run_dir=tmp_path, grader_workers=2)
    assert second["n_done"] == 6
    manifest = json.loads((tmp_path / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert [s["n_todo"] for s in manifest["sessions"]] == [6, 6]

    # Nothing left: a third session generates nothing and does not load the model.
    idle = FakeBackend()
    run(cfg, idle, PROBLEMS, fake_prompt_ids, run_dir=tmp_path, grader_workers=2)
    assert idle.loaded == 0
    assert len(list(runinfo.read_jsonl(tmp_path / GENERATIONS))) == 6


def test_resume_rejects_other_config(tmp_path):
    run(
        parse_run(CFG), FakeBackend(), PROBLEMS, fake_prompt_ids, run_dir=tmp_path, grader_workers=2
    )
    other = parse_run({**CFG, "sampling": {**CFG["sampling"], "temperature": 0.7}})
    with pytest.raises(ValueError, match="different config"):
        run(other, FakeBackend(), PROBLEMS, fake_prompt_ids, run_dir=tmp_path)


def test_overrides_are_recorded():
    args = argparse.Namespace(limit=2, max_new_tokens=64)
    cfg, overrides = apply_overrides(parse_run(CFG), args)
    assert cfg.dataset.limit == 2
    assert cfg.sampling.max_new_tokens == 64
    assert overrides["dataset.limit"] == 2
    assert len(overrides["original_config_hash"]) == 64


def test_summarize_empty():
    assert summarize([], [], n_expected=4) == {"n_expected": 4, "n_done": 0}


def test_read_jsonl_skips_truncated_line(tmp_path):
    path = tmp_path / "x.jsonl"
    runinfo.append_jsonl(path, {"a": 1})
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"a": 2')
    assert list(runinfo.read_jsonl(path)) == [{"a": 1}]


class FakeTokenizer:
    bos_token_id = 1

    def __init__(self, ids):
        self.ids = ids

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "rendered"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": self.ids}


def test_prompt_token_ids_requires_one_bos():
    assert prompt_token_ids(FakeTokenizer([1, 5, 6]), "r1-math-v1", "q") == [1, 5, 6]
    with pytest.raises(ValueError, match="exactly one BOS"):
        prompt_token_ids(FakeTokenizer([1, 1, 5]), "r1-math-v1", "q")
    with pytest.raises(ValueError, match="exactly one BOS"):
        prompt_token_ids(FakeTokenizer([5, 6]), "r1-math-v1", "q")
