"""P2 generation and annotation drivers: sharding, chunked vLLM calls, merge, trace files."""

import json
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest
from test_smoke import CFG, PROBLEMS, FakeBackend, fake_prompt_ids

from bob.orchestration.annotate_run import (
    _sanitize,
    annotation_shard,
    parse_templates,
    resolve_samples_per_problem,
    select_traces,
    trace_name,
    write_trace,
)
from bob.orchestration.generate import merge, shard_dir, shard_problems
from bob.orchestration.registry import load_registry_entry, parse_run
from bob.orchestration.smoke import build_requests, run
from bob.orchestration.smoke_vllm import VLLMBackend


def test_shards_partition_problems():
    problems = list(range(23))
    parts = [shard_problems(problems, k, 4) for k in range(4)]
    assert sorted(x for p in parts for x in p) == problems
    assert parts[1][:3] == [1, 5, 9]
    with pytest.raises(ValueError):
        shard_problems(problems, 4, 4)


@pytest.mark.parametrize("run_id", ["p2-pilot-gen", "p2-math500-gen", "p2-aime-gen"])
def test_p2_registry_entries_load(run_id):
    cfg = load_registry_entry(run_id)
    assert cfg.backend == "vllm" and cfg.shards > 1
    assert cfg.sampling.temperature == 0.6 and cfg.sampling.top_p == 0.95


# Chunked vLLM backend with a fake engine ----------------------------------------------------


@dataclass
class _Completion:
    token_ids: list
    text: str
    finish_reason: str = "stop"


@dataclass
class _Output:
    prompt_token_ids: list
    outputs: list


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, params, use_tqdm=False):
        self.calls.append(len(prompts))
        return [
            _Output(p["prompt_token_ids"], [_Completion([5, 6, p["prompt_token_ids"][-1]], "x")])
            for p in prompts
        ]


@pytest.fixture
def fake_vllm(monkeypatch):
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = lambda **kw: kw
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)


def test_vllm_backend_chunks_and_keeps_token_ids(fake_vllm):
    cfg = parse_run({**CFG, "backend": "vllm"})
    reqs = build_requests(cfg, PROBLEMS, fake_prompt_ids)
    backend = VLLMBackend(cfg, chunk_size=4)
    backend.llm = FakeLLM()
    out = []
    stats = backend.generate(reqs, out.append, lambda: False)
    assert backend.llm.calls == [4, 2]
    assert stats["n_chunks"] == 2 and not stats["stopped_early"]
    assert [r["problem_id"] for r in out] == [r.problem.problem_id for r in reqs]
    assert out[0]["token_ids"] == [5, 6, out[0]["prompt_ids"][-1]]
    assert out[0]["prompt_ids"] == list(reqs[0].prompt_ids)


def test_vllm_backend_stops_between_chunks(fake_vllm):
    cfg = parse_run({**CFG, "backend": "vllm"})
    reqs = build_requests(cfg, PROBLEMS, fake_prompt_ids)
    backend = VLLMBackend(cfg, chunk_size=4)
    backend.llm = FakeLLM()
    out = []
    stats = backend.generate(reqs, out.append, lambda: True)
    assert backend.llm.calls == [4] and len(out) == 4 and stats["stopped_early"]


# Sharded run and merge ----------------------------------------------------------------------


def test_sharded_run_and_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("BOB_RUNS_DIR", str(tmp_path))
    cfg = parse_run({**CFG, "shards": 2})
    for k in range(2):
        d = shard_dir(cfg, "main", k)
        d.mkdir(parents=True)
        run(
            cfg,
            FakeBackend(),
            shard_problems(PROBLEMS, k, 2),
            fake_prompt_ids,
            run_dir=d,
            grader_workers=1,
            shard={"index": k, "count": 2},
        )
    s = merge(cfg, "main", PROBLEMS)
    assert s["n_expected"] == s["n_done"] == 6
    assert s["n_missing"] == 0 and s["n_duplicate"] == 0
    assert s["per_shard"] == {0: 4, 1: 2}
    manifest = json.loads((shard_dir(cfg, "main", 1) / "manifest.json").read_text("utf-8"))
    assert manifest["shard"] == {"index": 1, "count": 2}


# Annotation driver helpers ------------------------------------------------------------------


def test_select_traces_and_names():
    recs = [
        {"problem_id": "test/algebra/12.json", "seed": 0, "sample_idx": k, "gen_tokens": 9}
        for k in (3, 0, 5, 1)
    ]
    keep = select_traces(recs, samples_per_problem=4)
    assert [r["sample_idx"] for r in keep] == [0, 1, 3]
    assert trace_name(keep[0]) == "test_algebra_12.json__s0_k0"
    assert len(select_traces(recs, None)) == 4


def test_write_trace_is_complete(tmp_path):
    @dataclass
    class Ann:
        meta: dict
        checkpoints: list
        arrays: dict

    ann = Ann({"x": np.float32(1.5)}, [{"position": 3}], {"a": np.arange(4)})
    write_trace(tmp_path, "t", ann)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.json", "t.npz"]
    data = json.loads((tmp_path / "t.json").read_text("utf-8"))
    assert data == {"meta": {"x": 1.5}, "checkpoints": [{"position": 3}]}
    assert np.load(tmp_path / "t.npz")["a"].tolist() == [0, 1, 2, 3]


@pytest.mark.network
def test_pilot_and_aime_loaders():
    from collections import Counter

    from bob.data.loaders import load, load_math500, overlapping_ids

    pilot = load("pilot")
    assert len(pilot) == 300
    assert Counter(p.level for p in pilot) == {lv: 60 for lv in range(1, 6)}
    assert not overlapping_ids(pilot, load_math500())
    assert [p.problem_id for p in load("pilot")] == [p.problem_id for p in pilot]
    assert len(load("aime")) == 60


def test_annotation_shard_is_stable():
    names = [f"p{i}__s0_k{k}" for i in range(50) for k in range(4)]
    shards = {n: annotation_shard(n, 4) for n in names}
    assert set(shards.values()) == {0, 1, 2, 3}
    assert all(annotation_shard(n, 4) == shards[n] for n in reversed(names))


def test_parse_templates():
    assert parse_templates(None, "pilot") == ("deer", "dynasor")
    assert parse_templates(None, "math500") == ("deer",)
    assert parse_templates(" deer , dynasor", "aime") == ("deer", "dynasor")
    for bad in ("deer,foo", "forced", "", "deer,deer"):
        with pytest.raises(SystemExit):
            parse_templates(bad, "math500")


def test_sanitize_makes_strict_json():
    obj = _sanitize({"a": float("nan"), "b": [np.float32(2.0), float("inf")], "c": (1, None)})
    assert obj == {"a": None, "b": [2.0, None], "c": [1, None]}
    json.dumps(obj, allow_nan=False)


def test_samples_file_has_no_token_ids(tmp_path, fake_vllm):
    cfg = parse_run({**CFG, "backend": "vllm"})
    backend = VLLMBackend(cfg, chunk_size=4)
    backend.llm = FakeLLM()
    backend.load = lambda reqs: {}
    run(cfg, backend, PROBLEMS, fake_prompt_ids, run_dir=tmp_path, grader_workers=1)
    gens = [json.loads(x) for x in (tmp_path / "generations.jsonl").read_text("utf-8").splitlines()]
    samples = [json.loads(x) for x in (tmp_path / "samples.jsonl").read_text("utf-8").splitlines()]
    assert all("token_ids" in g for g in gens)
    assert not any("token_ids" in s or "prompt_ids" in s for s in samples)
    assert not (tmp_path / "samples.jsonl.tmp").exists()


def test_split_answer_counter():
    from bob.analysis.p2_audit import boxes, split_answer

    assert boxes(r"a \boxed{1} b \boxed{\frac{1}{2}}") == ["1", r"\frac{1}{2}"]
    assert split_answer(r"x</think> so \boxed{1} and \boxed{-2}")
    assert not split_answer(r"x</think> \boxed{3}. Final: \boxed{3}")
    assert not split_answer(r"\boxed{1} \boxed{2} no think close")


def test_resolve_samples_per_problem():
    assert resolve_samples_per_problem(None, "math500") == 4
    assert resolve_samples_per_problem(None, "aime") == 8
    assert resolve_samples_per_problem(None, "pilot") is None
    assert resolve_samples_per_problem(2, "aime") == 2
    with pytest.raises(SystemExit):
        resolve_samples_per_problem(0, "math500")
