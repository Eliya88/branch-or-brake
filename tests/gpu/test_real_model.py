"""T1, T2, T5 and T11 on the real model in bf16 (spec C.4, Gate G1). Run on a cluster GPU:

    slurm/submit.sh -- python -m pytest -q -s -m gpu tests/gpu

T1 and T5 use the first 20 problems of a fixed MATH-500 subset (P0 cached MATH-500).
Every test here also passes on the tiny CPU model (tests/test_engine.py). On the real
model, bf16 kernels are deterministic for a fixed batch shape, so T1 and T2 compare
exactly. T5 compares online decisions with replay of the annotation, whose forwards run in
other shapes, so up to 10% flipped traces are tolerated and every mismatch is printed. T5
runs two pre-freeze policies and the FREEZE-1 brake (`BRAKE_PICK`, with the `</think>`
gate), which is the replay-online check of row 7 and the P4 exit.
T11 in bf16 reports the median token at which a root trace decoded alone and decoded next
to other rows first differ (spec: document it, fp32 equality is the CPU test).
"""

import os
import random

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from transformers import AutoTokenizer

from bob.analysis.branch_grid import BRAKE_PICK
from bob.controller.policy import BrakeParams
from bob.data.prompts import prompt_token_ids
from bob.replay.replay import replay
from bob.runtime.hf import Runtime
from bob.runtime.online import OnlineConfig, OnlineEngine, OnlineRequest
from bob.signals.annotate import CANDIDATE_LAYERS, Annotator, AnnotatorConfig
from bob.signals.probe import Prober

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
EOS = 151643

pytestmark = pytest.mark.gpu

N_PROBLEMS = int(os.environ.get("BOB_GPU_N_PROBLEMS", "20"))


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@pytest.fixture(scope="module")
def rt(tok):
    return Runtime.from_pretrained(
        MODEL, REVISION, capture_layers=CANDIDATE_LAYERS, vocab_limit=len(tok)
    )


@pytest.fixture(scope="module")
def questions():
    from bob.data.loaders import load, select

    return [p.question for p in select(load("math500"), N_PROBLEMS, seed=0)]


def prompts(tok, questions):
    return [prompt_token_ids(tok, "r1-math-v1", q) for q in questions]


def test_t2_probe_restores_state_exactly(rt, tok, questions):
    ids = prompts(tok, questions)[0]
    batch = rt.new_batch()
    rt.prefill(batch, [ids], reserve=600)
    rng = random.Random(0)
    rt.extend(batch, [[rng.randrange(1000, 20000) for _ in range(300)]])
    n = batch.lengths()[0]
    ref_batch = rt.copy_prefixes(batch, [0], [n], reserve=8)
    ref = rt.logits(rt.decode_step(ref_batch, [42]).hidden[:, -1])
    prober = Prober(rt, tok, [EOS])
    for cut in (n - 200, n - 50, n):
        prober.answer(batch, [0], [cut], "deer", with_eat=True)
    assert batch.lengths() == [n]
    test_batch = rt.copy_prefixes(batch, [0], [n], reserve=8)
    got = rt.logits(rt.decode_step(test_batch, [42]).hidden[:, -1])
    assert torch.equal(ref, got)


def _greedy(rt, tok, questions, probe_all):
    cfg = OnlineConfig(temperature=0.0, max_new_tokens=600, drift_layer=21, probe_all=probe_all)
    eng = OnlineEngine(rt, tok, [EOS], cfg)
    reqs = [
        OnlineRequest(f"q{i}", 0, 0, i, tuple(p)) for i, p in enumerate(prompts(tok, questions))
    ]
    return eng.run(reqs, policy=None)


def test_t1_probes_do_not_change_decoding(rt, tok, questions):
    plain = _greedy(rt, tok, questions, False)
    probed = _greedy(rt, tok, questions, True)
    for a, b in zip(plain, probed, strict=True):
        assert a["gen_ids"] == b["gen_ids"]
    assert sum(c["probe"] is not None for r in probed for c in r["checkpoints"]) > 5


T5_POLICIES = {
    "k2_l0.9_nodrift": BrakeParams(stability_k=2, lambda_c=0.9, use_drift=False, probe_spacing=128),
    "k2_l0.9_drift": BrakeParams(stability_k=2, lambda_c=0.9, use_drift=True, probe_spacing=128),
    # Row 7 / P4 exit: T5 repeated with the FREEZE-1 brake (`</think>` gate included).
    "freeze1": BRAKE_PICK,
}


@pytest.mark.parametrize("policy", list(T5_POLICIES))
def test_t5_online_vs_replay(rt, tok, questions, policy):
    params = T5_POLICIES[policy]
    max_new = int(os.environ.get("BOB_T5_MAX_NEW", "4096"))
    eng = OnlineEngine(rt, tok, [EOS], OnlineConfig(max_new_tokens=max_new, drift_layer=21))
    reqs = [
        OnlineRequest(f"q{i}", 0, 0, 1000 + i, tuple(p))
        for i, p in enumerate(prompts(tok, questions))
    ]
    online = eng.run(reqs, policy=params)
    ann = Annotator(rt, tok, [EOS], AnnotatorConfig())
    # Decisions must match exactly. Probe token counts may drift by a few tokens:
    # online probes run batched with other rows, the annotator in its own micro-batches,
    # and bf16 greedy decoding diverges with batch composition (see T11).
    keys = ("stop_reason", "g_reason", "g_final", "answer")
    mismatched, probe_gaps = [], []
    probe_on = probe_rep = 0
    for req, on in zip(reqs, online, strict=True):
        a = ann.annotate(req.prompt_ids, on["gen_ids"], {"problem_id": req.problem_id})
        det = [c["position"] for c in a.checkpoints if c["is_detector"]]
        assert [c["position"] for c in on["checkpoints"]] == det[: len(on["checkpoints"])]
        rep = replay(a.meta, a.checkpoints, params, drift_layer=21, max_new_tokens=max_new)
        if any(rep[k] != on[k] for k in keys):
            mismatched.append({k: (on[k], rep[k]) for k in (*keys, "g_probe")})
        probe_on += on["g_probe"]
        probe_rep += rep["g_probe"]
        if rep["g_probe"] != on["g_probe"]:
            probe_gaps.append((on["g_probe"], rep["g_probe"]))
    print(f"T5 ({policy}) decision mismatches {len(mismatched)}/{len(reqs)}:", mismatched)
    print(f"T5 ({policy}) g_probe online {probe_on} replay {probe_rep} gaps:", probe_gaps)
    assert len(mismatched) <= len(reqs) // 10, mismatched
    assert abs(probe_on - probe_rep) <= 0.05 * max(probe_on, 1), (probe_on, probe_rep)
    assert all(abs(o - r) <= max(4, 0.15 * o) for o, r in probe_gaps), probe_gaps


def test_t11_bf16_divergence_is_reported(rt, tok, questions):
    """Root trace alone vs the same root decoded next to other rows (same seed)."""
    ps = prompts(tok, questions)
    cfg = OnlineConfig(max_new_tokens=1024, drift_layer=21)
    alone = OnlineEngine(rt, tok, [EOS], cfg).run(
        [OnlineRequest("q0", 0, 0, 77, tuple(ps[0]))], policy=None
    )[0]["gen_ids"]
    first_diff = []
    for k in range(1, 6):
        reqs = [OnlineRequest("q0", 0, 0, 77, tuple(ps[0]))] + [
            OnlineRequest(f"o{j}", 0, 0, 500 + j, tuple(ps[j])) for j in range(1, 1 + k)
        ]
        batched = OnlineEngine(rt, tok, [EOS], cfg).run(reqs, policy=None)[0]["gen_ids"]
        n = min(len(alone), len(batched))
        diff = next((i for i in range(n) if alone[i] != batched[i]), n)
        first_diff.append(diff)
    first_diff.sort()
    print(
        "T11 bf16 first divergent token with 1-5 neighbours:",
        first_diff,
        "median",
        first_diff[len(first_diff) // 2],
    )
    assert first_diff[0] > 0
