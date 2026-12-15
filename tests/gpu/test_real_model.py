"""T1, T2 and T5 on the real model in bf16 (spec C.4). Run on a cluster GPU:

    slurm/submit.sh -- python -m pytest -q -m gpu tests/gpu

Every test here also passes on the tiny CPU model (tests/test_engine.py). On the real
model, bf16 kernels are deterministic for a fixed batch shape, so T1 and T2 compare
exactly. T5 compares online decisions with replay of the annotation, whose probes run in
different batch shapes, so a small number of flipped probe answers is tolerated and
reported.
"""

import os
import random

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from transformers import AutoTokenizer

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

QUESTIONS = [
    "What is the remainder when 2^10 is divided by 7?",
    "Find the sum of all positive divisors of 36.",
    "If 3x + 5 = 20, what is x?",
]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@pytest.fixture(scope="module")
def rt(tok):
    return Runtime.from_pretrained(
        MODEL, REVISION, capture_layers=CANDIDATE_LAYERS, vocab_limit=len(tok)
    )


def prompts(tok):
    return [prompt_token_ids(tok, "r1-math-v1", q) for q in QUESTIONS]


def test_t2_probe_restores_state_exactly(rt, tok):
    ids = prompts(tok)[0]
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


def _greedy(rt, tok, probe_all):
    cfg = OnlineConfig(temperature=0.0, max_new_tokens=600, drift_layer=21, probe_all=probe_all)
    eng = OnlineEngine(rt, tok, [EOS], cfg)
    reqs = [OnlineRequest(f"q{i}", 0, 0, i, tuple(p)) for i, p in enumerate(prompts(tok))]
    return eng.run(reqs, policy=None)


def test_t1_probes_do_not_change_decoding(rt, tok):
    plain = _greedy(rt, tok, False)
    probed = _greedy(rt, tok, True)
    for a, b in zip(plain, probed, strict=True):
        assert a["gen_ids"] == b["gen_ids"]
    assert sum(c["probe"] is not None for r in probed for c in r["checkpoints"]) > 5


def test_t5_online_vs_replay(rt, tok):
    params = BrakeParams(stability_k=2, lambda_c=0.9, use_drift=False, probe_spacing=128)
    max_new = int(os.environ.get("BOB_T5_MAX_NEW", "4096"))
    eng = OnlineEngine(rt, tok, [EOS], OnlineConfig(max_new_tokens=max_new, drift_layer=21))
    reqs = [OnlineRequest(f"q{i}", 0, 0, 1000 + i, tuple(p)) for i, p in enumerate(prompts(tok))]
    online = eng.run(reqs, policy=params)
    ann = Annotator(rt, tok, [EOS], AnnotatorConfig())
    mismatched = []
    for req, on in zip(reqs, online, strict=True):
        a = ann.annotate(req.prompt_ids, on["gen_ids"], {"problem_id": req.problem_id})
        det = [c["position"] for c in a.checkpoints if c["is_detector"]]
        assert [c["position"] for c in on["checkpoints"]] == det[: len(on["checkpoints"])]
        rep = replay(a.meta, a.checkpoints, params, drift_layer=21, max_new_tokens=max_new)
        keys = ("stop_reason", "g_reason", "g_probe", "g_final", "answer")
        if any(rep[k] != on[k] for k in keys):
            mismatched.append({k: (on[k], rep[k]) for k in keys})
    print("T5 mismatches:", mismatched)
    assert len(mismatched) <= 1, mismatched
