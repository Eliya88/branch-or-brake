"""Probes, annotation, online loop and replay on a tiny random model (CPU, fp32).

Covers the CPU side of T1 (probes do not perturb decoding), T2 (probe leaves the cache
as it was), T4 (token accounting), T5 (online = replay from annotation) and T6
(controller purity). The tiny model's answers are noise, so T5 uses a stub prober whose
answer depends only on the prefix length: that tests the engine, detector, tracker and
accounting. tests/gpu/ repeats T1, T2 and T5 on the real model.
"""

import ast
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tiny_model import PADDED_VOCAB, REAL_VOCAB, reference_last_logits, tiny_qwen2

from bob.controller.policy import (
    Action,
    BrakeParams,
    BudgetState,
    ProbeView,
    SignalState,
    decide,
)
from bob.replay.replay import replay
from bob.runtime.hf import Runtime
from bob.runtime.online import OnlineConfig, OnlineEngine, OnlineRequest
from bob.signals.annotate import Annotator, AnnotatorConfig, _micro_batches
from bob.signals.checkpoints import DetectorConfig
from bob.signals.probe import Prober, ProbeResult, normalize_answer

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
EOS = 151643
LAYERS = (1, 3)
ATOL = 1e-4

pytestmark = pytest.mark.network  # needs the R1 tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@pytest.fixture(scope="module")
def model():
    return tiny_qwen2(vocab_size=PADDED_VOCAB, seed=1)


@pytest.fixture
def rt(model):
    return Runtime(model, capture_layers=LAYERS, vocab_limit=REAL_VOCAB)


def prompt(tokenizer, text="What is 2+3?"):
    from bob.data.prompts import prompt_token_ids

    return prompt_token_ids(tokenizer, "r1-math-v1", text)


def small_detector():
    return DetectorConfig(min_segment=8, interval=24)


# Probe unit pieces ------------------------------------------------------------------------


def test_annotation_driver_knows_every_template():
    from bob.orchestration.annotate_run import PROBE_TEMPLATES
    from bob.signals.probe import TEMPLATES

    assert set(PROBE_TEMPLATES) == set(TEMPLATES) - {"forced"}
    assert not TEMPLATES["forced"].checks_think_close


def test_normalize_answer():
    assert normalize_answer(r"\boxed{\dfrac{1}{2}}") == r"\frac{1}{2}"
    assert normalize_answer(r"\boxed{ 3 . }") == "3"
    assert normalize_answer(r"\boxed{90^\circ}") == "90"
    assert normalize_answer(None) is None


def test_micro_batches_respect_budget():
    groups = _micro_batches([10, 20, 30, 40, 50], per_row_extra=10, budget=100)
    assert groups == [[0, 1], [2, 3], [4]]
    assert _micro_batches([500], 10, 100) == [[0]]


def test_t2_probe_leaves_batch_unchanged(rt, model, tokenizer):
    ids = prompt(tokenizer) + [random.Random(0).randrange(100, 5000) for _ in range(40)]
    batch = rt.new_batch()
    rt.prefill(batch, [ids])
    prober = Prober(rt, tokenizer, [EOS])
    results, eat = prober.answer(batch, [0, 0], [len(ids) - 20, len(ids)], "deer", with_eat=True)
    assert len(results) == 2 and len(eat) == 2
    assert all(r.tokens >= 1 and r.prompt_tokens > 0 for r in results)
    assert batch.lengths() == [len(ids)]
    out = rt.decode_step(batch, [42])
    assert torch.allclose(
        rt.logits(out.hidden[:, -1])[0, :REAL_VOCAB],
        reference_last_logits(model, [*ids, 42])[:REAL_VOCAB],
        atol=ATOL,
    )


def test_probe_matches_from_scratch(rt, tokenizer):
    """A probe on a prefix copy equals the same probe on a freshly prefilled prefix."""
    ids = prompt(tokenizer) + [random.Random(1).randrange(100, 5000) for _ in range(30)]
    prober = Prober(rt, tokenizer, [EOS])
    full = rt.new_batch()
    rt.prefill(full, [ids])
    fresh = rt.new_batch()
    rt.prefill(fresh, [ids[:-10]])
    a, _ = prober.answer(full, [0], [len(ids) - 10], "deer")
    b, _ = prober.answer(fresh, [0], [len(ids) - 10], "deer")
    assert a[0].generated == b[0].generated
    assert a[0].tokens == b[0].tokens


# T1: probes do not perturb decoding -------------------------------------------------------


def _greedy_run(rt, tokenizer, probe_all):
    cfg = OnlineConfig(
        temperature=0.0,
        max_new_tokens=80,
        drift_layer=3,
        detector=small_detector(),
        probe_all=probe_all,
    )
    eng = OnlineEngine(rt, tokenizer, [EOS], cfg)
    reqs = [
        OnlineRequest(f"p{i}", 0, 0, 100 + i, tuple(prompt(tokenizer, q)))
        for i, q in enumerate(["What is 2+3?", "Find x if 2x = 10."])
    ]
    return eng.run(reqs, policy=None)


def test_t1_probes_do_not_perturb_greedy_decoding(rt, tokenizer):
    plain = _greedy_run(rt, tokenizer, probe_all=False)
    probed = _greedy_run(rt, tokenizer, probe_all=True)
    for a, b in zip(plain, probed, strict=True):
        assert a["gen_ids"] == b["gen_ids"]
        assert [c["position"] for c in a["checkpoints"]] == [
            c["position"] for c in b["checkpoints"]
        ]
    assert sum(c["probe"] is not None for r in probed for c in r["checkpoints"]) > 0


# T4: accounting ----------------------------------------------------------------------------


def test_t4_token_accounting(rt, tokenizer):
    for r in _greedy_run(rt, tokenizer, probe_all=False):
        assert r["g_reason"] + r["g_final"] >= len(r["gen_ids"]) or r["stop_reason"] == "brake"
        assert r["total_generated"] == r["g_reason"] + r["g_probe"] + r["g_final"]
        if r["stop_reason"] == "eos":
            assert r["g_reason"] + r["g_final"] == len(r["gen_ids"])
        assert len(r["entropy"]) == len(r["gen_ids"])


# T5: online brake-only = replay of its annotation ----------------------------------------


class StubProber(Prober):
    """Answers depend only on the prefix length: '7' once the prefix is long enough."""

    def __init__(self, *args, settle_at, **kwargs):
        super().__init__(*args, **kwargs)
        self.settle_at = settle_at

    def answer(self, batch, rows, lengths, template_id="deer", with_eat=False):
        out = []
        for n in lengths:
            if template_id == "forced":
                ans = r"\boxed{0}"
            elif n >= self.settle_at:
                ans = r"\boxed{7}"
            else:
                ans = rf"\boxed{{{n}}}"
            out.append(
                ProbeResult(
                    template_id=template_id,
                    generated=ans[len(r"\boxed") :],
                    answer=ans,
                    normalized=normalize_answer(ans),
                    conf_geo=0.99 if n >= self.settle_at else 0.5,
                    conf_min=0.9,
                    hedge=False,
                    think_close=False,
                    answer_tokens=3,
                    tokens=5,
                    prompt_tokens=6,
                )
            )
        return out, ([1.0] * len(lengths) if with_eat else None)


@pytest.mark.parametrize("settle_offset", [60, 400])
def test_t5_online_equals_replay_of_annotation(rt, tokenizer, settle_offset):
    p = prompt(tokenizer)
    params = BrakeParams(stability_k=2, lambda_c=0.95, use_drift=False, probe_spacing=20)
    max_new = 150
    cfg = OnlineConfig(
        temperature=1.0, top_p=1.0, max_new_tokens=max_new, drift_layer=3, detector=small_detector()
    )
    eng = OnlineEngine(rt, tokenizer, [EOS], cfg)
    eng.prober = StubProber(rt, tokenizer, [EOS], settle_at=len(p) + settle_offset)
    (online,) = eng.run([OnlineRequest("p0", 0, 0, 1234, tuple(p))], policy=params)

    ann = Annotator(
        rt,
        tokenizer,
        [EOS],
        AnnotatorConfig(layers=LAYERS, grid=16, detector=small_detector(), cached_token_cap=5000),
    )
    ann.prober = StubProber(rt, tokenizer, [EOS], settle_at=len(p) + settle_offset)
    a = ann.annotate(p, online["gen_ids"], {"problem_id": "p0", "seed": 0, "sample_idx": 0})

    # Same detector boundaries as online (second half of T5).
    online_pos = [c["position"] for c in online["checkpoints"]]
    ann_pos = [c["position"] for c in a.checkpoints if c["is_detector"]]
    assert online_pos == ann_pos[: len(online_pos)]

    rep = replay(a.meta, a.checkpoints, params, drift_layer=3, max_new_tokens=max_new)
    for key in ("stop_reason", "answer", "g_reason", "g_probe", "g_final", "n_probes"):
        assert rep[key] == online[key], key
    if settle_offset == 60:
        assert online["stop_reason"] == "brake"
    else:
        assert online["stop_reason"] in ("budget", "budget_forced", "eos")

    # Replay from the online log itself gives the same result too.
    meta = {**a.meta}
    rep2 = replay(meta, online["checkpoints"], params, drift_layer=3, max_new_tokens=max_new)
    assert rep2["g_reason"] == online["g_reason"] and rep2["answer"] == online["answer"]


def test_annotation_shapes_and_drift(rt, tokenizer):
    p = prompt(tokenizer)
    gen = [random.Random(3).randrange(100, 5000) for _ in range(70)] + [EOS]
    ann = Annotator(
        rt,
        tokenizer,
        [EOS],
        AnnotatorConfig(
            layers=LAYERS, grid=16, detector=small_detector(), templates=("deer", "dynasor")
        ),
    )
    a = ann.annotate(p, gen)
    arr = a.arrays
    assert len(arr["entropy"]) == len(gen) == len(arr["conf"]) == len(arr["logprob"])
    assert arr["seg_sums"].shape == (len(arr["seg_bounds"]), len(LAYERS), 64)
    assert int(arr["seg_counts"].sum()) == len(gen)
    positions = [c["position"] for c in a.checkpoints]
    assert positions == sorted(set(positions))
    assert all(set(c["probes"]) == {"deer", "dynasor"} for c in a.checkpoints)
    assert all(c["eat"] is not None for c in a.checkpoints)
    assert a.meta["finished"] and a.meta["forced"] is None
    # Segment statistics follow detector segments, grid-only points their last grid span.
    prev = 0
    first = True
    for c in a.checkpoints:
        if c["is_detector"]:
            assert c["segment_tokens"] == c["position"] - prev
            assert (c["drift"]["1"] is None) == first
            prev, first = c["position"], False
        else:
            assert c["segment_tokens"] == min(16, c["position"])
    # The P2 audit's schema check accepts it, and catches a broken one.
    from bob.analysis.p2_audit import validate_trace

    data = {"meta": a.meta, "checkpoints": a.checkpoints}
    assert validate_trace(data, arr) == []
    assert validate_trace(data, {**arr, "entropy": arr["entropy"][:-1]})
    # Logprob of generated token 0 equals the prompt's last-position distribution.
    ref = reference_last_logits(rt.model, p).clone()
    ref[REAL_VOCAB:] = float("-inf")
    lp = torch.log_softmax(ref, -1)[gen[0]]
    assert abs(float(lp) - float(arr["logprob"][0])) < 1e-3


# T6: controller purity ----------------------------------------------------------------------


def test_t6_decide_is_pure():
    params = BrakeParams(stability_k=2, lambda_c=0.9)
    state = SignalState(
        position=300,
        detected_at=301,
        probed=True,
        probe=ProbeView("7", True, 0.95, False),
        stability=2,
        drift=0.01,
        drift_stall=0,
    )
    first = decide(state, BudgetState(500), params)
    assert all(decide(state, BudgetState(500), params) == first for _ in range(5))
    assert first.action is Action.BRAKE
    weak = SignalState(**{**state.__dict__, "probe": ProbeView("7", True, 0.5, False)})
    assert decide(weak, BudgetState(500), params).action is Action.CONTINUE


def test_t6_controller_never_imports_labels():
    root = Path(__file__).resolve().parents[1] / "src" / "bob" / "controller"
    banned = ("bob.grading", "bob.replay", "bob.analysis", "math_verify")
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                assert not n.startswith(banned), f"{path.name} imports {n}"
