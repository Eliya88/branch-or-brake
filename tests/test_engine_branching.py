"""Branch-or-Brake and EAGer-style online on a tiny random model (CPU, fp32).

T3 (fork independence: every branch's token distributions equal a from-scratch forward of
its own sequence), T4 (token conservation over the tree), T11 (the root trajectory with
branching equals the same seed without branching), the branch caps, pruning, the problem
cap and eviction of a problem with several branches. The tiny model's answers are noise,
so probes come from a stub whose answer depends only on the prefix length.
"""

import pytest

torch = pytest.importorskip("torch")

from tiny_model import PADDED_VOCAB, REAL_VOCAB, reference_last_logits, tiny_qwen2

from bob.controller.baselines import EagerParams
from bob.controller.policy import BrakeParams, BranchParams
from bob.runtime.hf import GROWTH_SLACK, Runtime
from bob.runtime.online import OnlineConfig, OnlineEngine, OnlineRequest
from bob.signals.checkpoints import DetectorConfig
from bob.signals.probe import Prober, ProbeResult, normalize_answer
from bob.signals.tokenstats import entropy

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
EOS = 151643

pytestmark = pytest.mark.network  # needs the R1 tokenizer

BRAKE = BrakeParams(stability_k=2, lambda_c=0.95, use_drift=False, probe_spacing=16)
ALWAYS = BranchParams(
    tau_h=-1.0, lambda_low=0.9, b_max=3, n_new=2, max_total_branches=5, cooldown=1, r_min=0
)


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@pytest.fixture(scope="module")
def model():
    return tiny_qwen2(vocab_size=PADDED_VOCAB, seed=1)


@pytest.fixture
def rt(model):
    return Runtime(model, capture_layers=(1, 3), vocab_limit=REAL_VOCAB)


def prompt(tokenizer, text="What is 2+3?"):
    from bob.data.prompts import prompt_token_ids

    return prompt_token_ids(tokenizer, "r1-math-v1", text)


class StubProber(Prober):
    """'7' at confidence 0.99 once the prefix reaches `settle_at`, else a changing answer."""

    def __init__(self, *args, settle_at, **kwargs):
        super().__init__(*args, **kwargs)
        self.settle_at = settle_at
        self.calls: list[list[int]] = []  # prefix lengths of each answer() call

    def answer(self, batch, rows, lengths, template_id="deer", with_eat=False):
        self.calls.append(list(lengths))
        out = []
        for n in lengths:
            settled = n >= self.settle_at and template_id != "forced"
            ans = r"\boxed{7}" if settled else rf"\boxed{{{n % 3}}}"
            out.append(
                ProbeResult(
                    template_id=template_id,
                    generated=ans[len(r"\boxed") :],
                    answer=ans,
                    normalized=normalize_answer(ans),
                    conf_geo=0.99 if settled else 0.5,
                    conf_min=0.5,
                    hedge=False,
                    think_close=False,
                    answer_tokens=3,
                    tokens=5,
                    prompt_tokens=6,
                )
            )
        return out, ([1.0] * len(lengths) if with_eat else None)


def engine(rt, tokenizer, settle_at=10**9, temperature=1.0, **cfg):
    cfg.setdefault("max_new_tokens", 120)
    config = OnlineConfig(
        temperature=temperature,
        top_p=1.0,
        drift_layer=3,
        detector=DetectorConfig(min_segment=8, interval=24),
        **cfg,
    )
    eng = OnlineEngine(rt, tokenizer, [EOS], config)
    eng.prober = StubProber(rt, tokenizer, [EOS], settle_at=settle_at)
    return eng


def requests(tokenizer, n=1):
    qs = ["What is 2+3?", "Find x if 2x = 10.", "What is 7*6?"]
    return [
        OnlineRequest(f"p{i}", 0, 0, 1234 + i, tuple(prompt(tokenizer, qs[i]))) for i in range(n)
    ]


def max_concurrent(branches):
    ends = [len(b["gen_ids"]) for b in branches]
    top = max(ends)
    return max(
        sum(b["fork_len"] < t <= e for b, e in zip(branches, ends, strict=True))
        for t in range(1, top + 1)
    )


def check_tree(res):
    """T4 over the tree, plus the structural invariants every result must keep."""
    bs = res["branches"]
    assert [b["branch_id"] for b in bs] == list(range(len(bs)))
    for b in bs[1:]:
        parent = bs[b["parent_id"]]
        assert b["parent_id"] < b["branch_id"]
        assert b["gen_ids"][: b["fork_len"]] == parent["gen_ids"][: b["fork_len"]]
        assert len(parent["gen_ids"]) >= b["fork_len"]
    for b in bs:
        sampled = len(b["gen_ids"]) - b["fork_len"]
        own = b["g_reason"] + b["g_final"] - b["forced_tokens"]
        if b["stop_reason"] == "brake":
            assert 0 < own <= sampled
        else:
            assert own == sampled
    for k in ("g_reason", "g_probe", "g_final", "n_probes"):
        assert res[k] == sum(b[k] for b in bs)
    assert res["total_generated"] == res["g_reason"] + res["g_probe"] + res["g_final"]
    assert res["n_branches"] == len(bs)


def test_branching_respects_caps_and_conserves_tokens(rt, tokenizer):
    eng = engine(rt, tokenizer)
    (res,) = eng.run(requests(tokenizer), policy=BRAKE, branch=ALWAYS)
    check_tree(res)
    bs = res["branches"]
    assert 1 < len(bs) <= ALWAYS.max_total_branches
    assert max_concurrent(bs) <= ALWAYS.b_max
    for b in bs[1:]:
        assert b["fork_rule"] == "branch"
        rec = [c for c in bs[b["parent_id"]]["checkpoints"] if c["decision"] == "branch"]
        assert b["fork_checkpoint"] in {c["checkpoint_idx"] for c in rec}
    assert res["stop_reason"] == "vote"
    assert res["vote"]["n_ballots"] == sum(b["answer"] is not None for b in bs)


def test_t3_every_branch_matches_a_fresh_forward(rt, model, tokenizer):
    eng = engine(rt, tokenizer)
    (req,) = requests(tokenizer)
    (res,) = eng.run([req], policy=BRAKE, branch=ALWAYS)
    checked = 0
    for b in res["branches"][1:]:
        n = len(b["gen_ids"])
        for j in sorted({b["fork_len"], (b["fork_len"] + n) // 2, n - 1}):
            if j >= n:
                continue
            ref = reference_last_logits(model, list(req.prompt_ids) + b["gen_ids"][:j]).clone()
            ref[REAL_VOCAB:] = float("-inf")
            assert abs(float(entropy(ref)) - float(b["entropy"][j])) < 1e-3
            checked += 1
    assert checked > 0


def test_t11_root_trajectory_unchanged_by_branching(rt, tokenizer):
    reqs = requests(tokenizer)
    settle = len(reqs[0].prompt_ids) + 70
    plain = engine(rt, tokenizer, settle_at=settle).run(reqs, policy=BRAKE)[0]
    eng = engine(rt, tokenizer, settle_at=settle, problem_cap=10**6)
    tree = eng.run(reqs, policy=BRAKE, branch=ALWAYS)[0]
    root = tree["branches"][0]
    assert tree["n_branches"] > 1
    assert root["gen_ids"] == plain["gen_ids"]
    assert root["stop_reason"] == plain["stop_reason"] == "brake"
    assert root["g_reason"] == plain["g_reason"]


def test_pruning_never_removes_the_last_branch(rt, tokenizer):
    params = BranchParams(**{**ALWAYS.__dict__, "prune_s": 1e9, "prune_window": 8})
    (res,) = engine(rt, tokenizer).run(requests(tokenizer), policy=BRAKE, branch=params)
    check_tree(res)
    bs = res["branches"]
    pruned = [b for b in bs if b["stop_reason"] == "pruned"]
    assert pruned and len(pruned) < len(bs)
    assert all(len(b["gen_ids"]) - b["fork_len"] >= 8 and b["answer"] is None for b in pruned)
    assert res["n_pruned"] == len(pruned)
    assert res["vote"]["n_ballots"] <= len(bs) - len(pruned)


def test_problem_cap_stops_every_branch(rt, tokenizer):
    eng = engine(rt, tokenizer, max_new_tokens=200, problem_cap=150)
    (res,) = eng.run(requests(tokenizer), policy=BRAKE, branch=ALWAYS)
    check_tree(res)
    bs = res["branches"]
    assert any(b.get("cap") == "problem" for b in bs)
    assert all(b["stop_reason"] in ("budget", "budget_forced", "brake", "eos") for b in bs)
    charged = sum(b["g_reason"] + b["g_final"] - b["forced_tokens"] + b["g_probe"] for b in bs)
    assert charged <= 150 + len(bs) * 6  # the step that crosses the cap, plus its probes


def test_children_start_their_own_brake_evidence(rt, tokenizer):
    # Settles early, so the root is stable when it forks. A child that inherited that
    # stability could brake on its first own probe. It needs K probes of its own.
    reqs = requests(tokenizer)
    settle = len(reqs[0].prompt_ids) + 20
    eng = engine(rt, tokenizer, settle_at=settle, max_new_tokens=200, problem_cap=10**6)
    (res,) = eng.run(reqs, policy=BRAKE, branch=ALWAYS)
    check_tree(res)
    children = res["branches"][1:]
    assert children
    for b in children:
        own = [
            c for c in b["checkpoints"] if c["position"] > b["fork_len"] and c["probe"] is not None
        ]
        if b["stop_reason"] == "brake":
            assert len(own) >= BRAKE.stability_k
        first = next((c for c in b["checkpoints"] if c["position"] > b["fork_len"]), None)
        if first is not None and first["probe"] is not None:
            assert first["stability"] <= 1
    for b in res["branches"]:
        assert b["own_group_conf"] is None or isinstance(b["own_group_conf"], float)


def test_own_group_conf_vote(rt, tokenizer):
    params = BranchParams(**{**ALWAYS.__dict__, "vote_weight": "own_group_conf"})
    (res,) = engine(rt, tokenizer).run(requests(tokenizer), policy=BRAKE, branch=params)
    check_tree(res)
    weights = res["vote"]["weights"]
    for b in res["branches"]:
        if b["normalized"] is not None and b["stop_reason"] != "pruned":
            assert b["own_group_conf"] >= 0
    assert weights


def test_root_cooldown_blocks_the_first_probes(rt, tokenizer):
    params = BranchParams(**{**ALWAYS.__dict__, "cooldown": 2, "root_cooldown": True})
    (res,) = engine(rt, tokenizer).run(requests(tokenizer), policy=BRAKE, branch=params)
    check_tree(res)
    root = res["branches"][0]
    probed = [c for c in root["checkpoints"] if c["probe"] is not None]
    assert len(probed) >= 2
    assert probed[0]["decision"] != "branch"  # waits for the 2nd probe
    assert probed[1]["decision"] == "branch"
    free = BranchParams(**{**ALWAYS.__dict__, "cooldown": 2})
    (ref,) = engine(rt, tokenizer).run(requests(tokenizer), policy=BRAKE, branch=free)
    first = next(c for c in ref["branches"][0]["checkpoints"] if c["probe"] is not None)
    assert first["decision"] == "branch"  # no root cooldown: forks at the first probe


def test_eager_forks_up_to_m_and_votes_unweighted(rt, tokenizer):
    eager = EagerParams(theta=-1.0, max_sequences=4)
    (res,) = engine(rt, tokenizer, max_new_tokens=60).run(
        requests(tokenizer), policy=None, eager=eager
    )
    check_tree(res)
    bs = res["branches"]
    assert len(bs) == 4
    assert all(b["fork_rule"] == "eager" for b in bs[1:])
    assert all(b["n_probes"] == 0 for b in bs)
    assert sum(res["vote"]["weights"].values()) == res["vote"]["n_ballots"]


def test_eager_concurrency_cap(rt, tokenizer):
    # max_concurrent 1: the root alone is decoding, so it never forks.
    one = EagerParams(theta=-1.0, max_sequences=4, max_concurrent=1)
    (res,) = engine(rt, tokenizer, max_new_tokens=40).run(
        requests(tokenizer), policy=None, eager=one
    )
    assert res["n_branches"] == 1
    # The AIME shape: 2 decoding at once, 3 in total, ties by group confidence.
    two = EagerParams(theta=-1.0, max_sequences=3, max_concurrent=2, tie_break="group_conf")
    (res,) = engine(rt, tokenizer, max_new_tokens=40).run(
        requests(tokenizer), policy=None, eager=two
    )
    check_tree(res)
    assert 2 <= res["n_branches"] <= 3


def test_eviction_of_a_branching_problem(rt, tokenizer):
    reqs = requests(tokenizer, n=2)
    roomy = engine(rt, tokenizer, temperature=0.0, max_new_tokens=60)
    ref = roomy.run(reqs, policy=BRAKE, branch=ALWAYS)
    reserve = roomy.prober.reserve_for(["deer"])
    width = max(len(r.prompt_ids) for r in reqs)
    tight = engine(
        rt,
        tokenizer,
        temperature=0.0,
        max_new_tokens=60,
        cached_token_cap=2 * (width + 30 + GROWTH_SLACK) + reserve,
    )
    out = tight.run(reqs, policy=BRAKE, branch=ALWAYS)
    assert sum(r["recomputed_tokens"] for r in out) > 0
    for a, b in zip(ref, out, strict=True):
        check_tree(b)
        assert [x["gen_ids"] for x in a["branches"]] == [x["gen_ids"] for x in b["branches"]]
        assert a["answer"] == b["answer"]


def test_eager_eviction_does_not_refork_the_same_token(rt, tokenizer):
    # Every token is eligible (theta -1), so forks happen in the first steps. A problem
    # evicted right after its EAGer fork comes back with the same logits and must not fork
    # again on that token: the trees match a run that never evicts.
    reqs = requests(tokenizer, n=2)
    eager = EagerParams(theta=-1.0, max_sequences=4)
    roomy = engine(rt, tokenizer, temperature=0.0, max_new_tokens=40)
    ref = roomy.run(reqs, policy=None, eager=eager)
    reserve = roomy.prober.reserve_for(["deer"])
    width = max(len(r.prompt_ids) for r in reqs)
    tight = engine(
        rt,
        tokenizer,
        temperature=0.0,
        max_new_tokens=40,
        cached_token_cap=3 * (width + 10 + GROWTH_SLACK) + reserve,
    )
    out = tight.run(reqs, policy=None, eager=eager)
    assert sum(r["recomputed_tokens"] for r in out) > 0
    for a, b in zip(ref, out, strict=True):
        check_tree(b)
        assert [(x["parent_id"], x["fork_len"]) for x in a["branches"]] == [
            (x["parent_id"], x["fork_len"]) for x in b["branches"]
        ]
        assert [x["gen_ids"] for x in a["branches"]] == [x["gen_ids"] for x in b["branches"]]


def test_probe_micro_batches_and_on_result(rt, tokenizer):
    reqs = requests(tokenizer, n=3)
    whole = engine(rt, tokenizer, temperature=0.0)
    ref = whole.run(reqs, policy=BRAKE, branch=ALWAYS)
    assert max(len(c) for c in whole.prober.calls) > 1  # several probes shared a step
    cap = max(len(r.prompt_ids) for r in reqs) + 40
    split = engine(rt, tokenizer, temperature=0.0, probe_token_cap=cap)
    seen = []
    out = split.run(reqs, policy=BRAKE, branch=ALWAYS, on_result=seen.append)
    for lengths in split.prober.calls:
        assert len(lengths) == 1 or sum(lengths) <= cap
    assert sorted(r["problem_id"] for r in seen) == [r.problem_id for r in reqs]
    assert all(any(s is o for s in seen) for o in out)
    for a, b in zip(ref, out, strict=True):
        assert [x["gen_ids"] for x in a["branches"]] == [x["gen_ids"] for x in b["branches"]]
        assert [x["checkpoints"] for x in a["branches"]] == [
            x["checkpoints"] for x in b["branches"]
        ]
