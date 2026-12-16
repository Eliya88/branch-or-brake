"""Runtime wrapper (spec module 1): batching, fork (T3), crop (T2 at cache level), RNG (T11).

Runs on CPU in fp32 with a tiny random Qwen2, so no GPU or weights are needed. The same
properties are checked on the real model on a GPU by tests/gpu/.
"""

import random

import pytest

torch = pytest.importorskip("torch")

from tiny_model import reference_last_logits, tiny_qwen2

from bob.runtime.hf import Runtime, make_generator, sample_token

ATOL = 1e-4


@pytest.fixture(scope="module")
def model():
    return tiny_qwen2()


@pytest.fixture
def rt(model):
    return Runtime(model, capture_layers=(1, 3))


def rand_ids(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1, 500) for _ in range(n)]


def last_logits(rt, out):
    return rt.logits(out.hidden[:, -1])


def test_prefill_and_decode_match_plain_forward(rt, model):
    prompt = rand_ids(37, 0)
    batch = rt.new_batch()
    h = rt.prefill(batch, [prompt], chunk=8)
    assert torch.allclose(rt.logits(h)[0], reference_last_logits(model, prompt), atol=ATOL)
    seq = list(prompt)
    for tok in rand_ids(10, 1):
        out = rt.decode_step(batch, [tok])
        seq.append(tok)
        assert torch.allclose(last_logits(rt, out)[0], reference_last_logits(model, seq), atol=ATOL)
    assert batch.lengths() == [len(seq)]


def test_batched_rows_of_different_lengths(rt, model):
    prompts = [rand_ids(n, n) for n in (5, 23, 11)]
    batch = rt.new_batch()
    h = rt.prefill(batch, prompts)
    for i, p in enumerate(prompts):
        assert torch.allclose(rt.logits(h)[i], reference_last_logits(model, p), atol=ATOL)
    seqs = [list(p) for p in prompts]
    for step in range(6):
        toks = rand_ids(3, 100 + step)
        out = rt.decode_step(batch, toks)
        logits = last_logits(rt, out)
        for i, s in enumerate(seqs):
            s.append(toks[i])
            assert torch.allclose(logits[i], reference_last_logits(model, s), atol=ATOL)
    assert batch.lengths() == [len(s) for s in seqs]
    assert batch.cached_tokens() == 3 * max(len(s) for s in seqs)


def test_rows_added_mid_decode(rt, model):
    batch = rt.new_batch()
    a = rand_ids(20, 2)
    rt.prefill(batch, [a])
    for t in rand_ids(5, 3):
        rt.decode_step(batch, [t])
        a.append(t)
    b = rand_ids(40, 4)  # longer than row a: row a gets more left padding
    rt.prefill(batch, [b])
    out = rt.decode_step(batch, [7, 8])
    logits = last_logits(rt, out)
    assert torch.allclose(logits[0], reference_last_logits(model, [*a, 7]), atol=ATOL)
    assert torch.allclose(logits[1], reference_last_logits(model, [*b, 8]), atol=ATOL)


def test_t3_fork_independence(rt, model):
    prompt = rand_ids(30, 5)
    batch = rt.new_batch()
    rt.prefill(batch, [prompt])
    (child,) = rt.fork(batch, 0, 1)
    assert child == 1
    parent_seq, child_seq = list(prompt), list(prompt)
    for step in range(8):
        pt, ct = rand_ids(2, 200 + step)
        out = rt.decode_step(batch, [pt, ct])
        parent_seq.append(pt)
        child_seq.append(ct)
        logits = last_logits(rt, out)
        assert torch.allclose(logits[0], reference_last_logits(model, parent_seq), atol=ATOL)
        assert torch.allclose(logits[1], reference_last_logits(model, child_seq), atol=ATOL)
    # Freeing the child leaves the parent intact.
    rt.free(batch, [1])
    out = rt.decode_step(batch, [9])
    assert torch.allclose(
        last_logits(rt, out)[0], reference_last_logits(model, [*parent_seq, 9]), atol=ATOL
    )


def test_crop_restores_length_and_logits(rt, model):
    prompt = rand_ids(25, 6)
    batch = rt.new_batch()
    rt.prefill(batch, [prompt, rand_ids(12, 7)])
    before = batch.lengths()
    rt.extend(batch, [rand_ids(6, 8), rand_ids(6, 9)])
    rt.crop(batch, 6)
    assert batch.lengths() == before
    out = rt.decode_step(batch, [3, 4])
    assert torch.allclose(
        last_logits(rt, out)[0], reference_last_logits(model, [*prompt, 3]), atol=ATOL
    )


def test_crop_row_only_touches_that_row(rt, model):
    a, b = rand_ids(18, 10), rand_ids(9, 11)
    batch = rt.new_batch()
    rt.prefill(batch, [a, b])
    extra = [rand_ids(4, 12), rand_ids(4, 13)]
    rt.extend(batch, extra)
    rt.crop_row(batch, 0, 4)
    assert batch.lengths() == [len(a), len(b) + 4]
    out = rt.decode_step(batch, [5, 6])
    logits = last_logits(rt, out)
    assert torch.allclose(logits[0], reference_last_logits(model, [*a, 5]), atol=ATOL)
    assert torch.allclose(logits[1], reference_last_logits(model, [*b, *extra[1], 6]), atol=ATOL)


def test_copy_prefixes_leaves_source_untouched(rt, model):
    a, b = rand_ids(30, 14), rand_ids(16, 15)
    batch = rt.new_batch()
    rt.prefill(batch, [a, b])
    probe = rt.copy_prefixes(batch, [0, 0, 1], [10, 30, 16], reserve=8)
    assert probe.lengths() == [10, 30, 16]
    tail = [11, 12, 13]
    out = rt.extend(probe, [tail] * 3)
    logits = last_logits(rt, out)
    for j, src in enumerate([a[:10], a, b]):
        assert torch.allclose(logits[j], reference_last_logits(model, [*src, *tail]), atol=ATOL)
    # The source rows still continue exactly as before.
    out = rt.decode_step(batch, [1, 2])
    logits = last_logits(rt, out)
    assert torch.allclose(logits[0], reference_last_logits(model, [*a, 1]), atol=ATOL)
    assert torch.allclose(logits[1], reference_last_logits(model, [*b, 2]), atol=ATOL)


def test_select_and_compact(rt, model):
    prompts = [rand_ids(n, 20 + n) for n in (40, 8, 12)]
    batch = rt.new_batch()
    rt.prefill(batch, prompts)
    rt.select(batch, [2, 1])
    assert batch.lengths() == [12, 8]
    assert batch.width == 12  # the 40-token row is gone, so its columns were dropped
    out = rt.decode_step(batch, [1, 2])
    logits = last_logits(rt, out)
    assert torch.allclose(logits[0], reference_last_logits(model, [*prompts[2], 1]), atol=ATOL)
    assert torch.allclose(logits[1], reference_last_logits(model, [*prompts[1], 2]), atol=ATOL)


def test_long_prefill_allocates_exact_length(rt):
    # The first 256-token chunk allocates 512 columns. Without the exact reservation the
    # later chunks would grow the buffer to 768.
    prompt = rand_ids(600, 40)
    batch = rt.new_batch()
    rt.prefill(batch, [prompt], chunk=256, reserve=5)
    assert all(layer._k.shape[2] == 605 for layer in batch._layers())
    plain = rt.new_batch()
    rt.prefill(plain, [prompt], chunk=256)
    assert all(layer._k.shape[2] == 600 for layer in plain._layers())


def test_growth_slack_is_bounded(rt):
    from bob.runtime.hf import GROWTH_SLACK

    batch = rt.new_batch()
    rt.prefill(batch, [rand_ids(1500, 43), rand_ids(900, 44)])
    assert batch.allocated_tokens() == batch.cached_tokens() == 2 * 1500
    for t in rand_ids(40, 45):  # the first step grows by 256 columns, not 750
        rt.decode_step(batch, [t, t])
        caps = {layer._k.shape[2] for layer in batch._layers()}
        assert len(caps) == 1
        cap = caps.pop()
        assert batch.width <= cap <= batch.width + GROWTH_SLACK
        assert batch.allocated_tokens() == 2 * cap
    assert cap == 1792  # 1500 + 256, rounded up to a multiple of 256


def test_compact_keeps_reserved_columns(rt, model):
    a, b = rand_ids(30, 41), rand_ids(10, 42)
    batch = rt.new_batch()
    rt.prefill(batch, [a, b])
    probe = rt.copy_prefixes(batch, [0, 1], [30, 10], reserve=8)
    rt.select(probe, [1])  # the long row goes, 20 pad columns are dropped
    caps = {layer._k.shape[2] for layer in probe._layers()}
    assert caps == {18} and probe.width == 10
    buffers = [layer._k for layer in probe._layers()]
    out = rt.decode_step(probe, [7])
    assert all(layer._k is buf for layer, buf in zip(probe._layers(), buffers, strict=True))
    assert torch.allclose(last_logits(rt, out)[0], reference_last_logits(model, [*b, 7]), atol=ATOL)


def test_capture_layers(rt, model):
    prompt = rand_ids(9, 30)
    batch = rt.new_batch()
    seen = {}
    rt.prefill(batch, [prompt], chunk=4, on_chunk=lambda i, s, out: seen.setdefault(s, out))
    assert sorted(seen) == [0, 4, 8]
    assert set(seen[0].captured) == {1, 3}
    with torch.inference_mode():
        ref = model(input_ids=torch.tensor([prompt]), output_hidden_states=True).hidden_states
    # hidden_states[0] is the embeddings, so decoder layer i is hidden_states[i + 1].
    assert torch.allclose(seen[4].captured[1][0], ref[2][0, 4:8], atol=ATOL)
    # HF replaces the last entry with the final-norm output. Captures are taken before it.
    with torch.inference_mode():
        normed = model.model.norm(seen[8].captured[3][0])
    assert torch.allclose(normed, ref[4][0, 8:9], atol=ATOL)


def test_vocab_limit_masks_padding_rows(model):
    rt = Runtime(model, vocab_limit=500)
    batch = rt.new_batch()
    logits = rt.logits(rt.prefill(batch, [rand_ids(5, 31)]))
    assert torch.isinf(logits[0, 500:]).all()
    assert torch.isfinite(logits[0, :500]).all()


def test_sample_token_greedy_and_seeded():
    logits = torch.tensor([0.0, 3.0, 1.0, 2.9])
    assert sample_token(logits, 0.0) == 1
    a = [sample_token(logits, 1.0, generator=make_generator(7, "cpu")) for _ in range(3)]
    b = [sample_token(logits, 1.0, generator=make_generator(7, "cpu")) for _ in range(3)]
    assert a == b
    # Probabilities are about 0.46 (token 1) and 0.42 (token 3), so top-p 0.4 keeps only
    # token 1 and top-p 0.5 keeps both.
    g = make_generator(1, "cpu")
    assert {sample_token(logits, 1.0, top_p=0.4, generator=g) for _ in range(30)} == {1}
    assert {sample_token(logits, 1.0, top_p=0.5, generator=g) for _ in range(60)} == {1, 3}
    # top-k 2 never draws token 0 or 2.
    g = make_generator(2, "cpu")
    assert {sample_token(logits, 1.0, top_k=2, generator=g) for _ in range(50)} <= {1, 3}


def _sample_run(rt, prompts, seeds, steps, fork_at=None):
    """Sample `steps` tokens per row with one generator per row; optionally fork row 0."""
    batch = rt.new_batch()
    h = rt.prefill(batch, prompts)
    gens = [make_generator(s, "cpu") for s in seeds]
    logits = rt.logits(h)
    traces = [[] for _ in prompts]
    for step in range(steps):
        if fork_at is not None and step == fork_at:
            rt.fork(batch, 0, 2)
            gens += [make_generator(1000 + k, "cpu") for k in range(2)]
            traces += [list(traces[0]) for _ in range(2)]
            logits = torch.cat([logits, logits[:1].repeat(2, 1)])
        toks = [sample_token(logits[i], 0.6, 0.95, -1, gens[i]) for i in range(batch.size)]
        for i, t in enumerate(toks):
            traces[i].append(t)
        logits = last_logits(rt, rt.decode_step(batch, toks))
    return traces


def test_t11_rng_isolation_fp32(rt):
    root_prompt = rand_ids(20, 40)
    alone = _sample_run(rt, [root_prompt], [123], 25)[0]
    with_other = _sample_run(rt, [root_prompt, rand_ids(33, 41)], [123, 456], 25)[0]
    with_forks = _sample_run(rt, [root_prompt], [123], 25, fork_at=10)
    assert alone == with_other == with_forks[0]
    assert with_forks[1][:10] == alone[:10]
