"""Checkpoint detector (spec module 2, B.4, C.7) and T9 detector tokenization."""

import pytest

from bob.runtime.detokenize import token_texts
from bob.signals.checkpoints import (
    INTERVAL,
    PARAGRAPH,
    TRANSITION,
    CheckpointDetector,
    DetectorConfig,
    detect_checkpoints,
)

FILL = " a"


def fill(n: int) -> list[str]:
    return [FILL] * n


def only(cps):
    assert len(cps) == 1, cps
    return cps[0]


# Paragraphs ------------------------------------------------------------------------------


def test_paragraph_checkpoint_after_break_token():
    cp = only(detect_checkpoints(fill(40) + [".\n\n", "Next", FILL]))
    assert cp.trigger == PARAGRAPH
    assert cp.position == 41  # prefix keeps the token holding the break
    assert cp.detected_at == 42  # needs the next non-space character
    assert cp.segment_tokens == 41


def test_paragraph_break_split_over_tokens_and_spaces():
    cp = only(detect_checkpoints(fill(40) + [".\n", " \n", "  ", "Next"]))
    assert cp.trigger == PARAGRAPH
    assert cp.position == 42
    assert cp.detected_at == 44


def test_single_newline_is_not_a_paragraph():
    assert detect_checkpoints(fill(40) + [".\n", "Next"] + fill(10)) == []


def test_min_segment_suppresses_short_segments():
    assert detect_checkpoints(fill(10) + [".\n\n", "Next"] + fill(10)) == []
    cfg = DetectorConfig(min_segment=8, interval=256)
    assert only(detect_checkpoints(fill(10) + [".\n\n", "Next"], cfg)).position == 11


# T9: transition words however they are tokenized ----------------------------------------


@pytest.mark.parametrize(
    ("tokens", "position"),
    [
        (fill(40) + [".", "Wait", ","], 41),  # alone
        (fill(40) + [".", " Wait", ","], 41),  # leading space
        (fill(40) + [".\n\n", "Wait", ","], 41),  # after a paragraph token
        (fill(40) + ["\n\nWait", ","], 40),  # merged with the newlines
        (fill(40) + [".\nWait", ","], 40),  # merged with one newline
        (fill(40) + [".Wait", ","], 40),  # merged with punctuation (`3.Wait`)
        (fill(40) + [" W", "ait", ","], 40),  # split inside the word
    ],
)
def test_t9_wait_detected_however_tokenized(tokens, position):
    cp = only(detect_checkpoints(tokens))
    assert cp.trigger == TRANSITION
    assert cp.trigger_text == "Wait"
    assert cp.position == position  # probe prefix ends before the token holding "W"
    assert "W" not in "".join(tokens[: cp.position])[-3:]


@pytest.mark.parametrize(
    ("tokens", "word"),
    [
        (fill(40) + [".", " But", " wait", ","], "But wait"),
        (fill(40) + [".\n\n", "Alternatively", ","], "Alternatively"),
        (fill(40) + [".", " Hmm", ","], "Hmm"),
        (fill(40) + [".", " Hmmm", "."], "Hmmm"),
    ],
)
def test_other_transition_words(tokens, word):
    cp = only(detect_checkpoints(tokens))
    assert (cp.trigger, cp.trigger_text) == (TRANSITION, word)
    assert cp.position == 41


@pytest.mark.parametrize(
    "tail",
    [
        [" Wait", "ing"],  # "Waiting"
        [" wait", ","],  # lower case
        [" A", "wait"],  # inside a word
        ["3Wait", ","],  # preceded by a digit
        [" But", " then"],
    ],
)
def test_not_a_transition(tail):
    assert detect_checkpoints(fill(40) + tail + fill(5)) == []


def test_transition_waits_for_next_character():
    det = CheckpointDetector()
    for t in fill(40):
        assert det.push(t) == []
    assert det.push(" Wait") == []  # could still be "Waiting"
    cp = only(det.push(","))
    assert (cp.position, cp.detected_at) == (40, 42)


def test_partial_word_waits_too():
    det = CheckpointDetector()
    for t in fill(40) + [" Wa"]:
        assert det.push(t) == []
    assert det.push("ive") == []  # "Waive" is not a transition word
    assert det.checkpoints == []


# Interval fallback ------------------------------------------------------------------------


def test_interval_fallback():
    cps = detect_checkpoints(fill(600))
    assert [(c.trigger, c.position, c.detected_at) for c in cps] == [
        (INTERVAL, 256, 256),
        (INTERVAL, 512, 512),
    ]


def test_interval_counts_from_last_checkpoint():
    cps = detect_checkpoints(fill(99) + [".\n\n", "Next"] + fill(300))
    assert [(c.trigger, c.position) for c in cps] == [(PARAGRAPH, 100), (INTERVAL, 356)]
    assert [c.segment_tokens for c in cps] == [100, 256]
    assert [c.index for c in cps] == [0, 1]


def test_text_trigger_at_interval_boundary_wins():
    cps = detect_checkpoints(fill(255) + [".\n\n", "Next"] + fill(5))
    assert [(c.trigger, c.position) for c in cps] == [(PARAGRAPH, 256)]


def test_pending_candidate_delays_interval():
    cps = detect_checkpoints(fill(255) + [" Wait", ","] + fill(5))
    assert [(c.trigger, c.position) for c in cps] == [(TRANSITION, 255)]
    cps = detect_checkpoints(fill(255) + [" Wait", "ing"] + fill(5))
    assert [(c.trigger, c.position, c.detected_at) for c in cps] == [(INTERVAL, 256, 257)]


# End of reasoning ---------------------------------------------------------------------------


def test_nothing_after_think_close():
    tokens = fill(40) + [".\n\n", "So", "</think>", "\n\n"] + fill(40) + [".\n\n", "x"]
    tokens += fill(300)
    cp = only(detect_checkpoints(tokens))
    assert cp.position == 41


def test_break_right_before_think_close_is_dropped():
    assert detect_checkpoints(fill(40) + [".\n\n", "</think>", "x"]) == []
    assert detect_checkpoints(fill(40) + [" Wait", "</think>", "x"]) == []


# Online and offline agree -----------------------------------------------------------------


def test_streaming_returns_each_checkpoint_once_in_order():
    tokens = (fill(50) + [".\n\n", "Wait", ","] + fill(40) + [".", " Hmm", ","]) * 3 + fill(600)
    det = CheckpointDetector()
    streamed = [cp for t in tokens for cp in det.push(t)]
    assert streamed == det.checkpoints == detect_checkpoints(tokens)
    positions = [c.position for c in streamed]
    assert positions == sorted(positions)
    assert all(c.segment_tokens >= 32 for c in streamed)
    assert all(c.position <= c.detected_at for c in streamed)


def test_config_validation():
    with pytest.raises(ValueError):
        DetectorConfig(min_segment=0)
    with pytest.raises(ValueError):
        DetectorConfig(min_segment=300, interval=256)


# T9 with the real tokenizer ------------------------------------------------------------------

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
LEAD = (
    "We need the number of positive divisors of 360. Factor it first: 360 equals 2 cubed "
    "times 3 squared times 5, so the count is 4 times 3 times 2, which is 24"
)


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@pytest.mark.network
@pytest.mark.parametrize("joint", [".\n\nWait", ".Wait", ". Wait", ".\nWait", "!\n\nWait"])
def test_t9_real_tokenizer(tokenizer, joint):
    ids = tokenizer.encode(LEAD + joint + ", is 360 right?", add_special_tokens=False)
    texts = token_texts(tokenizer, ids)
    assert "".join(texts) == tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    cp = only(detect_checkpoints(texts))
    assert (cp.trigger, cp.trigger_text) == (TRANSITION, "Wait")
    before = tokenizer.decode(ids[: cp.position])
    assert "Wait" not in before
    assert before.startswith(LEAD[:20])
    assert "Wait" in "".join(texts[cp.position : cp.detected_at])


@pytest.mark.network
def test_detokenizer_multibyte(tokenizer):
    text = "Let x ∈ ℝ, so x² ≥ 0 → done 🎉. Wait, café."
    ids = tokenizer.encode(text, add_special_tokens=False)
    texts = token_texts(tokenizer, ids)
    assert len(texts) == len(ids)
    assert "".join(texts) == text
