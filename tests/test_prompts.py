"""T8: prompt format and tokenizer facts (spec B.7, C.7)."""

import pytest

from bob.data.prompts import prompt_token_ids, render_prompt, stop_token_ids

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"

BOS, EOS, USER, ASSISTANT, THINK, END_THINK = 151646, 151643, 151644, 151645, 151648, 151649


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@pytest.mark.network
def test_special_token_ids(tokenizer):
    assert tokenizer.bos_token_id == BOS
    assert tokenizer.eos_token_id == EOS
    ids = tokenizer.convert_tokens_to_ids(["<｜User｜>", "<｜Assistant｜>", "<think>", "</think>"])
    assert ids == [USER, ASSISTANT, THINK, END_THINK]


@pytest.mark.network
def test_prompt_format(tokenizer):
    text = render_prompt(tokenizer, "r1-math-v1", "What is 1+1?")
    assert text.startswith("<｜begin▁of▁sentence｜><｜User｜>What is 1+1?\n")
    assert text.endswith("within \\boxed{}.<｜Assistant｜><think>\n")
    assert text.count("<think>") == 1
    ids = tokenizer.encode(text, add_special_tokens=True)
    assert ids[:2] == [BOS, USER]
    assert ids.count(BOS) == 1
    assert ids[-2:] == [THINK, tokenizer.encode("\n", add_special_tokens=False)[0]]


@pytest.mark.network
def test_think_tags_survive_skip_special_tokens(tokenizer):
    assert tokenizer.decode([THINK, END_THINK], skip_special_tokens=True) == "<think></think>"


@pytest.mark.network
def test_prompt_token_ids_match_vllm_job(tokenizer):
    # The GPU check job (Dec 10) saw these ends from vLLM's own chat rendering.
    ids = prompt_token_ids(tokenizer, "r1-math-v1", "What is 17 * 23?")
    assert ids[:2] == [BOS, USER]
    assert ids[-3:] == [ASSISTANT, THINK, 198]
    assert ids.count(BOS) == 1


QWEN3 = "Qwen/Qwen3-8B"
QWEN3_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


@pytest.mark.network
def test_r1_stops_at_eos_only(tokenizer):
    assert stop_token_ids(tokenizer) == [EOS]


@pytest.mark.network
def test_qwen3_prompt_and_tokens():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN3, revision=QWEN3_REVISION)
    text = render_prompt(tok, "qwen3-math-v1", "What is 1+1?")
    assert text == (
        "<|im_start|>user\nWhat is 1+1?\nPlease reason step by step, and put your final answer "
        "within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n"
    )
    ids = prompt_token_ids(tok, "qwen3-math-v1", "What is 1+1?")
    assert tok.decode(ids) == text
    # Same stops as the model's generation config, which vLLM applies.
    assert sorted(stop_token_ids(tok)) == [151643, 151645]
    # The brake and the EAT rule need `</think>` as one token that survives decoding.
    close = tok.encode("</think>", add_special_tokens=False)
    assert close == [tok.convert_tokens_to_ids("</think>")]
    assert tok.decode(close, skip_special_tokens=True) == "</think>"
