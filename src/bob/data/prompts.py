"""Prompt templates (spec C.4, test T8).

R1-Distill takes no system prompt. Its chat template already ends the prompt with
`<｜Assistant｜><think>\\n`, so callers must not add `<think>` themselves (spec C.7).

Qwen3 (row 13) gets the same user message. Its template ends the prompt with
`<|im_start|>assistant\\n`, and in thinking mode the model writes `<think>` itself, so the tag is
the first generated token there. It has no BOS token.
"""

from __future__ import annotations

PROMPT_TEMPLATES: dict[str, str] = {
    "r1-math-v1": "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
    "qwen3-math-v1": "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
}

# Extra arguments of the model's chat template.
CHAT_TEMPLATE_KWARGS: dict[str, dict[str, object]] = {"qwen3-math-v1": {"enable_thinking": True}}


def user_message(template_id: str, question: str) -> str:
    return PROMPT_TEMPLATES[template_id].format(question=question)


def render_prompt(tokenizer, template_id: str, question: str) -> str:
    """Full prompt text for generation, rendered with the model's own chat template."""
    messages = [{"role": "user", "content": user_message(template_id, question)}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **CHAT_TEMPLATE_KWARGS.get(template_id, {}),
    )


def stop_token_ids(tokenizer) -> list[int]:
    """Token ids that end a generation: EOS, plus the pad token when it is another one.

    R1-Distill pads with its EOS. Qwen3 ends a turn with `<|im_end|>` (its EOS), and its
    generation config, which vLLM follows, also stops at `<|endoftext|>` (its pad token).
    """
    return [
        i for i in dict.fromkeys((tokenizer.eos_token_id, tokenizer.pad_token_id)) if i is not None
    ]


def prompt_token_ids(tokenizer, template_id: str, question: str) -> list[int]:
    """Prompt token ids with exactly one BOS, shared by every backend.

    The rendered text already starts with the BOS string, so it is tokenized without
    adding special tokens. Passing these ids to vLLM avoids a second BOS from its own
    tokenization.
    """
    text = render_prompt(tokenizer, template_id, question)
    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    bos = tokenizer.bos_token_id
    if bos is not None and (not ids or ids[0] != bos or ids[1:2] == [bos]):
        raise ValueError(f"prompt must start with exactly one BOS ({bos}), got {ids[:3]}")
    return ids
