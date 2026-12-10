"""Prompt templates (spec C.4, test T8).

R1-Distill takes no system prompt. Its chat template already ends the prompt with
`<｜Assistant｜><think>\\n`, so callers must not add `<think>` themselves (spec C.7).
"""

from __future__ import annotations

PROMPT_TEMPLATES: dict[str, str] = {
    "r1-math-v1": "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
}


def user_message(template_id: str, question: str) -> str:
    return PROMPT_TEMPLATES[template_id].format(question=question)


def render_prompt(tokenizer, template_id: str, question: str) -> str:
    """Full prompt text for generation, rendered with the model's own chat template."""
    messages = [{"role": "user", "content": user_message(template_id, question)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
