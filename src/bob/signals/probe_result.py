"""The logged result of one answer probe. Kept free of torch so replay and analysis code
can load annotation logs without the GPU stack (`bob.signals.probe` re-exports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProbeResult:
    template_id: str
    generated: str  # text the model produced after the template (plus "{" if the template
    # opened the brace)
    answer: str | None  # re-wrapped `\boxed{...}`, None if no balanced brace
    normalized: str | None
    conf_geo: float | None
    conf_min: float | None
    hedge: bool
    think_close: bool
    answer_tokens: int  # generated tokens up to and including the closing brace
    tokens: int  # all generated tokens, including the `</think>` check
    prompt_tokens: int  # inserted template tokens

    def is_valid(self) -> bool:
        return self.answer is not None and bool(self.normalized) and not self.hedge
