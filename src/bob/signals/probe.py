"""Answer probe and EAT probe (spec modules 3b and 3c, B.4, C.7).

A probe copies the prefix it needs into a separate batch (`Runtime.copy_prefixes`), so the
decoding rows are never changed (T1, T2). Probes are greedy.

Answer probe. The template is appended to the prefix and the model completes the answer:

* `deer` (primary): "\\n\\n**Final Answer**\\n\\boxed". The model writes the `{` itself.
* `dynasor` (pilot only, wording sensitivity): "... Final Answer: \\boxed{". The template
  opens the brace.
* `forced` (budget stop, B.4): "</think>\\n\\n**Final Answer**\\n\\boxed{", at most 32 tokens.

The answer is re-wrapped as `\\boxed{...}` and its confidence is the geometric mean of the
probabilities of the tokens inside the braces, defined on character spans: a token counts
if any of its characters fall strictly between `{` and the matching `}` (C.7). After the
closing brace the probe runs up to `extra_after_close` more tokens to see whether
`</think>` follows (DEER's condition).

EAT probe. The entropy of the next-token distribution after appending `</think>` to the
prefix.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from bob.grading.extract import answer_char_span, rewrap_probe_answer
from bob.runtime.detokenize import IncrementalDetokenizer
from bob.runtime.hf import Runtime, SeqBatch
from bob.signals.tokenstats import entropy

THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class ProbeTemplate:
    template_id: str
    text: str
    opens_brace: bool
    max_tokens: int
    checks_think_close: bool = True  # run a few tokens past `}` to see if `</think>` follows


TEMPLATES = {
    "deer": ProbeTemplate("deer", "\n\n**Final Answer**\n\\boxed", False, 32),
    "dynasor": ProbeTemplate(
        "dynasor",
        "Oh, I suddenly got the answer to the whole problem, Final Answer: \\boxed{",
        True,
        32,
    ),
    # The forced answer already closes the reasoning, so it stops at `}`.
    "forced": ProbeTemplate(
        "forced", "</think>\n\n**Final Answer**\n\\boxed{", True, 32, checks_think_close=False
    ),
}

# Dynasor-style hedge check on the probe answer (to confirm on the pilot).
_HEDGE_RE = re.compile(r"\b(wait|hmm|not sure|unsure|maybe|perhaps)\b|\?", re.IGNORECASE)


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


def normalize_answer(boxed: str | None) -> str | None:
    """Light normalization of a `\\boxed{...}` string for stability comparisons."""
    if boxed is None:
        return None
    s = boxed[len("\\boxed{") : -1] if boxed.startswith("\\boxed{") else boxed
    for a, b in (
        ("\\left", ""),
        ("\\right", ""),
        ("\\!", ""),
        ("\\,", ""),
        ("\\;", ""),
        ("\\ ", ""),
        ("\\dfrac", "\\frac"),
        ("\\tfrac", "\\frac"),
        ("^{\\circ}", ""),
        ("^\\circ", ""),
        ("$", ""),
    ):
        s = s.replace(a, b)
    s = "".join(s.split())
    return s.rstrip(".")


def is_hedge(answer_inner: str | None) -> bool:
    return answer_inner is None or not answer_inner.strip() or bool(_HEDGE_RE.search(answer_inner))


def _confidence(
    text: str, pieces: Sequence[str], probs: Sequence[float], offset: int
) -> tuple[float | None, float | None]:
    span = answer_char_span(text)
    if span is None:
        return None, None
    start, end = span
    chosen = []
    pos = offset  # generated pieces start after the "{" the template opened, if any
    for piece, p in zip(pieces, probs, strict=True):
        a, b = pos, pos + len(piece)
        pos = b
        if a < end and b > start and b > a:
            chosen.append(p)
    if not chosen:
        return None, None
    geo = math.exp(sum(math.log(max(p, 1e-45)) for p in chosen) / len(chosen))
    return geo, min(chosen)


def _after_answer(text: str) -> str:
    """Text after the closing brace of the answer ("" if there is none)."""
    span = answer_char_span(text)
    return "" if span is None else text[span[1] + 1 :]


@dataclass
class _Row:
    pieces: list[str]
    probs: list[float]
    detok: IncrementalDetokenizer
    prefix: str
    done: bool = False
    answer_tokens: int = 0
    closed: bool = False
    extra: int = 0
    last: int = 0

    def text(self) -> str:
        return self.prefix + "".join(self.pieces)


class Prober:
    """Runs answer and EAT probes for a runtime and tokenizer."""

    def __init__(
        self,
        runtime: Runtime,
        tokenizer,
        eos_ids: Sequence[int],
        extra_after_close: int = 3,
    ) -> None:
        self.rt = runtime
        self.tok = tokenizer
        self.eos_ids = set(eos_ids)
        self.extra_after_close = extra_after_close
        self._template_ids = {
            k: tokenizer.encode(t.text, add_special_tokens=False) for k, t in TEMPLATES.items()
        }
        self.think_close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)

    def template_ids(self, template_id: str) -> list[int]:
        return self._template_ids[template_id]

    def reserve_for(self, template_ids: Sequence[str]) -> int:
        return max(len(self._template_ids[t]) + TEMPLATES[t].max_tokens for t in template_ids) + 1

    def eat(self, batch: SeqBatch, rows: Sequence[int], lengths: Sequence[int]) -> list[float]:
        """Next-token entropy after appending `</think>` to each prefix."""
        pb = self.rt.copy_prefixes(batch, rows, lengths, reserve=1)
        out = self.rt.extend(pb, [[self.think_close_id]] * len(rows))
        return entropy(self.rt.logits(out.hidden[:, -1])).tolist()

    def answer(
        self,
        batch: SeqBatch,
        rows: Sequence[int],
        lengths: Sequence[int],
        template_id: str = "deer",
        with_eat: bool = False,
    ) -> tuple[list[ProbeResult], list[float] | None]:
        """Answer probes on prefixes `lengths[j]` of `batch` rows `rows[j]`, in one batch.

        With `with_eat`, the EAT entropy is measured on the same copied prefixes first.
        """
        tpl = TEMPLATES[template_id]
        tpl_ids = self._template_ids[template_id]
        pb = self.rt.copy_prefixes(batch, rows, lengths, reserve=self.reserve_for([template_id]))
        eat_values = None
        if with_eat:
            out = self.rt.extend(pb, [[self.think_close_id]] * len(rows))
            eat_values = entropy(self.rt.logits(out.hidden[:, -1])).tolist()
            self.rt.crop(pb, 1)
        out = self.rt.extend(pb, [tpl_ids] * len(rows))
        logits = self.rt.logits(out.hidden[:, -1])
        prefix = "{" if tpl.opens_brace else ""
        extra = self.extra_after_close if tpl.checks_think_close else 0
        states = [_Row([], [], IncrementalDetokenizer(self.tok), prefix) for _ in range(len(rows))]
        # Finished rows stay in the batch and are fed their last token, whose output is
        # ignored. Dropping them would copy every layer's cache each time a row finishes.
        for step in range(tpl.max_tokens):
            probs = torch.softmax(logits, dim=-1)
            toks = torch.argmax(logits, dim=-1).tolist()
            feed = []
            for j, st in enumerate(states):
                if st.done:
                    feed.append(st.last)
                    continue
                tok = toks[j]
                st.pieces.append(st.detok.push(tok))
                st.probs.append(float(probs[j, tok]))
                st.last = tok
                st.done = self._finished(st, tok, extra)
                feed.append(tok)
            if all(st.done for st in states) or step == tpl.max_tokens - 1:
                break
            out = self.rt.decode_step(pb, feed)
            logits = self.rt.logits(out.hidden[:, -1])
        results = [self._result(tpl, st, len(tpl_ids)) for st in states]
        return results, eat_values

    def _finished(self, st: _Row, tok: int, extra_after_close: int) -> bool:
        if tok in self.eos_ids:
            if not st.closed:
                st.answer_tokens = len(st.pieces)
            return True
        text = st.text()
        if not st.closed:
            stripped = text.lstrip()
            if stripped and not stripped.startswith("{"):
                st.answer_tokens = len(st.pieces)
                return True
            if rewrap_probe_answer(text) is not None:
                st.closed = True
                st.answer_tokens = len(st.pieces)
                return extra_after_close == 0
            return False
        st.extra += 1
        return THINK_CLOSE in _after_answer(text) or st.extra >= extra_after_close

    def _result(self, tpl: ProbeTemplate, st: _Row, prompt_tokens: int) -> ProbeResult:
        text = st.text()
        answer = rewrap_probe_answer(text)
        inner = answer[len("\\boxed{") : -1] if answer else None
        conf_geo, conf_min = _confidence(text, st.pieces, st.probs, len(st.prefix))
        after = _after_answer(text) if answer else ""
        return ProbeResult(
            template_id=tpl.template_id,
            generated=text,
            answer=answer,
            normalized=normalize_answer(answer),
            conf_geo=conf_geo,
            conf_min=conf_min,
            hedge=is_hedge(inner),
            think_close=THINK_CLOSE in after,
            answer_tokens=st.answer_tokens or len(st.pieces),
            tokens=len(st.pieces),
            prompt_tokens=prompt_tokens,
        )
