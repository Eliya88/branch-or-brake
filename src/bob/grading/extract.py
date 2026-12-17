"""Boxed-answer extraction shared by the grader, the probe and the MATH-train loader."""

from __future__ import annotations

_BOX_COMMANDS = ("\\boxed", "\\fbox")


def _matching_brace(text: str, open_idx: int) -> int | None:
    """Index of the `}` that closes the `{` at `open_idx`, or None if unbalanced."""
    depth = 0
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in "{}":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def last_boxed(text: str) -> str | None:
    """Content of the last `\\boxed{...}` (or `\\fbox{...}`) in `text`.

    Also accepts the brace-less form `\\boxed 5`, which takes the text up to the next
    space, `$` or end of string. Returns None when there is no complete box.
    """
    start = max(text.rfind(cmd) for cmd in _BOX_COMMANDS)
    if start < 0:
        return None
    cmd = next(c for c in _BOX_COMMANDS if text.startswith(c, start))
    i = start + len(cmd)
    if i < len(text) and text[i] == "{":
        end = _matching_brace(text, i)
        return None if end is None else text[i + 1 : end]
    if i < len(text) and text[i] == " ":
        rest = text[i + 1 :]
        stop = len(rest)
        for sep in (" ", "$"):
            j = rest.find(sep)
            if j >= 0:
                stop = min(stop, j)
        return rest[:stop] or None
    return None


def rewrap_probe_answer(generated: str) -> str | None:
    """Turn a probe continuation into a full `\\boxed{...}` string.

    The probe prompt ends in `\\boxed`, so the model generates `{answer}` plus whatever
    follows. Returns `\\boxed{answer}` cut at the matching brace, or None if the model
    did not open a brace or never closed it.
    """
    stripped = generated.lstrip()
    if not stripped.startswith("{"):
        return None
    end = _matching_brace(stripped, 0)
    if end is None:
        return None
    return "\\boxed" + stripped[: end + 1]


def answer_char_span(generated: str) -> tuple[int, int] | None:
    """Character span [start, end) of the answer inside the braces of a probe continuation.

    Spans are offsets into `generated`. A token counts towards probe confidence if any of
    its characters fall inside this span (spec C.7). Returns None if there is no
    balanced brace.
    """
    open_idx = len(generated) - len(generated.lstrip())
    if open_idx >= len(generated) or generated[open_idx] != "{":
        return None
    end = _matching_brace(generated, open_idx)
    if end is None:
        return None
    return open_idx + 1, end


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
