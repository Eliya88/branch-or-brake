"""Checkpoint detector (spec module 2, B.4, C.7, test T9).

The detector reads the text each generated token adds and decides where the reasoning has
a checkpoint. The online loop and P-Annot both feed it one token at a time through the same
`push` method, so they find the same boundaries by construction (T5).

Triggers, in the order they can occur:

* **paragraph**: a run of two or more newlines (spaces or tabs between them allowed).
* **transition**: a transition word ("Wait", "Alternatively", "But wait", "Hmm") that is not
  preceded by a letter or digit and not followed by a letter. A paragraph break directly
  followed by a transition word counts as one transition checkpoint.
* **interval**: `interval` tokens since the detector's own last checkpoint with no text
  trigger in between.

A text trigger is ignored when it would close a segment shorter than `min_segment` tokens.
Matching is on decoded text and case-sensitive, so a word merged into a token (`.Wait`,
`ĊĊWait`, ` Wait`) is found the same way as a word that is its own token.

Each checkpoint has two token positions, both counted in generated tokens (the prompt is
not counted):

* `position`: length of the prefix the probe sees. For a paragraph it is just after the
  token holding the last newline of the break (when the break ends inside a token, the
  whole token is kept, C.7). For a transition it is just before the token holding the
  first character of the word, following DEER's probe-before-the-word rule (B.4).
* `detected_at`: how many tokens had been pushed when the checkpoint became certain. It can
  be later than `position`, because deciding needs the next character (is "Wait" really
  "Waiting"?). The online loop crops the cache to `position`, probes, crops the probe
  away and re-feeds tokens `position..detected_at` (T2).

Segments are measured between consecutive `position`s. Text from `</think>` on is never
searched, since the reasoning has ended there. A candidate that only `</think>` could
decide (a break or word right before it) is dropped, so a trace gets no checkpoint at the
very end of its reasoning.
"""

from __future__ import annotations

import copy
import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_TRANSITION_WORDS = ("But wait", "Alternatively", "Wait", "Hmm")
THINK_CLOSE = "</think>"

PARAGRAPH = "paragraph"
TRANSITION = "transition"
INTERVAL = "interval"


@dataclass(frozen=True)
class DetectorConfig:
    transition_words: tuple[str, ...] = DEFAULT_TRANSITION_WORDS
    min_segment: int = 32
    interval: int = 256

    def __post_init__(self) -> None:
        if not 0 < self.min_segment <= self.interval:
            raise ValueError("need 0 < min_segment <= interval")


@dataclass(frozen=True)
class Checkpoint:
    index: int
    trigger: str
    trigger_text: str
    position: int
    detected_at: int
    segment_tokens: int


def _word_pattern(word: str) -> str:
    """Regex for one transition word. A doubled final letter may repeat ("Hmm", "Hmmm")."""
    if len(word) >= 2 and word[-1] == word[-2] and word[-1].isalpha():
        return re.escape(word) + "+"
    return re.escape(word)


def _is_letter(ch: str) -> bool:
    return ch.isascii() and ch.isalpha()


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


class _Pending(Exception):
    """Raised when a candidate cannot be decided until more text arrives."""

    def __init__(self, start: int) -> None:
        self.start = start


class CheckpointDetector:
    """Streaming checkpoint detector. Push the text of each generated token in order."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        words = sorted(self.config.transition_words, key=len, reverse=True)
        self._words = words
        alternation = "|".join(_word_pattern(w) for w in words)
        self._candidate_re = re.compile(
            rf"(?P<para>\n(?:[ \t]*\n)+)|(?P<word>(?<![A-Za-z0-9])(?:{alternation}))"
        )
        self._word_at_re = re.compile(rf"(?:{alternation})")
        self._text = ""
        self._ends: list[int] = []
        self._close_char: int | None = None
        self._last_pos = 0
        self.checkpoints: list[Checkpoint] = []

    def clone(self) -> CheckpointDetector:
        """An independent copy in the same state (a branch fork)."""
        new = copy.copy(self)
        new._ends = list(self._ends)
        new.checkpoints = list(self.checkpoints)
        return new

    @property
    def n_tokens(self) -> int:
        return len(self._ends)

    @property
    def text(self) -> str:
        return self._text

    @property
    def closed(self) -> bool:
        return self._close_char is not None

    def push(self, token_text: str) -> list[Checkpoint]:
        """Add one token's text. Returns the checkpoints that became certain (usually 0 or 1)."""
        if self._close_char is not None:
            self._text += token_text
            self._ends.append(len(self._text))
            return []
        search_from = max(0, len(self._text) - len(THINK_CLOSE))
        self._text += token_text
        self._ends.append(len(self._text))
        close = self._text.find(THINK_CLOSE, search_from)
        if close >= 0:
            self._close_char = close
        new: list[Checkpoint] = []
        while True:
            cp = self._next()
            if cp is None:
                break
            self.checkpoints.append(cp)
            new.append(cp)
            self._last_pos = cp.position
        return new

    # Positions ---------------------------------------------------------------------------

    def _token_containing(self, char: int) -> int:
        """Index of the token whose text holds character `char`."""
        return bisect_right(self._ends, char)

    def _after_token_containing(self, char: int) -> int:
        """Token count of the prefix that ends just after the token holding `char`."""
        return self._token_containing(char) + 1

    # Detection ---------------------------------------------------------------------------

    def _visible_end(self) -> tuple[int, int]:
        """Searchable text length and the number of tokens fully inside it."""
        if self._close_char is None:
            return len(self._text), len(self._ends)
        return self._close_char, bisect_right(self._ends, self._close_char)

    def _word_after(self, text_end: int, j: int) -> str | None:
        """Transition word starting at `j` and ending at a non-letter, or None.

        Raises _Pending if the answer depends on text not seen yet.
        """
        m = self._word_at_re.match(self._text, j, text_end)
        if m is not None:
            if m.end() >= text_end:
                if self._close_char is None:
                    raise _Pending(j)
                return None
            if not _is_letter(self._text[m.end()]):
                return m.group()
        rest = self._text[j:text_end]
        if self._close_char is None and any(
            len(rest) < len(w) and w.startswith(rest) for w in self._words
        ):
            raise _Pending(j)
        return None

    def _resolve(self, m: re.Match, text_end: int) -> tuple[str, str, int] | None:
        """(trigger, trigger_text, position) of a regex candidate, None if it is not one."""
        if m.group("para") is not None:
            j = m.end()
            while j < text_end and self._text[j] in " \t":
                j += 1
            if j >= text_end:
                if self._close_char is None:
                    raise _Pending(m.start())
                return None
            word = self._word_after(text_end, j)
            if word is not None:
                return TRANSITION, word, self._token_containing(j)
            return PARAGRAPH, "\n\n", self._after_token_containing(m.end() - 1)
        word = self._word_after(text_end, m.start())
        if word is None:
            return None
        return TRANSITION, word, self._token_containing(m.start())

    def _tail_pending(self, text_end: int, seg_char: int) -> int | None:
        """Start of an undecided candidate at the end of the text, if any."""
        if self._close_char is not None:
            return None
        tail = self._text[seg_char:text_end]
        stripped = tail.rstrip(" \t")
        if stripped.endswith("\n"):
            return seg_char + len(stripped) - 1
        longest = max(len(w) for w in self._words)
        for k in range(min(longest, len(tail)), 0, -1):
            start = text_end - k
            piece = self._text[start:text_end]
            is_prefix = any(len(piece) < len(w) and w.startswith(piece) for w in self._words)
            if is_prefix and (start == 0 or not _is_word_char(self._text[start - 1])):
                return start
        return None

    def _make(self, trigger: str, trigger_text: str, position: int, n_tok: int) -> Checkpoint:
        return Checkpoint(
            index=len(self.checkpoints),
            trigger=trigger,
            trigger_text=trigger_text,
            position=position,
            detected_at=n_tok,
            segment_tokens=position - self._last_pos,
        )

    def _next(self) -> Checkpoint | None:
        cfg = self.config
        text_end, n_tok = self._visible_end()
        last = self._last_pos
        iv = last + cfg.interval
        interval_cp = self._make(INTERVAL, "", iv, len(self._ends)) if n_tok >= iv else None
        seg_char = self._ends[last - 1] if last > 0 else 0
        for m in self._candidate_re.finditer(self._text, seg_char, text_end):
            try:
                found = self._resolve(m, text_end)
            except _Pending as p:
                if self._token_containing(p.start) > iv:
                    return interval_cp
                return None
            if found is None:
                continue
            trigger, trigger_text, position = found
            if position > iv:
                return interval_cp
            if position - last < cfg.min_segment:
                continue
            return self._make(trigger, trigger_text, position, len(self._ends))
        pending = self._tail_pending(text_end, seg_char)
        if pending is not None and self._token_containing(pending) <= iv:
            return None
        return interval_cp


def detect_checkpoints(
    token_texts: Iterable[str], config: DetectorConfig | None = None
) -> list[Checkpoint]:
    """All checkpoints of a finished trace, given the text each generated token adds."""
    detector = CheckpointDetector(config)
    for piece in token_texts:
        detector.push(piece)
    return detector.checkpoints
