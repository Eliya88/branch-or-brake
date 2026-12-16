"""Per-token text for decoded ids, shared by the online loop and P-Annot.

The checkpoint detector matches decoded text, not token ids (spec C.7), so it needs the text
each token adds. Decoding one id at a time breaks characters that span several byte-level
tokens, so this follows the prefix/read-offset scheme vLLM's detokenizer uses: a token whose
bytes do not yet finish a character adds "" and the character goes to the token that
completes it. Concatenating the pieces gives the same text as decoding all ids at once.
"""

from __future__ import annotations

from collections.abc import Iterable

_REPLACEMENT = "�"
# A UTF-8 character spans at most 4 bytes, so a byte-level BPE token run longer than this
# that still ends in U+FFFD is a genuinely invalid sequence, not an unfinished character.
_MAX_PENDING = 6


class IncrementalDetokenizer:
    """Turns a stream of token ids into the text each id adds."""

    def __init__(self, tokenizer, skip_special_tokens: bool = False) -> None:
        self._tok = tokenizer
        self._skip = skip_special_tokens
        self._ids: list[int] = []
        self._prefix_offset = 0
        self._read_offset = 0

    def _decode(self, ids: list[int]) -> str:
        return self._tok.decode(
            ids, skip_special_tokens=self._skip, clean_up_tokenization_spaces=False
        )

    def clone(self) -> IncrementalDetokenizer:
        """An independent copy in the same state (a branch fork). Shares the tokenizer."""
        new = IncrementalDetokenizer(self._tok, self._skip)
        new._ids = list(self._ids)
        new._prefix_offset, new._read_offset = self._prefix_offset, self._read_offset
        return new

    def push(self, token_id: int) -> str:
        """Append one id and return the text it completes (possibly "")."""
        self._ids.append(int(token_id))
        prefix_text = self._decode(self._ids[self._prefix_offset : self._read_offset])
        new_text = self._decode(self._ids[self._prefix_offset :])
        pending = len(self._ids) - self._read_offset
        complete = not new_text.endswith(_REPLACEMENT) or pending >= _MAX_PENDING
        if len(new_text) > len(prefix_text) and complete:
            piece = new_text[len(prefix_text) :]
            self._prefix_offset = self._read_offset
            self._read_offset = len(self._ids)
            return piece
        return ""


def token_texts(tokenizer, ids: Iterable[int], skip_special_tokens: bool = False) -> list[str]:
    """Text added by each id of a finished sequence, one entry per id."""
    detok = IncrementalDetokenizer(tokenizer, skip_special_tokens=skip_special_tokens)
    return [detok.push(i) for i in ids]
