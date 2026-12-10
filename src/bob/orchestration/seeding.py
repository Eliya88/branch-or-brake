"""Per-sequence seeds (spec B.2).

Every sequence gets its own seed derived from (run seed, problem id, branch or sample
index). A sequence's sampling stream then does not depend on which other sequences
share its batch or on the order problems are processed.
"""

from __future__ import annotations

import hashlib


def derive_seed(seed: int, problem_id: str, index: int = 0) -> int:
    """A 31-bit seed from (seed, problem_id, index). Stable across runs and machines."""
    key = f"{seed}|{problem_id}|{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & 0x7FFFFFFF
