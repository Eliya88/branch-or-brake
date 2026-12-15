"""Checkpoints per 1k generated tokens on logged traces (spec P1 deferred measurement).

    python -m bob.analysis.checkpoint_rate <run dir or generations.jsonl> [...]

Uses `token_ids` when a record has them. Older records (P0 smoke) only have text, which is
re-tokenized, so their rate is approximate.
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path

from bob.orchestration.runinfo import read_jsonl
from bob.runtime.detokenize import token_texts
from bob.signals.checkpoints import detect_checkpoints

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"


def _records(paths):
    for p in map(Path, paths):
        files = sorted(p.rglob("generations.jsonl")) if p.is_dir() else [p]
        for f in files:
            yield from read_jsonl(f)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    rates, triggers, total_tok = [], Counter(), 0
    for rec in _records(args.paths):
        ids = rec.get("token_ids") or tok.encode(rec["text"], add_special_tokens=False)
        cps = detect_checkpoints(token_texts(tok, ids))
        triggers.update(cp.trigger for cp in cps)
        total_tok += len(ids)
        rates.append(1000 * len(cps) / max(len(ids), 1))
    if not rates:
        raise SystemExit("no records found")
    print(
        f"{len(rates)} traces, {total_tok} tokens: "
        f"{1000 * sum(triggers.values()) / total_tok:.1f} checkpoints per 1k tokens "
        f"(per-trace median {statistics.median(rates):.1f}), by trigger {dict(triggers)}"
    )


if __name__ == "__main__":
    main()
