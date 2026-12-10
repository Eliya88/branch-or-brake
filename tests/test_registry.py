import dataclasses

import pytest

from bob.orchestration.registry import all_runs, config_hash, parse_run

BASE = {
    "run_id": "test-run",
    "spec_row": "1",
    "method": "cot",
    "backend": "hf",
    "model": {"id": "m", "revision": "a" * 40},
    "dataset": {"name": "math500", "limit": 5},
    "sampling": {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 128, "seeds": [0, 1]},
    "prompt_template_id": "r1-math-v1",
}


def test_committed_entries_load():
    runs = all_runs()
    assert {r.run_id for r in runs} >= {"p0-smoke-vllm", "p0-smoke-hf"}


def test_parse_fills_defaults_and_tuples():
    cfg = parse_run(BASE)
    assert cfg.model.dtype == "bfloat16"
    assert cfg.sampling.seeds == (0, 1)
    assert cfg.policy.name == "none"


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        parse_run({**BASE, "max_tokens": 10})
    with pytest.raises(ValueError, match="unknown keys"):
        parse_run({**BASE, "sampling": {**BASE["sampling"], "temp": 0.6}})


def test_missing_key_rejected():
    data = dict(BASE)
    del data["backend"]
    with pytest.raises(ValueError, match="missing keys"):
        parse_run(data)


@pytest.mark.parametrize(
    "patch",
    [
        {"backend": "tgi"},
        {"model": {"id": "m", "revision": "main"}},
        {"sampling": {**BASE["sampling"], "top_p": 1.5}},
    ],
)
def test_invalid_values_rejected(patch):
    with pytest.raises(ValueError):
        parse_run({**BASE, **patch})


def test_config_hash_ignores_notes_only():
    cfg = parse_run(BASE)
    assert config_hash(cfg) == config_hash(dataclasses.replace(cfg, notes="changed"))
    other = parse_run({**BASE, "sampling": {**BASE["sampling"], "temperature": 0.7}})
    assert config_hash(cfg) != config_hash(other)
