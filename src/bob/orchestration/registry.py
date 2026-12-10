"""Experiment registry: one YAML file per run in `configs/registry/` (spec A, B.5).

A registry entry holds everything a run needs that is fixed before it starts. The
RunManifest written at run time adds what is only known then (git commit, library
versions, GPU, Slurm job id, timing, peak memory, status) plus `config_hash` below.

Unknown keys are rejected, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

REGISTRY_DIR = Path(__file__).resolve().parents[3] / "configs" / "registry"

Backend = Literal["vllm", "hf"]
BACKENDS = ("vllm", "hf")
DTYPES = ("bfloat16", "float32")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    revision: str
    dtype: str = "bfloat16"
    attn_impl: str = "sdpa"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    limit: int | None = None
    levels: tuple[int, ...] | None = None
    subset_seed: int = 0


@dataclass(frozen=True)
class SamplingSpec:
    temperature: float
    top_p: float
    max_new_tokens: int
    top_k: int = -1
    min_p: float = 0.0
    n_samples: int = 1
    seeds: tuple[int, ...] = (0,)


@dataclass(frozen=True)
class PolicySpec:
    name: str = "none"
    frozen_set_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    method: str
    backend: Backend
    model: ModelSpec
    dataset: DatasetSpec
    sampling: SamplingSpec
    prompt_template_id: str
    spec_row: str
    policy: PolicySpec = field(default_factory=PolicySpec)
    shards: int = 1
    notes: str = ""


def _build(cls, data: Any, where: str):
    if not isinstance(data, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    missing = [
        name
        for name, f in fields.items()
        if name not in data
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    ]
    if missing:
        raise ValueError(f"{where}: missing keys {missing}")
    kwargs = {}
    nested = {
        "model": ModelSpec,
        "dataset": DatasetSpec,
        "sampling": SamplingSpec,
        "policy": PolicySpec,
    }
    for key, value in data.items():
        if cls is RunConfig and key in nested:
            value = _build(nested[key], value, f"{where}.{key}")
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def _validate(cfg: RunConfig) -> None:
    if cfg.backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {cfg.backend!r}")
    if cfg.model.dtype not in DTYPES:
        raise ValueError(f"model.dtype must be one of {DTYPES}, got {cfg.model.dtype!r}")
    if len(cfg.model.revision) != 40:
        raise ValueError("model.revision must be a full 40-character commit SHA")
    s = cfg.sampling
    if not 0 < s.top_p <= 1 or s.temperature < 0 or s.max_new_tokens <= 0 or s.n_samples <= 0:
        raise ValueError(f"invalid sampling settings: {s}")
    if len(s.seeds) == 0:
        raise ValueError("sampling.seeds must not be empty")
    if cfg.shards < 1:
        raise ValueError("shards must be at least 1")


def parse_run(data: dict[str, Any], where: str = "<registry entry>") -> RunConfig:
    cfg = _build(RunConfig, data, where)
    _validate(cfg)
    return cfg


def load_run(path: str | Path) -> RunConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    cfg = parse_run(data, where=path.name)
    if cfg.run_id != path.stem:
        raise ValueError(f"{path.name}: run_id {cfg.run_id!r} must match the file name")
    return cfg


def load_registry_entry(run_id: str, registry_dir: Path = REGISTRY_DIR) -> RunConfig:
    return load_run(registry_dir / f"{run_id}.yaml")


def all_runs(registry_dir: Path = REGISTRY_DIR) -> list[RunConfig]:
    return [load_run(p) for p in sorted(registry_dir.glob("*.yaml"))]


def config_hash(cfg: RunConfig) -> str:
    """SHA-256 of the entry's canonical JSON. Free-text notes are excluded."""
    data = dataclasses.asdict(cfg)
    data.pop("notes")
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
