"""Smoke run, HF backend: plain `generate`, one sequence at a time.

    python -m bob.orchestration.smoke_hf --run-id p0-smoke-hf --stop-after-s 13000

Single-stream decoding is slow (spec C.3 expects about 30 tok/s on a 3090), so 20
problems at up to 16k tokens may not fit in one 4-hour job. Each sample is written as
soon as it finishes, `--stop-after-s` stops before Slurm kills the job, and
`--resume <run dir>` continues in a new job.

Per sample it records the peak allocated memory, which together with the token count
gives the memory per cached token used to set the cap in spec B.2.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from bob.orchestration.registry import RunConfig
from bob.orchestration.smoke import Request, generation_record, main


class HFBackend:
    name = "hf"

    def __init__(self, cfg: RunConfig, tokenizer: Any):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.model = None

    def load(self, requests: Sequence[Request]) -> dict[str, Any]:
        import torch
        from transformers import AutoModelForCausalLM

        t0 = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg.model.id,
            revision=self.cfg.model.revision,
            dtype=getattr(torch, self.cfg.model.dtype),
            attn_implementation=self.cfg.model.attn_impl,
        ).to("cuda")
        self.model.eval()
        torch.cuda.synchronize()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        c = self.model.config
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        dtype_bytes = torch.tensor([], dtype=self.model.dtype).element_size()
        return {
            "load_s": time.perf_counter() - t0,
            "weights_alloc_bytes": torch.cuda.memory_allocated(),
            "eos_ids": sorted(self.eos_ids),
            # K and V for every layer: the cache cost of one token.
            "kv_bytes_per_token": 2
            * c.num_hidden_layers
            * c.num_key_value_heads
            * head_dim
            * dtype_bytes,
        }

    def generate(
        self,
        requests: Sequence[Request],
        emit: Callable[[dict[str, Any]], None],
        should_stop: Callable[[], bool],
    ) -> dict[str, Any]:
        import torch

        s = self.cfg.sampling
        pad = self.tokenizer.pad_token_id
        wall = 0.0
        stopped_early = False
        for req in requests:
            if should_stop():
                stopped_early = True
                break
            ids = torch.tensor([req.prompt_ids], device="cuda")
            torch.manual_seed(req.sample_seed)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=s.temperature > 0,
                    temperature=s.temperature,
                    top_p=s.top_p,
                    top_k=max(s.top_k, 0),
                    min_p=s.min_p or None,
                    max_new_tokens=s.max_new_tokens,
                    pad_token_id=pad,
                )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            wall += dt
            new = out[0, ids.shape[1] :].tolist()
            finished = bool(new) and new[-1] in self.eos_ids
            emit(
                generation_record(
                    req,
                    gen_tokens=len(new),
                    finish_reason="stop" if finished else "length",
                    text=self.tokenizer.decode(new, skip_special_tokens=True),
                    gen_s=dt,
                    peak_alloc_bytes=torch.cuda.max_memory_allocated(),
                )
            )
        return {"gen_wall_s": wall, "stopped_early": stopped_early}


if __name__ == "__main__":
    main("hf", HFBackend)
