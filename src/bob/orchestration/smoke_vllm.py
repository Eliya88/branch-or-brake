"""Smoke run, vLLM backend: requests go to `LLM.generate` in chunks (all at once by default).

    python -m bob.orchestration.smoke_vllm --run-id p0-smoke-vllm

vLLM returns outputs only when a whole `generate` call ends, so `chunk_size` bounds the
work lost when a job is killed and lets `should_stop` end a session between chunks.

vLLM starts its engine in a spawned process that re-imports this module, so all work
stays under the `__main__` guard.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from bob.orchestration.registry import RunConfig
from bob.orchestration.smoke import Request, generation_record, main

GPU_MEMORY_UTILIZATION = 0.90


class VLLMBackend:
    name = "vllm"

    def __init__(self, cfg: RunConfig, tokenizer: Any = None, chunk_size: int | None = None):
        self.cfg = cfg
        self.llm = None
        self.chunk_size = chunk_size

    def load(self, requests: Sequence[Request]) -> dict[str, Any]:
        from vllm import LLM

        max_model_len = max(len(r.prompt_ids) for r in requests) + self.cfg.sampling.max_new_tokens
        t0 = time.perf_counter()
        self.llm = LLM(
            model=self.cfg.model.id,
            revision=self.cfg.model.revision,
            tokenizer_revision=self.cfg.model.revision,
            dtype=self.cfg.model.dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            seed=0,
        )
        return {
            "load_s": time.perf_counter() - t0,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        }

    def generate(
        self,
        requests: Sequence[Request],
        emit: Callable[[dict[str, Any]], None],
        should_stop: Callable[[], bool],
    ) -> dict[str, Any]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        s = self.cfg.sampling
        params = [
            SamplingParams(
                n=1,
                temperature=s.temperature,
                top_p=s.top_p,
                top_k=s.top_k,
                min_p=s.min_p,
                max_tokens=s.max_new_tokens,
                seed=r.sample_seed,
            )
            for r in requests
        ]
        prompts = [TokensPrompt(prompt_token_ids=list(r.prompt_ids)) for r in requests]
        size = self.chunk_size or len(requests)
        wall = 0.0
        n_chunks = 0
        stopped = False
        for start in range(0, len(requests), size):
            if n_chunks and should_stop():
                stopped = True
                break
            stop = start + size
            t0 = time.perf_counter()
            outputs = self.llm.generate(prompts[start:stop], params[start:stop], use_tqdm=False)
            wall += time.perf_counter() - t0
            n_chunks += 1
            for req, out in zip(requests[start:stop], outputs, strict=True):
                if list(out.prompt_token_ids) != list(req.prompt_ids):
                    raise RuntimeError(f"vLLM changed the prompt of {req.problem.problem_id}")
                comp = out.outputs[0]
                emit(
                    generation_record(
                        req,
                        gen_tokens=len(comp.token_ids),
                        finish_reason=str(comp.finish_reason),
                        text=comp.text,
                        token_ids=comp.token_ids,
                    )
                )
        return {
            "gen_wall_s": wall,
            "batch_size": size,
            "n_chunks": n_chunks,
            "stopped_early": stopped,
        }


if __name__ == "__main__":
    main("vllm", VLLMBackend)
