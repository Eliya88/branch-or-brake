"""HF runtime wrapper (spec module 1, B.2, C.1).

A custom decoding loop over a Hugging Face causal LM. It never calls `generate()`,
because the controller must fork, probe and change the batch mid-generation.

Layout. A `SeqBatch` holds several sequences (rows) in one left-padded KV cache: every row
ends at the same cache column, and row i has `pad[i]` unused columns on the left. One
decode step appends one column to every row. Rows can be added (prefill), copied
(fork), dropped (free) and shortened (crop). The KV layers write into preallocated
buffers, so a decode step does not copy the whole cache the way `DynamicCache`'s
`torch.cat` does.

Probes never touch a decoding batch. `copy_prefixes` copies the prefix a probe needs into
a new batch, which is discarded afterwards, so the decoding rows stay exactly as they were
(T1, T2).

Outputs. A forward returns the final hidden states of the new positions and, through
forward hooks, the outputs of the configured decoder layers (`capture_layers`, 0-based,
so 27 is the last of 28 layers). Logits are computed only where asked (`logits`), never
for a whole sequence at once (C.1 pitfalls).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import Cache, DynamicLayer

_GROW = 256
# A full buffer grows by half its size, but by at most _MAX_GROWTH columns, rounded up to a
# multiple of _GROW. Unbounded 1.5x growth could leave a third of the allocated cache empty,
# so a cap on filled columns would not bound memory. A grown buffer holds at most
# GROWTH_SLACK columns past what it needs.
_MAX_GROWTH = 256
GROWTH_SLACK = _MAX_GROWTH + _GROW


class BufferLayer(DynamicLayer):
    """KV cache layer backed by a preallocated buffer `[batch, kv_heads, capacity, head_dim]`.

    `keys` and `values` are views of the filled part, so code that reads them, such as
    HF's attention, sees an ordinary dynamic layer.
    """

    def __init__(self) -> None:
        super().__init__()
        self._k: torch.Tensor | None = None
        self._v: torch.Tensor | None = None
        self.length = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.is_initialized = True

    def _sync(self) -> None:
        if self._k is None:
            self.keys = self.values = None
            return
        self.keys = self._k[:, :, : self.length]
        self.values = self._v[:, :, : self.length]

    def reserve(self, capacity: int, like: torch.Tensor | None = None) -> None:
        """Make room for `capacity` columns without changing the content."""
        if self._k is not None and self._k.shape[2] >= capacity:
            return
        ref = self._k if self._k is not None else like
        if ref is None:
            return
        b, h, _, d = ref.shape
        k = torch.empty((b, h, capacity, d), dtype=ref.dtype, device=ref.device)
        v = torch.empty_like(k)
        if self._k is not None and self.length:
            k[:, :, : self.length] = self._k[:, :, : self.length]
            v[:, :, : self.length] = self._v[:, :, : self.length]
        self._k, self._v = k, v
        self._sync()

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        q = key_states.shape[2]
        need = self.length + q
        if self._k is None or self._k.shape[2] < need:
            cap = 0 if self._k is None else self._k.shape[2]
            target = max(need, cap + min(cap // 2, _MAX_GROWTH), _GROW)
            self.reserve(-(-target // _GROW) * _GROW, key_states)
        self._k[:, :, self.length : need] = key_states
        self._v[:, :, self.length : need] = value_states
        self.length = need
        self._sync()
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError("pass a negative number of tokens to remove")
        self.length -= min(abs(tokens_to_remove), self.length)
        self._sync()

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self._k is not None:
            self._k = self._k[indices.to(self._k.device)].contiguous()
            self._v = self._v[indices.to(self._v.device)].contiguous()
        self._sync()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.batch_select_indices(beam_idx)

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self._k is not None:
            self._k = self._k.repeat_interleave(repeats, dim=0)
            self._v = self._v.repeat_interleave(repeats, dim=0)
        self._sync()

    def reset(self) -> None:
        self._k = self._v = None
        self.length = 0
        self.is_initialized = False
        self._sync()


def _new_cache(n_layers: int) -> Cache:
    return Cache(layers=[BufferLayer() for _ in range(n_layers)])


@dataclass
class SeqBatch:
    """Rows sharing one left-padded cache. `pad[i]` columns on the left of row i are unused."""

    cache: Cache
    pad: list[int] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.pad)

    @property
    def width(self) -> int:
        return self.cache.layers[0].length if self.cache.layers else 0

    def lengths(self) -> list[int]:
        return [self.width - p for p in self.pad]

    def cached_tokens(self) -> int:
        """Filled cache columns, padding included."""
        return self.size * self.width

    def allocated_tokens(self) -> int:
        """Allocated cache columns, padding and free room on the right included (what the
        memory actually holds, and what the online cap limits)."""
        layers = self._layers()
        if not layers or layers[0]._k is None:
            return 0
        return self.size * max(layers[0]._k.shape[2], self.width)

    def _layers(self) -> list[BufferLayer]:
        return self.cache.layers  # type: ignore[return-value]


@dataclass
class ForwardOut:
    """Final-layer hidden states of the new positions and the captured layer outputs."""

    hidden: torch.Tensor  # [rows, q, hidden], after the final norm
    captured: dict[int, torch.Tensor]  # layer -> [rows, q, hidden], before the final norm


class Runtime:
    """Thin decoding engine over an HF causal LM with an explicit, batched cache."""

    def __init__(
        self,
        model,
        capture_layers: Sequence[int] = (),
        vocab_limit: int | None = None,
        pad_id: int = 0,
    ) -> None:
        self.model = model.eval()
        self.base = model.model
        self.lm_head = model.lm_head
        self.n_layers = model.config.num_hidden_layers
        self.capture_layers = tuple(sorted(set(capture_layers)))
        for layer in self.capture_layers:
            if not 0 <= layer < self.n_layers:
                raise ValueError(f"capture layer {layer} out of range 0..{self.n_layers - 1}")
        self.vocab_limit = vocab_limit
        self.pad_id = pad_id
        self._captured: dict[int, torch.Tensor] = {}
        self._hooks = [
            self.base.layers[i].register_forward_hook(self._make_hook(i))
            for i in self.capture_layers
        ]

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        revision: str,
        dtype: str = "bfloat16",
        attn_impl: str = "sdpa",
        device: str = "cuda",
        **kwargs,
    ) -> Runtime:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=getattr(torch, dtype),
            attn_implementation=attn_impl,
        ).to(device)
        return cls(model, **kwargs)

    def _make_hook(self, idx: int) -> Callable:
        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            self._captured[idx] = hs.detach()

        return hook

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    # Batches -------------------------------------------------------------------------------

    def new_batch(self) -> SeqBatch:
        return SeqBatch(cache=_new_cache(self.n_layers))

    @torch.inference_mode()
    def _forward(self, batch: SeqBatch, ids: torch.Tensor, mask_new: torch.Tensor) -> ForwardOut:
        """Append `ids` [rows, q] to every row. `mask_new` [rows, q] marks real tokens."""
        rows, _q = ids.shape
        width = batch.width
        col = torch.arange(width, device=self.device)
        pad = torch.tensor(batch.pad, device=self.device, dtype=torch.long)
        old_mask = (col[None, :] >= pad[:, None]).long() if width else ids.new_zeros((rows, 0))
        mask = torch.cat([old_mask, mask_new.long()], dim=1)
        positions = (mask.cumsum(dim=1) - 1).clamp(min=0)[:, width:]
        self._captured = {}
        out = self.base(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            cache=batch.cache,
            use_cache=True,
        )
        captured, self._captured = self._captured, {}
        return ForwardOut(hidden=out.last_hidden_state, captured=captured)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """fp32 logits for the given final hidden states. Padding rows of the vocabulary
        (index >= vocab_limit) are set to -inf."""
        with torch.inference_mode():
            logits = self.lm_head(hidden).float()
            if self.vocab_limit is not None and logits.shape[-1] > self.vocab_limit:
                logits[..., self.vocab_limit :] = float("-inf")
        return logits

    def prefill(
        self,
        batch: SeqBatch,
        prompts: Sequence[Sequence[int]],
        chunk: int = 1024,
        on_chunk: Callable[[int, int, ForwardOut], None] | None = None,
        reserve: int = 0,
    ) -> torch.Tensor:
        """Add one row per prompt and run its tokens. Returns `[len(prompts), hidden]`, the
        final hidden state at each prompt's last token (feed it to `logits`).

        Each prompt runs on its own, in chunks of `chunk` tokens, so no padding token is
        ever fed through the model (a fully masked query can produce NaN that would then
        leak through zero attention weights). `on_chunk(i, start, out)` sees chunk
        `[start, start + q)` of prompt i. Each prompt's cache is allocated at its exact
        length plus `reserve` more tokens after the first chunk, so a long prompt does not
        leave the growth slack of `BufferLayer.update` behind.
        """
        if not prompts or any(len(p) == 0 for p in prompts):
            raise ValueError("prompts must be non-empty")
        lasts = []
        for i, prompt in enumerate(prompts):
            new = self.new_batch()
            new.pad = [0]
            ids = torch.tensor([list(prompt)], dtype=torch.long, device=self.device)
            out = None
            for start in range(0, ids.shape[1], chunk):
                piece = ids[:, start : start + chunk]
                out = self._forward(new, piece, torch.ones_like(piece, dtype=torch.bool))
                if start == 0 and (reserve or ids.shape[1] > chunk):
                    for layer in new._layers():
                        layer.reserve(ids.shape[1] + reserve)
                if on_chunk is not None:
                    on_chunk(i, start, out)
            lasts.append(out.hidden[:, -1])
            self._merge(batch, new)
        return torch.cat(lasts, dim=0)

    def extend(self, batch: SeqBatch, ids: Sequence[Sequence[int]] | torch.Tensor) -> ForwardOut:
        """Append the same number of tokens to every row."""
        t = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if t.dim() != 2 or t.shape[0] != batch.size:
            raise ValueError(f"expected [{batch.size}, q] token ids, got {tuple(t.shape)}")
        return self._forward(batch, t, torch.ones_like(t, dtype=torch.bool))

    def decode_step(self, batch: SeqBatch, tokens: Sequence[int]) -> ForwardOut:
        """Append one token to every row."""
        return self.extend(batch, [[int(t)] for t in tokens])

    # Row operations -----------------------------------------------------------------------

    @torch.inference_mode()
    def _left_pad(self, batch: SeqBatch, n: int) -> None:
        if n <= 0:
            return
        for layer in batch._layers():
            if layer._k is None:
                continue
            b, h, _, d = layer._k.shape
            k = torch.zeros(
                (b, h, layer.length + n, d), dtype=layer._k.dtype, device=layer._k.device
            )
            v = torch.zeros_like(k)
            k[:, :, n:] = layer._k[:, :, : layer.length]
            v[:, :, n:] = layer._v[:, :, : layer.length]
            layer._k, layer._v, layer.length = k, v, layer.length + n
            layer._sync()
        batch.pad = [p + n for p in batch.pad]

    @torch.inference_mode()
    def _merge(self, batch: SeqBatch, new: SeqBatch) -> None:
        """Append the rows of `new` to `batch` (both left-padded to a common width)."""
        if batch.size == 0:
            batch.cache, batch.pad = new.cache, list(new.pad)
            return
        diff = batch.width - new.width
        self._left_pad(new, diff)
        self._left_pad(batch, -diff)
        for a, b in zip(batch._layers(), new._layers(), strict=True):
            w = a.length
            a._k = torch.cat([a._k[:, :, :w], b._k[:, :, :w]], dim=0)
            a._v = torch.cat([a._v[:, :, :w], b._v[:, :, :w]], dim=0)
            a._sync()
        batch.pad = batch.pad + new.pad

    @torch.inference_mode()
    def fork(self, batch: SeqBatch, row: int, n: int = 1) -> list[int]:
        """Append `n` copies of `row`. Returns the new row indices. The copies own their
        memory, so decoding one never changes another (T3)."""
        idx = torch.tensor([row] * n, device=self.device)
        start = batch.size
        for layer in batch._layers():
            w = layer.length
            layer._k = torch.cat([layer._k[:, :, :w], layer._k[idx, :, :w]], dim=0)
            layer._v = torch.cat([layer._v[:, :, :w], layer._v[idx, :, :w]], dim=0)
            layer._sync()
        batch.pad = batch.pad + [batch.pad[row]] * n
        return list(range(start, start + n))

    @torch.inference_mode()
    def select(self, batch: SeqBatch, rows: Sequence[int]) -> None:
        """Keep only `rows`, in that order, and drop columns that every row pads."""
        idx = torch.tensor(list(rows), dtype=torch.long, device=self.device)
        if len(rows) == 0:
            batch.cache, batch.pad = _new_cache(self.n_layers), []
            return
        self.cache_select(batch, idx)
        batch.pad = [batch.pad[r] for r in rows]
        self.compact(batch)

    def cache_select(self, batch: SeqBatch, idx: torch.Tensor) -> None:
        for layer in batch._layers():
            layer.batch_select_indices(idx)

    def free(self, batch: SeqBatch, rows: Sequence[int]) -> None:
        drop = set(rows)
        self.select(batch, [r for r in range(batch.size) if r not in drop])

    @torch.inference_mode()
    def compact(self, batch: SeqBatch) -> None:
        """Drop leading columns that are padding in every row. Free columns reserved on
        the right are kept, so the next step does not have to grow the buffers."""
        if batch.size == 0:
            return
        n = min(batch.pad)
        if n == 0:
            return
        for layer in batch._layers():
            w = layer.length
            layer._k = layer._k[:, :, n:].contiguous()
            layer._v = layer._v[:, :, n:].contiguous()
            layer.length = w - n
            layer._sync()
        batch.pad = [p - n for p in batch.pad]

    @torch.inference_mode()
    def crop(self, batch: SeqBatch, n_tokens: int) -> None:
        """Remove the last `n_tokens` of every row."""
        if any(n_tokens > n for n in batch.lengths()):
            raise ValueError("cannot crop more tokens than a row holds")
        for layer in batch._layers():
            layer.crop(-n_tokens)

    @torch.inference_mode()
    def crop_row(self, batch: SeqBatch, row: int, n_tokens: int) -> None:
        """Remove the last `n_tokens` of one row by shifting it right into its padding."""
        if n_tokens <= 0:
            return
        if n_tokens > batch.lengths()[row]:
            raise ValueError("cannot crop more tokens than the row holds")
        p = batch.pad[row]
        for layer in batch._layers():
            w = layer.length
            for buf in (layer._k, layer._v):
                buf[row, :, p + n_tokens : w] = buf[row, :, p : w - n_tokens].clone()
            layer._sync()
        batch.pad[row] = p + n_tokens
        self.compact(batch)

    @torch.inference_mode()
    def copy_prefixes(
        self, batch: SeqBatch, rows: Sequence[int], lengths: Sequence[int], reserve: int = 0
    ) -> SeqBatch:
        """A new batch whose row j is the first `lengths[j]` tokens of `batch` row `rows[j]`.

        The source batch is untouched. `reserve` preallocates room for that many more
        tokens per row (the probe template and answer).
        """
        if len(rows) != len(lengths):
            raise ValueError("rows and lengths must match")
        all_len = batch.lengths()
        for r, n in zip(rows, lengths, strict=True):
            if not 0 < n <= all_len[r]:
                raise ValueError(f"row {r} holds {all_len[r]} tokens, cannot copy {n}")
        width = max(lengths)
        out = self.new_batch()
        out.pad = [width - n for n in lengths]
        for src, dst in zip(batch._layers(), out._layers(), strict=True):
            _b, h, _, d = src._k.shape
            k = torch.zeros(
                (len(rows), h, width + reserve, d), dtype=src._k.dtype, device=src._k.device
            )
            v = torch.zeros_like(k)
            for j, (r, n) in enumerate(zip(rows, lengths, strict=True)):
                s = batch.pad[r]
                k[j, :, width - n : width] = src._k[r, :, s : s + n]
                v[j, :, width - n : width] = src._v[r, :, s : s + n]
            dst._k, dst._v, dst.length = k, v, width
            dst.is_initialized = True
            dst.device = k.device
            dst._sync()
        return out


def sample_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = -1,
    generator: torch.Generator | None = None,
) -> int:
    """One token from fp32 `logits` [vocab]. Temperature 0 means greedy.

    Order: temperature, then top-k, then top-p (nucleus, keeping at least one token),
    then a draw from the row's own generator, so a row's stream does not depend on the
    other rows in the batch (B.2, T11).
    """
    if temperature <= 0:
        return int(torch.argmax(logits))
    scores = logits / temperature
    if top_k is not None and top_k > 0:
        kth = torch.topk(scores, min(top_k, scores.shape[-1])).values[-1]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    if top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        cum = sorted_p.cumsum(dim=-1)
        drop = (cum - sorted_p) >= top_p
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, order, sorted_p)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator))


def make_generator(seed: int, device: torch.device | str) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g
