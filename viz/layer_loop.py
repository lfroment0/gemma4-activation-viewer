"""Layer looping for Gemma 4 (mlx-lm gemma4_text): re-run a block of layers several times per token.

    LAYER_LOOP="16:28:3"   -> run layers 0..27, jump back to 16 three times (block 16..27 runs 4x in total),
                              then continue with 28..41.   Schedule: 0-27, 16-27, 16-27, 16-27, 28-41 (78 layer calls).

Format: START:END:LOOPS, END exclusive ("loop back to START when reaching END"), LOOPS = number of jumps back.
Unset/empty = normal model. Read once at import; the cache layout depends on it, so restart the server to change it.

Gemma 4 details handled here:
  * KV cache   - every extra pass of a layer that owns K/V gets its own cache (otherwise one token would be
                 written into the same cache several times and positions/RoPE would be corrupted).
  * shared KV  - layers >= 24 reuse K/V of the last own-KV layer of their attention type (22 sliding / 23 full).
                 They always read the most recent execution of that layer, i.e. the current pass inside the loop
                 and the final pass after it.
  * per-layer embeddings - a repeated layer receives its own per-layer input slice again.
"""
import os

from mlx_lm.models import gemma4_text as g
from mlx_lm.models.cache import KVCache, RotatingKVCache


def _parse(spec):
    if not spec:
        return None
    s, e, n = (int(x) for x in spec.split(":"))
    return s, e, n


LOOP = _parse(os.environ.get("LAYER_LOOP", "").strip())


def schedule(n_layers, loop=None):
    """List of (layer_idx, pass_no). pass_no 0 = the normal pass."""
    loop = LOOP if loop is None else loop
    if not loop:
        return [(i, 0) for i in range(n_layers)]
    s, e, n = loop
    assert 0 <= s < e <= n_layers and n >= 0, f"bad LAYER_LOOP {loop} for {n_layers} layers"
    out = [(i, 0) for i in range(e)]
    for p in range(1, n + 1):
        out += [(i, p) for i in range(s, e)]
    return out + [(i, 0) for i in range(e, n_layers)]


def _first_shared(args):
    return args.num_hidden_layers - args.num_kv_shared_layers


def _extra_cache_slots(args, loop=None):
    loop = LOOP if loop is None else loop
    """(layer_idx, pass_no) for every extra cache: own-KV layers inside the loop, for each extra pass."""
    if not loop:
        return []
    s, e, n = loop
    own = [i for i in range(s, e) if i < _first_shared(args)]
    return [(i, p) for p in range(1, n + 1) for i in own]


_orig_make_cache = g.Model.make_cache


def _make_cache(self):
    caches = _orig_make_cache(self)
    for i, _ in _extra_cache_slots(self.args):
        if self.args.layer_types[i] == "full_attention":
            caches.append(KVCache())
        else:
            caches.append(RotatingKVCache(max_size=self.args.sliding_window, keep=0))
    return caches


def _text_model_call(self, inputs=None, cache=None, input_embeddings=None, per_layer_inputs=None):
    if input_embeddings is None:
        input_embeddings = self.embed_tokens(inputs)
    h = input_embeddings * self.embed_scale

    if self.hidden_size_per_layer_input:
        if per_layer_inputs is None:
            per_layer_inputs = self._get_per_layer_inputs(inputs, input_embeddings)
        per_layer_inputs = self._project_per_layer_inputs(h, per_layer_inputs)
    N = len(self.layers)
    pli = [per_layer_inputs[:, :, i, :] for i in range(N)] if per_layer_inputs is not None else [None] * N

    n_base = sum(1 for l in self.layers if l.self_attn.has_kv)   # own-KV layers come first (0..23 in E4B)
    if cache is None:
        base, extra = [None] * N, {}
    else:                                                          # same slot order as _make_cache
        base = list(cache[:n_base]) + [None] * (N - n_base)
        s, e, n = LOOP
        slots = [(i, p) for p in range(1, n + 1) for i in range(s, e) if i < n_base]
        extra = dict(zip(slots, cache[n_base:]))

    masks = self._make_masks(h, base)          # masks depend only on attention type + offset, same for every pass
    latest = [(None, None)] * N                # most recent (kvs, offset) produced by each layer
    for idx, p in schedule(N):
        layer = self.layers[idx]
        c = base[idx] if p == 0 else extra.get((idx, p))
        # own-KV layers always compute fresh K/V (from this pass's hidden state); only KV-shared layers borrow
        kvs, offset = (None, None) if layer.self_attn.has_kv else latest[self.previous_kvs[idx]]
        h, kvs, offset = layer(h, masks[idx], c, per_layer_input=pli[idx], shared_kv=kvs, offset=offset)
        latest[idx] = (kvs, offset)
    return self.norm(h)


if LOOP:
    g.Model.make_cache = _make_cache
    g.Gemma4TextModel.__call__ = _text_model_call
    print(f"[layer-loop] LAYER_LOOP={LOOP[0]}:{LOOP[1]}:{LOOP[2]} -> block {LOOP[0]}..{LOOP[1] - 1} runs "
          f"{LOOP[2] + 1}x, {len(schedule(42))} layer calls per token for a 42-layer model", flush=True)
