"""mlx-lm OpenAI server + live activation capture for Gemma 4 (gemma4_text).

Runs the normal `mlx_lm.server` (same CLI args) and, in the same process, hooks every
forward pass (only while a viewer tab is connected) to capture, at the last token position:
  - per layer: residual input/output, attention / MLP / per-layer-embedding contributions
  - MLP neurons (GeGLU output) and residual stream, binned to 256 cells (int8, layer-RMS units)
  - logit lens: each layer's residual pushed through the final norm + unembedding
  - a fixed 64-d random projection of each layer's (unit) residual, for trajectory plots
  - once: pooled |W| thumbnails of every weight matrix
and streams it over Server-Sent Events to the web viewer at http://$VIZ_HOST:$VIZ_PORT.

Run:  python viz/serve_viz.py --model mlx-community/gemma-4-e4b-it-4bit --port 8000
(every argument is passed on to mlx_lm.server).
"""
import base64
import json
import os
import queue
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import gemma4_text as g
sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_loop  # noqa: E402,F401  (no-op unless LAYER_LOOP="start:end:loops" is set)

VIZ_PORT = int(os.environ.get("VIZ_PORT", "8765"))
VIZ_HOST = os.environ.get("VIZ_HOST", "127.0.0.1")  # 0.0.0.0 inside a container
BINS = 256
CLIP = 8.0       # int8 range covers +-CLIP x layer RMS
TOPK = 8
PROJ_D = 64      # trajectory projection dims
PROJ_CLIP = 0.6  # int8 range for projected unit vectors
THUMB = 32       # weight thumbnail size
HERE = Path(__file__).resolve().parent


def _arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


MODEL_ID = _arg("--model", "mlx-community/gemma-4-e4b-it-4bit")
API_PORT = int(_arg("--port", "8080"))

_enabled = threading.Event()  # set while at least one viewer is connected
_cap = {"layer": None, "mlp": {}, "L": {}}
_proj = None  # [hidden, PROJ_D] fixed random orthonormal projection (mx array)
_weights_evt = None
PROFILE = os.environ.get("VIZ_PROFILE") == "1"
_prof = {"last": None}
_cfg = {"lens": True, "attr": True}


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _bin_signed(v: mx.array) -> mx.array:
    """[N] -> [BINS]: the signed value with the largest magnitude in each bin."""
    n = (v.shape[0] // BINS) * BINS
    m = v[:n].reshape(BINS, -1)
    idx = mx.argmax(mx.abs(m), axis=1, keepdims=True)
    return mx.take_along_axis(m, idx, axis=1).squeeze(1)


def _rms(v):
    return mx.sqrt(mx.mean(v * v)) + 1e-6


def _norm(v):
    return mx.sqrt(mx.sum(v * v))


# ---------------------------------------------------------------- hooks
_orig_mlp_call = g.MLP.__call__
_orig_layer_call = g.DecoderLayer.__call__
_orig_model_call = g.Model.__call__


def _mlp_call(self, x):
    if not _enabled.is_set():
        return _orig_mlp_call(self, x)
    act = g.geglu(self.gate_proj(x), self.up_proj(x))
    if _cap["layer"] is not None:
        _cap["mlp"][_cap["layer"]] = act[0, -1]
    return self.down_proj(act)


def _layer_call(self, x, mask=None, cache=None, per_layer_input=None, shared_kv=None, offset=None):
    """Re-implementation of DecoderLayer.__call__ (dense path) that records each sub-block's
    contribution to the residual stream. MoE layers fall back to the original."""
    if not _enabled.is_set() or self.enable_moe:
        return _orig_layer_call(self, x, mask, cache, per_layer_input=per_layer_input,
                                shared_kv=shared_kv, offset=offset)
    _cap["layer"] = self.layer_idx
    rec = {"type": self.layer_type, "in": x[0, -1]}

    h = self.input_layernorm(x)
    h, shared_kv, offset = self.self_attn(h, mask, cache, shared_kv=shared_kv, offset=offset)
    h = self.post_attention_layernorm(h)
    rec["attn"] = h[0, -1]
    h = x + h

    residual = h
    m = self.mlp(self.pre_feedforward_layernorm(h))
    rec["mlp_raw"] = m[0, -1]
    m = self.post_feedforward_layernorm(m)
    rec["mlpo"] = m[0, -1]
    h = residual + m

    if (self.per_layer_input_gate is not None and self.per_layer_projection is not None
            and self.post_per_layer_input_norm is not None and per_layer_input is not None):
        residual = h
        gate = nn.gelu_approx(self.per_layer_input_gate(h))
        gate = mx.multiply(gate, per_layer_input)
        gate = self.post_per_layer_input_norm(self.per_layer_projection(gate))
        rec["ple"] = gate[0, -1]
        h = residual + gate

    if self.layer_scalar is not None:
        h = h * self.layer_scalar
    rec["out"] = h[0, -1]
    _cap["L"][self.layer_idx] = rec
    _cap["layer"] = None
    return h, shared_kv, offset


_tokenizer = None


def _tok():
    global _tokenizer
    if _tokenizer is None:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        path = MODEL_ID if os.path.isdir(MODEL_ID) else snapshot_download(MODEL_ID, local_files_only=True)
        _tokenizer = AutoTokenizer.from_pretrained(path)
    return _tokenizer


def _decode(i) -> str:
    try:
        return _tok().decode([int(i)])
    except Exception:
        return f"<{int(i)}>"


def _unembed(model, x):
    if model.tie_word_embeddings:
        out = model.model.embed_tokens.as_linear(x)
    else:
        out = model.lm_head(x)
    if model.final_logit_softcapping is not None:
        out = g.logit_softcap(model.final_logit_softcapping, out)
    return out


def _thumb(layer) -> dict | None:
    """Pooled |W| image (THUMB x THUMB) + stats for a (quantized) linear / embedding.
    Works one thumbnail-row of weight rows at a time so huge matrices (embeddings) stay small."""
    if layer is None or "weight" not in layer:
        return None
    W, quant = layer["weight"], "scales" in layer
    out_d = W.shape[0]
    ro = out_d // THUMB
    if ro == 0:
        return None  # smaller than the thumbnail grid
    rows, s1, s2, s_abs, n, in_d = [], 0.0, 0.0, 0.0, 0, None
    for r in range(THUMB):
        sl = slice(r * ro, (r + 1) * ro)
        if quant:
            b = layer.get("biases")
            w = mx.dequantize(W[sl], layer["scales"][sl], b[sl] if b is not None else None,
                              group_size=layer.group_size, bits=layer.bits, mode=layer.mode)
        else:
            w = W[sl]
        w = w.astype(mx.float32)
        in_d = w.shape[1]
        ri = in_d // THUMB
        if ri == 0:
            return None
        a = mx.abs(w)
        row = a[:, : ri * THUMB].reshape(ro, THUMB, ri).mean(axis=(0, 2))
        ss1, ss2 = mx.sum(w), mx.sum(w * w)
        sa = mx.sum(a)
        mx.eval(row, ss1, ss2, sa)
        rows.append(np.array(row)); s1 += float(ss1); s2 += float(ss2); s_abs += float(sa); n += w.size
    img = np.stack(rows)
    img = np.clip(img / (img.max() + 1e-12) * 255, 0, 255).astype(np.uint8)
    mean = s1 / n
    return {"shape": [int(out_d), int(in_d)], "img": _b64(img), "mean_abs": s_abs / n,
            "std": float(np.sqrt(max(s2 / n - mean * mean, 0))),
            "bits": int(layer.bits) if quant else 16}


def _build_weights_event(model):
    tm = model.model
    layers = []
    for lyr in tm.layers:
        at = lyr.self_attn
        mats = {
            "q": _thumb(at.q_proj), "k": _thumb(getattr(at, "k_proj", None)),
            "v": _thumb(getattr(at, "v_proj", None)), "o": _thumb(at.o_proj),
            "gate": _thumb(lyr.mlp.gate_proj), "up": _thumb(lyr.mlp.up_proj), "down": _thumb(lyr.mlp.down_proj),
            "ple_gate": _thumb(lyr.per_layer_input_gate), "ple_proj": _thumb(lyr.per_layer_projection),
        }
        mats = {k: v for k, v in mats.items() if v}
        params = sum(v["shape"][0] * v["shape"][1] for v in mats.values())
        layers.append({"i": lyr.layer_idx, "type": lyr.layer_type, "kv_shared": not at.has_kv,
                       "heads": at.n_heads, "kv_heads": at.n_kv_heads, "head_dim": at.head_dim,
                       "params": params, "mats": mats})
    return {"model": MODEL_ID, "thumb": THUMB, "layers": layers, "embed": _thumb(tm.embed_tokens),
            "hidden": int(model.args.hidden_size),
            "vocab": int(model.args.vocab_size),
            "ple_dim": int(getattr(model.args, "hidden_size_per_layer_input", 0) or 0)}


def _model_call(self, inputs, *args, **kwargs):
    global _proj, _weights_evt
    if not _enabled.is_set():
        return _orig_model_call(self, inputs, *args, **kwargs)
    _cap["mlp"].clear()
    _cap["L"].clear()
    t0 = time.perf_counter()
    logits = _orig_model_call(self, inputs, *args, **kwargs)
    try:
        if _weights_evt is None:  # one-time, in the generation thread (MLX is not shared across threads)
            _weights_evt = _build_weights_event(self)
            _publish(_weights_evt, event="weights")
        idx = sorted(_cap["L"])
        L = [_cap["L"][i] for i in idx]
        hid = L[0]["out"].shape[0]
        if _proj is None:
            q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((hid, PROJ_D)))
            _proj = mx.array((q * np.sqrt(hid / PROJ_D)).astype(np.float32))

        f32 = lambda v: v.astype(mx.float32)
        outs = mx.stack([f32(r["out"]) for r in L])                    # [nl, hid]
        ins = mx.stack([f32(r["in"]) for r in L])
        zeros = mx.zeros((hid,), mx.float32)
        attn = mx.stack([f32(r["attn"]) for r in L])
        mlpo = mx.stack([f32(r["mlpo"]) for r in L])
        ple = mx.stack([f32(r.get("ple", zeros)) for r in L])
        nrm = lambda a: mx.sqrt(mx.sum(a * a, axis=1))
        out_n, in_n = nrm(outs), nrm(ins)
        cos = mx.sum(outs * ins, axis=1) / (out_n * in_n + 1e-6)
        units = outs / (out_n[:, None] + 1e-6)
        traj = units @ _proj                                             # [nl, PROJ_D]

        # logit lens: every layer's residual through final norm + unembedding, in one batched matmul
        # (kept in the model's dtype; it's the single most expensive part of the capture)
        if _cfg["lens"]:
            lens_logits = _unembed(self, self.model.norm(outs.astype(L[0]["out"].dtype)))
            lens_top = mx.argmax(lens_logits, axis=1)
            lens_p = mx.exp((mx.max(lens_logits, axis=1) - mx.logsumexp(lens_logits, axis=1)).astype(mx.float32))
            del lens_logits
        else:
            lens_top = lens_p = mx.zeros((len(L),))

        # ---- direct logit attribution toward the top-1 output token ----
        # Freezing every RMSNorm's scale at its observed value makes the path from a neuron to the output
        # logit linear: logit += act_i * (W_down[:, i] * g_post / rms_mlp) . (u_out * g_final / rms_final) * scalars.
        attr = None
        if _cfg["attr"]:
            tm = self.model
            o_id = mx.argmax(logits[0, -1])
            u = f32(tm.embed_tokens(o_id[None])[0])
            hf = outs[-1]
            v = u * f32(tm.norm.weight) / mx.sqrt(mx.mean(hf * hf) + tm.norm.eps)
            scal = [f32(tm.layers[i].layer_scalar).reshape(()) if tm.layers[i].layer_scalar is not None else mx.array(1.0) for i in idx]
            after, acc = [None] * len(idx), mx.array(1.0)
            for j in range(len(idx) - 1, -1, -1):
                acc = acc * scal[j]; after[j] = acc
            scores, dla = [], []
            for j, i in enumerate(idx):
                lyr, r = tm.layers[i], L[j]
                vj = v * after[j]
                mr = f32(r["mlp_raw"])
                pn = lyr.post_feedforward_layernorm
                w = vj * f32(pn.weight) / mx.sqrt(mx.mean(mr * mr) + pn.eps)
                dp = lyr.mlp.down_proj
                if "scales" in dp:   # quantized model
                    col = mx.quantized_matmul(w[None].astype(dp["scales"].dtype), dp["weight"], scales=dp["scales"],
                                              biases=dp.get("biases"), transpose=False, group_size=dp.group_size,
                                              bits=dp.bits, mode=dp.mode)[0]
                else:                # full-precision model
                    col = w[None].astype(dp["weight"].dtype) @ dp["weight"]
                    col = col[0]
                scores.append(f32(_cap["mlp"][i]) * f32(col))
                dla.append(mx.stack([mx.sum(vj * f32(r["attn"])), mx.sum(vj * f32(r["mlpo"])),
                                     mx.sum(vj * f32(r.get("ple", zeros)))]))
            S = mx.stack(scores)                                           # [nl, neurons]
            flat = S.reshape(-1)
            pos_i = mx.argpartition(-flat, 12)[:12]
            neg_i = mx.argpartition(flat, 6)[:6]
            acts = mx.stack([f32(_cap["mlp"][i]) for i in idx]).reshape(-1)
            attr = {"o": o_id, "pos": pos_i, "neg": neg_i, "flat": flat, "acts": acts, "dla": mx.stack(dla),
                    "check": mx.sum(S, axis=1)}

        mlp_b = [_bin_signed(f32(_cap["mlp"][i])) / _rms(f32(_cap["mlp"][i])) for i in idx if i in _cap["mlp"]]
        mlp_r = [_rms(f32(_cap["mlp"][i])) for i in idx if i in _cap["mlp"]]
        res_b = [_bin_signed(o) / _rms(o) for o in outs]
        res_r = [_rms(o) for o in outs]
        probs = mx.softmax(logits[0, -1].astype(mx.float32))
        top = mx.argpartition(-probs, TOPK)[:TOPK]
        top_p = probs[top]
        arrs = [logits, out_n, in_n, cos, traj, nrm(attn), nrm(mlpo), nrm(ple), lens_top, lens_p,
                top, top_p, *mlp_b, *mlp_r, *res_b, *res_r]
        if attr:
            arrs += [attr["o"], attr["pos"], attr["neg"], attr["dla"], attr["check"]]
        t_build = time.perf_counter()
        if PROFILE:
            mx.eval(logits); t_fw = time.perf_counter(); mx.eval(lens_top, lens_p); t_ln = time.perf_counter()
        mx.eval(*arrs)  # one sync per forward pass
        t_eval = time.perf_counter()

        def q8(rows, clip):
            a = np.stack([np.array(r) for r in rows]) if isinstance(rows, list) else np.array(rows)
            return _b64(np.clip(np.round(a * 127 / clip), -127, 127).astype(np.int8))

        top_np, p_np = np.array(top), np.array(top_p)
        order = np.argsort(-p_np)
        shape = inputs.shape if inputs is not None else (1, 1)
        in_id = int(np.array(inputs[0, -1])) if inputs is not None else None
        rnd = lambda a, n=4: [round(float(x), n) for x in np.array(a)]
        _publish({
            "t": time.time(),
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "B": int(shape[0]), "L": int(shape[1]), "nl": len(L),
            "types": [r["type"] for r in L],
            "in": _decode(in_id) if in_id is not None and shape[1] == 1 else None,
            "in_id": in_id,
            "top": [[_decode(top_np[j]), float(p_np[j])] for j in order],
            "mlp_w": [int(_cap["mlp"][i].shape[0]) for i in idx if i in _cap["mlp"]],
            "mlp": q8(mlp_b, CLIP), "res": q8(res_b, CLIP),
            "mlp_rms": rnd(mx.stack(mlp_r)), "res_rms": rnd(mx.stack(res_r)),
            "in_norm": rnd(in_n, 2), "out_norm": rnd(out_n, 2), "cos": rnd(cos),
            "attn_n": rnd(nrm(attn), 2), "mlp_n": rnd(nrm(mlpo), 2), "ple_n": rnd(nrm(ple), 2),
            "lens": [[_decode(t), round(float(p), 4)] for t, p in zip(np.array(lens_top), np.array(lens_p))] if _cfg["lens"] else None,
            "traj": q8(traj, PROJ_CLIP), "traj_d": PROJ_D, "traj_clip": PROJ_CLIP,
            "attr": _attr_payload(attr, len(idx)) if attr else None,
        })
        if PROFILE:
            t_end = time.perf_counter()
            gap = (t0 - _prof["last"]) * 1000 if _prof["last"] else 0
            _prof["last"] = t_end
            print(f"[viz-prof] L={shape[1]} forward {1000*(t_fw-t_build):.0f}ms lens {1000*(t_ln-t_fw):.0f}ms rest {1000*(t_eval-t_ln):.0f}ms "
                  f"post {1000*(t_end-t_eval):.0f}ms outside {gap:.0f}ms", file=sys.stderr, flush=True)
    except Exception as e:  # never break generation because of the viewer
        import traceback
        print(f"[viz] capture error: {e!r}\n{traceback.format_exc()}", file=sys.stderr)
    return logits


def _attr_payload(attr, nl):
    flat, acts = attr["flat"], attr["acts"]
    n = flat.shape[0] // nl
    def rows(ix):
        ix = np.array(ix)
        vals, a = np.array(flat[mx.array(ix)]), np.array(acts[mx.array(ix)])
        out = [[int(k // n), int(k % n), round(float(v), 4), round(float(x), 3)] for k, v, x in zip(ix, vals, a)]
        return sorted(out, key=lambda r: -abs(r[2]))
    return {"token": _decode(int(np.array(attr["o"]))), "pos": rows(attr["pos"]), "neg": rows(attr["neg"]),
            "dla": [[round(float(x), 3) for x in r] for r in np.array(attr["dla"])],
            "mlp_check": [round(float(x), 3) for x in np.array(attr["check"])]}


g.MLP.__call__ = _mlp_call
g.DecoderLayer.__call__ = _layer_call
g.Model.__call__ = _model_call


# ---------------------------------------------------------------- SSE broadcast
_clients: list[queue.Queue] = []
_clients_lock = threading.Lock()


def _publish(evt: dict, event: str | None = None):
    data = json.dumps(evt, ensure_ascii=False)
    msg = (f"event: {event}\n" if event else "") + f"data: {data}\n\n"
    with _clients_lock:
        for c in _clients:
            try:
                c.put_nowait(msg)
            except queue.Full:
                pass  # slow viewer: drop frames rather than stall generation



class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = queue.Queue(maxsize=256)
            with _clients_lock:
                _clients.append(q)
                _enabled.set()
            try:
                hello = {"model": MODEL_ID, "bins": BINS, "clip": CLIP, "api_port": API_PORT, "lens": _cfg["lens"]}
                self.wfile.write(f"event: hello\ndata: {json.dumps(hello)}\n\n".encode())
                if _weights_evt is not None:
                    self.wfile.write(f"event: weights\ndata: {json.dumps(_weights_evt)}\n\n".encode())
                self.wfile.flush()
                while True:
                    try:
                        self.wfile.write(q.get(timeout=15).encode())
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with _clients_lock:
                    _clients.remove(q)
                    if not _clients:
                        _enabled.clear()
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if self.path == "/config":
            body = json.loads(self.rfile.read(n) or b"{}")
            for k in ("lens", "attr"):
                if k in body:
                    _cfg[k] = bool(body[k])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(_cfg).encode())
            return
        if self.path != "/prompt":
            return self.send_error(404)
        text = json.loads(self.rfile.read(n) or b"{}").get("text", "").strip()
        if text:
            threading.Thread(target=_send_prompt, args=(text,), daemon=True).start()
        self.send_response(202)
        self.end_headers()


def _send_prompt(text: str):
    body = json.dumps({
        "model": MODEL_ID, "max_tokens": 400,
        "messages": [{"role": "user", "content": text}],
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{API_PORT}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=600).read()
    except Exception as e:
        print(f"[viz] prompt error: {e!r}", file=sys.stderr)


def _serve_viz():
    srv = ThreadingHTTPServer((VIZ_HOST, VIZ_PORT), Handler)
    srv.daemon_threads = True
    print(f"[viz] activation viewer on http://{VIZ_HOST}:{VIZ_PORT}", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    threading.Thread(target=_serve_viz, daemon=True).start()
    threading.Thread(target=_tok, daemon=True).start()  # warm the tokenizer
    from mlx_lm.server import main

    sys.argv = ["mlx_lm.server"] + sys.argv[1:]
    main()
