# Gemma 4 activation viewer

Watch a small language model think, live. This project hooks into the forward pass of
**Gemma 4** (running on [MLX](https://github.com/ml-explore/mlx) / [mlx-lm](https://github.com/ml-explore/mlx-lm))
and streams what happens inside every layer to a web page while the model generates text.

It is meant for learning how transformers work. It ships **no model weights**: you pick a model on
Hugging Face and it is downloaded on first start.

![The viewer frozen on the step where Gemma 4 E4B predicts "Paris"](docs/screenshots/overview.png)

*Asked "What is the capital of France?", the model is about to write " Paris". Left: the token's path through
all 42 layers, with each layer's attention / MLP / per-layer-embedding update and what the model would predict if
it stopped there. Right: the neurons that pushed hardest toward " Paris", and the token's trajectory through the
layers.*

What you can see, per generated token:

- **Token journey**: the residual stream entering and leaving each of the 42 layers, split into the attention,
  MLP and per-layer-embedding contributions
- **Step inspector**: step through the generation token by token and layer by layer (← → ↑ ↓, space to play)
- **Logit lens**: what each layer would predict if the model stopped there
- **Trajectories**: each token's path through the layers, in a fixed 64-d random projection
- **MLP neurons and residual stream**: heatmaps of the current token, layer activity over time
- **Direct logit attribution**: which layers pushed the chosen token up
- **Weights**: pooled |W| thumbnails of every weight matrix

![Logit lens: " Paris" only becomes the prediction around layer 31](docs/screenshots/logit-lens.png)

*Logit lens over the last few tokens: early layers predict noise, the answer forms in the last third of the
network.*

![MLP neuron and residual stream heatmaps for one token](docs/screenshots/heatmaps.png)

*Every MLP neuron and every residual-stream dimension, for one token, across all layers.*

It also includes `viz/layer_loop.py`, an experiment that re-runs a block of layers several times per token
(`LAYER_LOOP=16:28:3`).

The model is served as a normal **OpenAI-compatible API** on port 8000, so you can also drive it from any
chat client or agent and watch the activations in the viewer at the same time. Capture only runs while a viewer
tab is open.

## Quick start (Docker)

```bash
git clone https://github.com/lfroment0/gemma4-activation-viewer
cd gemma4-activation-viewer
docker compose up --build
```

Open <http://localhost:8765>, type a prompt and press **Send**. The first start downloads the model
(about 4 GB) into the `data` volume; later starts reuse it.

**Memory**: the default 4-bit Gemma 4 E4B needs about 6 GB of RAM in the container. Docker Desktop's
default limit is often lower: raise it in *Settings → Resources → Memory* (8 GB or more).

**Speed**: the Docker image uses MLX's CPU backend, so it runs on any machine but is much slower than on a GPU. For speed:

- **Apple Silicon**: run natively instead of in Docker (Docker can't reach the Mac's GPU), see below
- **NVIDIA GPU** (Linux, with the NVIDIA Container Toolkit):
  `docker compose -f compose.yaml -f compose.cuda.yaml up --build`

Use the API from other tools:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mlx-community/gemma-4-e4b-it-4bit",
  "messages": [{"role": "user", "content": "Explain attention in one sentence."}]
}'
```

The `model` field must be the same value as `MODEL`.

## Run natively (macOS on Apple Silicon, or Linux)

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 and the dependencies on first run.

```bash
./serve.sh                                   # default model
MODEL=mlx-community/gemma-4-e2b-it-4bit ./serve.sh   # any other Gemma 4 text model
```

## Choosing a model

`MODEL` can be any Gemma 4 model that mlx-lm can load (the hooks are written for mlx-lm's `gemma4_text`
architecture): either a Hugging Face repo already in MLX format, or a local folder.

To use a model that is only published in regular Hugging Face format (for example a fine-tune), quantize it
to 4-bit MLX first:

```bash
docker compose run --rm viewer convert <hf-org>/<model> my-model
MODEL=/data/models/my-model docker compose up
```

(natively: `uv run --with mlx-lm mlx_lm.convert --hf-path <hf-org>/<model> --mlx-path models/my-model -q`)

### Comparing a model with a modified version of itself

A good exercise is to run the original model and a modified one (a fine-tune, or one whose refusal behaviour was
removed by directional ablation, e.g. with [Heretic](https://github.com/p-e-w/heretic)) on the same prompts and
compare the logit lens and the layer contributions: you can see at which layers the two start to diverge.
Convert each one as above and switch `MODEL` between them.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `mlx-community/gemma-4-e4b-it-4bit` | Model to serve (HF repo or local path) |
| `PORT` | `8000` | OpenAI-compatible API |
| `VIZ_PORT` | `8765` | Web viewer |
| `MAX_TOKENS` | `8192` | Default max tokens per request |
| `LAYER_LOOP` | empty | `START:END:LOOPS`, re-run layers START..END-1 LOOPS extra times |
| `HF_TOKEN` | empty | Only for gated models |

With Docker, put them in a `.env` file (see `.env.example`).

## How it works

`viz/serve_viz.py` starts the stock `mlx_lm.server` in the same process and monkey-patches three methods of
mlx-lm's Gemma 4 implementation (`MLP.__call__`, `DecoderLayer.__call__`, `Model.__call__`). The patched
`DecoderLayer` is a re-implementation of the original that records each sub-block's contribution to the residual
stream at the last token position. After each forward pass the captured tensors are reduced on the device (binned
to 256 cells, int8), and streamed to the browser over Server-Sent Events. `viz/index.html` is a single
self-contained page, without external dependencies.

Because the hooks re-implement mlx-lm internals, they are tied to the pinned `mlx-lm` version in
`requirements.txt`.

## Layout

```
viz/serve_viz.py     server + activation capture hooks
viz/index.html       the viewer (no build step)
viz/layer_loop.py    optional layer looping
docs/screenshots/    images used in this README
Dockerfile, compose*.yaml, docker/entrypoint.sh
serve.sh             native run
```

## License

MIT, see [LICENSE](LICENSE). Models and datasets you download are under their own licenses
(Gemma 4: see its model card).
