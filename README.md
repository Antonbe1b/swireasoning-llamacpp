# SwiReasoning for llama.cpp

A training-free, **entropy-gated explicit↔latent decoder** for [llama.cpp](https://github.com/ggml-org/llama.cpp).

This is a from-scratch port of the [SwiReasoning](https://arxiv.org/abs/2510.05069) method into the
llama.cpp decode path. Per generation step it reads the next-token **entropy** and decides how to
feed the model forward: in **explicit** mode it feeds the sampled token's embedding (normal AR
decoding); in **latent** mode it feeds a probability-weighted *soft* embedding `soft_emb = probs @ E`
— the model "thinks" in continuous space without committing words. A real token is still sampled
every step, so streaming, tool-calls, and stop conditions are unchanged; only the *input fed back*
differs.

The reference SwiReasoning implementation targets HuggingFace / vLLM. Feeding a continuous embedding
mid-generation needs an engine that accepts **soft embedding inputs** — which llama.cpp's standard
sampling loop does not expose. This repo adds exactly that, and proves it's numerically faithful.

## Results

Measured on a **27B model (Qwen3-family, iq4_xs) on a single RTX 3090**, fixed seed, temp 0.6,
shipping params (`alpha 0.5, window 256, max_switch_count 2`), 2048-token budget:

| Benchmark | CoT (vanilla) | SwiReasoning | Δ |
|---|---|---|---|
| **GSM8K** (N=200) | 92.0% @ 900 tok | **92.0% @ 414 tok** | same accuracy, **−54% tokens** |
| **MATH-500** (N=100) | 72.0% @ 1341 tok (38% hit cap) | **90.0% @ 892 tok (9% hit cap)** | **+18pp, −33% tokens** |

Pareto-superior: equal-or-better accuracy at roughly half the tokens, with the edge growing on
hard reasoning — vanilla CoT overthinks hard MATH problems into the token cap (→ truncated → wrong)
38% of the time; SwiReasoning converges and answers (9%).

### Faithfulness proof

```
./llama-swir -m model.gguf --swir-selftest
```

Decodes token `t` and compares the logits to decoding `E[t]` as an embedding at the same position:

```
selftest: tok    10  max|dLogit|=0.00000  PASS
selftest: tok   100  max|dLogit|=0.00000  PASS
...
selftest: PASSED (0 failures)
```

`max|dLogit| = 0` — bit-exact on the CPU path: embedding injection is numerically identical to
token decoding, so the soft-embedding path introduces no scale factor or drift. (GPU offload adds a
benign <0.2-logit dequant rounding on the embedding matrix for quantized models.)

## Build

Drop in as a standard llama.cpp example:

```bash
git clone https://github.com/ggml-org/llama.cpp
cp swireasoning.cpp llama.cpp/examples/swireasoning/
cp CMakeLists.txt   llama.cpp/examples/swireasoning/
echo 'add_subdirectory(swireasoning)' >> llama.cpp/examples/CMakeLists.txt
cd llama.cpp && cmake -B build && cmake --build build --target llama-swir -j
```

## Run

```bash
# SwiReasoning on (default)
./build/bin/llama-swir -m model.gguf -n 512 -p "If 3 pumps fill a tank in 4 hours, how long for 5 pumps?"

# vanilla CoT baseline for comparison
./build/bin/llama-swir -m model.gguf -n 512 -p "..." --swir-off

# tune the gate
./build/bin/llama-swir -m model.gguf -n 512 -p "..." --swir-alpha 0.5 --swir-window 256 --swir-max-switches 2
```

| flag | meaning | default |
|---|---|---|
| `--swir-off` | vanilla token decoding (baseline) | off |
| `--swir-alpha` | soft-embedding interpolation toward `<think>` | 1.0 |
| `--swir-beta` | explicit-embedding interpolation toward `</think>` | 0.7 |
| `--swir-window` | min steps before a mode switch is allowed | 512 |
| `--swir-max-switches` | soft→normal switches before convergence injection (overthinking control) | -1 (off) |
| `--swir-selftest` | run the bit-exact embedding round-trip test and exit | off |
| `--swir-verbose` | print mode switches | off |

## Server

`server-swir.h` is the self-contained swir math (params, per-slot state machine, soft-embedding
helpers) with no fork-specific dependencies. [INTEGRATION.md](INTEGRATION.md) describes wiring a
`--swir` flag + per-request `swireasoning: {...}` override into `llama-server`, decoding swir slots
in a separate embedding batch. The `eval/` scripts benchmark a running server.

## Benchmarks

```bash
pip install datasets                 # + math-verify and a SwiReasoning checkout for the MATH set
LLAMA_SWIR_BIN=./build/bin/llama-swir SWIR_MODEL=model.gguf python eval/eval_swir.py   # quick smoke
python eval/phase_c_eval.py 200 8090   # GSM8K vs a running --swir server
python eval/phase_c_math.py 100 8090   # MATH-500 (needs grader.py from the SwiReasoning repo)
```

## Why this exists

In June 2026 Rio de Janeiro's city government released [Rio 3.5 Open 397B](https://felloai.com/rio-3-5-open-397b/),
a frontier-benchmark model whose headline capability — "enhanced implicit reasoning" — *is*
SwiReasoning's entropy-gated latent mode. The catch: the release
[didn't include the implementing code](https://felloai.com/rio-3-5-open-397b/), and the capability was
described as requiring
[soft-embedding inputs "current tools like llama.cpp cannot provide."](https://www.kucoin.com/news/flash/rio-de-janeiro-government-opens-397b-parameter-ai-model-with-enhanced-implicit-reasoning)

So here it is: open, validated bit-exact, and running on a single 24 GB consumer GPU — no 397B, no
data center, no closed code.

## Caveats

- The benchmarks above are a solid **screen** (N=200 GSM8K + N=100 MATH-500), not the full sets.
- Part of the MATH +18pp comes from budget-fairness — vanilla CoT hits the 2048-token cap 38% of the
  time; at unbounded budget it would recover some accuracy. The finite-budget accuracy win *and* the
  token win are both robust.
- On the server path, swir slots decode in a separate embedding batch (minor latency under mixed
  concurrent load), and prompt-cache reuse of swir-generated spans is disabled (KV is computed from
  soft embeddings).

## Attribution & license

Implements the method from **SwiReasoning** (Shi et al., [arXiv:2510.05069](https://arxiv.org/abs/2510.05069),
[code](https://github.com/sdc17/SwiReasoning)). Built on [llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT) and developed against TheTom's [llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
fork. Full credits and an honest provenance note in [NOTICE.md](NOTICE.md). MIT licensed.
