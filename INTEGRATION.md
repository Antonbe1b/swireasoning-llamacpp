# Integrating SwiReasoning into llama-server

`server-swir.h` is the self-contained swir math used by the server path: the per-request
params (`swir_params`), per-slot runtime state machine (`swir_runtime`), the shared
read-only embedding matrix (`swir_model_data`), and the helpers that build the embedding to
feed for the next step (`swir_build_last_emb`, `swir_inject_triggers`, `swir_is_endthink`).

It has **no** dependency on any particular fork's internals — it includes only `llama.h`. To
wire it into your own `llama-server`:

1. **Add a launch flag + per-request param.** Expose `--swir` (sets the default) and accept a
   per-request `swireasoning: {enabled, alpha, window, max_switch_count}` JSON object that maps
   onto `swir_params`. `{enabled: false}` must leave decoding byte-identical to vanilla.

2. **Load `E` once.** At model load, fill a `swir_model_data` with the row-major
   `token_embd.weight` matrix (dequantized to host float) plus the `<think>` / `</think>` /
   newline embeddings and the convergence/termination token ids. This is shared read-only
   across slots. (Reading `token_embd.weight` needs the internal model header in your TU; keep
   that include confined to one file.)

3. **Decode swir slots in a separate embedding batch.** The server's shared decode batch is
   token-only. Pull slots whose request has swir enabled out of the token batch and decode them
   in a dedicated embedding batch (`llama_batch_init(n, n_embd, 1)`), feeding the `last_emb`
   produced by `swir_build_last_emb` for each. A real token is still **sampled** every step
   (streaming / tool-calls / stop conditions are unchanged) — only the *input fed back* differs.

4. **Guard the empty-token-batch case.** On a swir-only iteration the token batch can be empty;
   make sure your "no tokens to decode" assertion also accounts for the embedding batch.

The standalone `swireasoning.cpp` in this repo is the reference for the exact per-step order
(softmax → entropy → mode update → sample → inject → build next embedding), and `--swir-selftest`
proves the embedding injection is numerically faithful before you trust the decode path.

> A complete reference server integration exists in the author's turboquant fork; the steps
> above reproduce it on any recent llama.cpp `server-context` without that fork's other changes.
