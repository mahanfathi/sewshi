# Adding a model to sewshi

Follow this checklist when adding a model, changing a version or tuning an existing
alias. Run commands from the repo root after `uv run --locked sewshi init --dev` and
`source .venv/bin/activate`. Run live checks on a Spark set up with the
[installation guide](../README.md). Switching models affects everyone using it.

Record results in the [validation log](validation.md). Look for `muse-15` for a
loader backport and separate drafter, `inkling-mini` for image sizing, `super` for
memory limits and `embed` for embedding checks. **[test]** marks automated checks.

## 1. Decide whether it fits

- [ ] **Memory.** A first estimate: weights (the safetensors index `total_size`, plus any drafter) + `kv_cache_gib` + 10–20 GiB of runtime (measured: inkling-mini 6 at rest and 11 under load, coder 11–18, super ~13) must fit in idle MemAvailable (~116–118 GiB) minus the embedding models that stay beside it (`embed`: about 16 GiB) and minus the 10 GiB floor, so about 90 GiB. The measurement in step 4 decides (with `embed` loaded). Models over ~80 GB cannot run here (beside `embed`; giving one a matrix set of its own would unload `embed` whenever it loads, and every document request would then evict it): write down why (sizes, smallest quant, what it would take) in the research doc and the [registry guide](../config/README.md), as for Muse Spark Open and Inkling 2 Small.
- [ ] **Engine.** The architecture must be in a vLLM **release** image: an unsuffixed CUDA 13 arm64 tag, pinned tag@digest. Anything else (a launch build like `inkling-2-mini`) is an exception the user approves, noted in the image's comment in `config/models.yaml` and in AGENTS.md and CLAUDE.md, with the plan to move to a release through a canary. Never `latest`, `nightly`, `cu134-*` or `-cu129`.
- [ ] **Downloads.** Ask the user before anything over about 30 GB in total.
- [ ] **Research.** Model card (license, gating, context, quantization, chat template or renderer, reasoning controls, limitations), vLLM recipe and support PRs, known bugs, other Spark users' reports. Add a section to the research doc.

## 2. Pin

- [ ] Full 40-character revision sha for the weights and for any separate drafter (`sewshi doctor` checks every blob against it).
- [ ] Image: index digest from `docker buildx imagetools inspect <ref>`, its arm64 child digest and compressed size (`sewshi download` refuses a non-arm64 image).

## 3. Write the registry entry

In `config/models.yaml`; a model that replaces a live alias first gets a canary name (`coder-next`) and takes over the alias only after this whole recipe passes.

- [ ] `name`, `description` (what it is good for, speed here, anything unusual), `repo`, `revision`, `image`.
- [ ] Memory: `kv_cache_gib` (a fixed KV pool) and `gpu_memory_utilization` (only the startup gate on MemAvailable, at most 0.75). For hybrid, sliding-window or speculative models, vLLM also reserves blocks for in-flight tokens; the startup line `GPU KV cache size: N tokens, Maximum concurrency for <max_model_len> tokens per request: Nx` must show at least 1x.
- [ ] `max_model_len`, `max_output`, `capabilities` (tools, reasoning, vision), `tool_parser` and `reasoning_parser` (never `hermes`; rewrite `qwen3_xml` to `qwen3_coder`).
- [ ] `args`: `--load-format fastsafetensors`, `--max-num-seqs 4`, `--enable-prefix-caching`, `--async-scheduling`, `--max-num-batched-tokens` (on vision models it also bounds the image size: check the processor; Inkling's never downscales). Add `--override-generation-config '{"max_new_tokens": N}'` when the card warns of reasoning loops (Open WebUI sends no `max_tokens`). It is a server-wide ceiling (every request gets min(max_tokens, N)), so N must equal `max_output`; the registry checks.
- [ ] `speculative`, if any: the drafter pinned with `"revision"` inside; DFlash/DSpark-style drafters on vLLM >= 0.30 keep `attention_backend: TRITON_ATTN` (#60174) unless the drafter brings its own kernel, and the prefix test decides.
- [ ] `env`: `CUDA_CACHE_PATH`/`CUDA_CACHE_MAXSIZE` (keeps the driver's PTX cache), `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm` for FlashInfer CUTLASS NVFP4 models, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` for long prefills.
- [ ] `chat_template` only if the repo's template breaks a client; the file goes in `deploy/templates/` with a render test in `tests/test_templates.py`. Check first whether vLLM renders the model itself (Inkling 2 ignores `--chat-template`).
- [ ] `thinking` (required for reasoning models): only the levels the model really has, lowest first, as request-body fields; `high: {}` is its default. Off (`instant`) only if it truly stops thinking. **Never rename or remove a level key later**: Open WebUI rejects a saved pick that no longer exists. `variants` name the levels agents ask for by name (the first one is what `current` uses).
- [ ] `agents`: `false` until an opencode multi-turn tool session passes (step 7); `ttl` for very large models.
- [ ] **[test]** `uv run pytest`: the registry validates (pins, parsers, levels, memory gate, output ceiling), configs render, `sewshi api` snippets for every level round-trip, and tab completion offers exactly the levels the model accepts (it reads the registry, so there is nothing to add for it). The docs checks (`tests/test_docs.py`) fail until step 8.
- [ ] `sewshi render`; `llama-swap -validate` runs as part of it.

## 4. Download and start

- [ ] `sewshi download <alias>`, then `sewshi doctor` (check the weight hashes and resolve warnings for the models in use).
- [ ] `sewshi up` (restarts llama-swap when its config changed; the default model reloads).
- [ ] Cold start: `sewshi use <alias>` while `journalctl --user -u sewshi-llama-swap -f` runs. Note the weight load time, the KV line above, padding warnings, compile and autotune time, and any error. For models over ~60 GB, log memory and temperature every second (see the `super` entry in `docs/validation.md`).
- [ ] Warm swap: `sewshi use <default>`, then `sewshi use <alias>` again. Record both times.
- [ ] Memory: MemAvailable at least 10 GiB 60 s after the model is healthy.

## 5. Accept

- [ ] **[test]** `sewshi accept --model <alias>`: every M1-M3 test passes. That covers auth, streaming, tool calls, multi-turn, the nine-answer prefix-cache test (the #60174 check for drafters), exposure, the Open WebUI menu and Thinking slider, every thinking level, variants, `current`, the Responses and Messages APIs, every effort name agents send, every level through the request `sewshi api` prints, and a two-turn `sewshi chat` session.
- [ ] **[test]** The same through the tailnet: `sewshi accept --model <alias> --base-url "$API_BASE_URL"`, where `API_BASE_URL` is the full HTTPS URL ending in `/v1` from `sewshi info`.
- [ ] **[test]** For a large model or a memory change: `sewshi accept --model <alias> -k swap` (M4: MemAvailable stays at least 10 GiB through every swap).

## 6. Measure

The scripts in `scripts/checks/` do the measurements below; run them with `.venv/bin/python -I scripts/checks/<script> <alias>` (their docstrings say more). The one exception is `embedcheck.py`, whose reference needs torch and transformers, which sewshi's own environment does not have: run it with `/path/to/torch-env/bin/python -I` (it refuses before starting anything otherwise).

- [ ] `sewshi bench <alias> --runs 5`: time to first token and decode speed on short and ~9K-token prompts (prose), and `codebench.py` for code.
- [ ] Each candidate setting (a drafter, its depth, the batch size) as a canary against the plain recipe, on prose and on code. Keep a setting only when it wins and passes step 5.
- [ ] Thinking levels: the `thinking` test reports tokens per level; for levels that are only hints, `efforts.py` samples each level on three prompts before you trust the order.
- [ ] Vision: `vision.py` sends images of 1024, 2048 and 4032 px (a 12 MP photo); write down the largest that works and what happens above it.
- [ ] Tools: `toolstream.py` streams a tool call with an 8-16 KB argument; it must finish at normal speed with `/health` answering at once (vllm#69297 stalled the server on some builds).
- [ ] For big models, `memlog.sh` logs MemAvailable, memory pressure and GPU temperature every second while you load and test.

## 7. Clients

- [ ] Every level answers the request `sewshi api <alias> -e <level>` prints (accept's `api` test sends that body; `--send` itself is unit-tested). Try one level with `--stream --send` by hand.
- [ ] `sewshi chat <alias> --auto -p "…"` completes a tool-using task (accept's `chat` test: two turns in one session that need the conversation's memory). Without `--auto`, `-p` refuses edits and commands. For `agents: true`, also an interactive multi-turn session in `sewshi chat <alias>`.
- [ ] If `agents` changed, tell the user to re-copy `sewshi client-config opencode|codex|claude` to the laptop.

## 8. Document

- [ ] `docs/validation.md`: pins, start and swap times, KV and memory, accept results, bench rows, decisions and failures, with dates.
- [ ] **[test]** A row for the alias in the AGENTS.md, CLAUDE.md and README.md model tables, and in README's thinking table (for models with levels), and the alias in `docs/validation.md`. Not tested: the switch times in README.md and per-client notes in docs/clients.md; update them too. (`uv run pytest` stays red while a canary sits in the registry: remove it, or document it.)
- [ ] The research doc: sources, decisions, open bugs, and what would change the decision (for example the next vLLM release).
- [ ] Keep AGENTS.md and CLAUDE.md identical and correct any outdated research notes.

## 9. Finish

- [ ] Remove canaries from the registry, `sewshi up`, `sewshi use <default>`.
- [ ] No stray containers or processes: `docker ps --filter label=sewshi.managed=1` shows only the loaded chat model and the embedding models (`sewshi-embed`), `docker ps --filter label=sewshi.check=1` shows nothing (`scripts/checks/embedcheck.py`'s container); stop any loggers you started.
- [ ] Commit only when the user asks.

## Embedding models

An embedding model (`embedding_models:` in `config/models.yaml`; `embed` is the worked example, 2026-12-05) stays loaded beside every chat model instead of swapping with them, and Open WebUI embeds documents with the first one. The recipe above applies, with these differences:

- [ ] **No canary alias.** Every embedding model sits beside every chat model, `super` included, and their gates share a budget of 0.20, so a second one (`embed-next`) does not fit. A new pin, image or recipe for `embed` changes it in place, after proof: copy `config/models.yaml`, change the entry in the copy, and run `scripts/checks/embedcheck.py <alias> --registry <copy>` (with sewshi down, or after `sewshi unload <alias>`, to make room). Only when it passes, change the real entry, `sewshi up`, run `sewshi accept --model <alias>`, and re-index if the vectors changed (a new model or revision, not just an image). Its `documents` test always exercises the model Open WebUI uses, the first one.

- [ ] **Fit beside the biggest chat model.** It is resident while `super` runs (about 86 GiB): its measured footprint must leave MemAvailable at least 10 GiB with `super` loaded, and every chat model's startup gate must still pass with it resident (idle MemAvailable minus its footprint at least the chat model's gate; `super`'s is 91.3 GiB). Set `gpu_memory_utilization` to cover its measured start-up peak; the registry caps the embedding models' gates together at 0.20.
- [ ] **Engine.** `render` adds `--runner pooling --convert embed`; without them vLLM serves a `*ForCausalLM` checkpoint as a chat model whenever the sentence-transformers files are missing. vLLM takes the pooling (last token, mean or CLS) and the normalization from `modules.json` and `1_Pooling/config.json`: check them against the card.
- [ ] **Registry fields.** `dimensions` (the vector length); `query_prefix`, if the model was trained with an instruction in front of search queries (documents get none); `kv_cache_gib` holding at least one `max_model_len` input (bytes per token = layers × KV heads × 2 × head_dim × 2 in BF16; keep the KV in BF16); in `args`, `--hf-overrides '{"is_matryoshka":true}'` when the model supports shorter vectors (vLLM refuses `dimensions` otherwise) and a `--max-num-seqs` sized for batches. No thinking levels, parsers, drafter, chat template or `max_output`: the registry refuses them, and generation-only flags such as `--async-scheduling`.
- [ ] **Correct vectors before anything else.** Start the container by hand on a spare loopback port and compare its vectors with the model card's own code (cosine at least 0.999, short and near-full-length inputs), check that `/tokenize` ends with the end-of-text token the model pools on, that `dimensions` equals the full vector's start rescaled, and that a batch equals one-by-one requests. Try `--load-format fastsafetensors` only with the same comparison (it once corrupted embeddings on a GB10, vllm#33954). `docs/validation.md`'s `embed` entry lists the checks and numbers.
- [ ] **[test]** `sewshi accept --model <alias>`: vectors, every query landing on its passage, batch equals single, the OpenAI SDK's base64 transfer, `dimensions`, a near-full-length input and a refused over-long one, and a document chat in Open WebUI; `sewshi accept -k swap` swaps through every chat model with it loaded and watches memory.
- [ ] `sewshi bench <alias>`: a query's latency and indexing speed (32 passages of ~350 tokens, one ~11K-token text).
- [ ] **Replacing the one Open WebUI uses** means re-embedding every stored document: vectors of two models never mix. `sewshi up` says how many files, knowledge bases and memories to re-index.
