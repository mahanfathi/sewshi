# Validation log

Results from one 128 GB DGX Spark. Measurements depend on the model, prompt,
driver and cache state. The [registry](../config/models.yaml) holds the active pins.
Earlier experiments below include configurations that have since been retired.

[Platform](#platform-2026-10-19) · [Model pins](#pins-verified) · [Embeddings](#embeddings-embed-qwen3-embedding-4b-on-v0320-2026-12-05) · [Glimmer 1.5](#muse-glimmer-15--muse-15-2026-12-19)

## Platform (2026-10-19)

| Item | Value |
|---|---|
| Kernel / driver / CUDA | 7.0.0-1019-nvidia / 580 / 13.0 |
| Docker / Compose / buildx | 29.6.2 / v5.2.0 / v0.35.0, NVIDIA Container Toolkit 1.20.1 in CDI mode |
| Tailscale | 1.104.1, HTTPS certificates **off** (CertDomains null) |
| MemTotal / MemAvailable idle | 121.7 GiB / 118 GiB |

## Pins verified

| Artifact | Pin | How |
|---|---|---|
| llama-swap | v265 (`d1e743f`), tarball sha256 `3401097b…a80280` | release checksums file; `-version`; `sewshi download` re-checks the hash |
| vllm/vllm-openai:v0.31.0 | index `sha256:c1c9f6fd…a8e67c3` (arm64 `sha256:3f7dd5b7…5d2b971`) | `docker buildx imagetools inspect`; pulled by digest; `.Architecture` = arm64; entrypoint `["vllm","serve"]` |
| vllm/vllm-openai:v0.32.0 | index `sha256:befccf0e…7c5b34` (arm64 `sha256:6ff5ff0d…10bd4bc`, 10.3 GB compressed) | imagetools inspect; pulled by digest; arm64 |
| vllm/vllm-openai:v0.28.0 | index `sha256:61fc8a89…2039b14` | imagetools inspect; pulled; arm64 |
| open-webui:v0.12.3 | index `sha256:a537bbe1…0542def` (arm64 `sha256:bd153a1f…0887`) | imagetools inspect; pulled; arm64 |
| nvidia/Qwen3.6-35B-A3B-NVFP4 | `1355db6a…c5`, 21.82 GiB | `sewshi doctor`: every LFS file links to the blob sha256 the Hub lists for that revision |
| nvidia/Qwen3.8-27B-NVFP4 + z-lab/Qwen3.8-27B-DFlash2 | `482ca0f3…` + `50307d4c…` | `sewshi doctor` blob-hash check |
| nvidia/Muse-Glimmer-30B-NVFP4 + meta-models/Muse-Glimmer-30B-assistant | `47818374…` + `e8192f3a…` | same |
| ornith-ai/Ornith-1.5-35B-A3B-NVFP4 | `94e431d9…` | same |
| vllm/vllm-openai:inkling-2-mini (launch build, not a release) | index `sha256:c2dc759f…1449e` (arm64 `sha256:ecdf0ccc…d648`, 11.29 GB compressed) | imagetools inspect (2026-12-03); pulled by digest; arm64; vLLM 0.1.dev25855+g7cb5dae22, CUDA 13.0.3, torch 2.14.0+cu130, Python 3.14, FlashInfer 0.7.4 |
| thinkingmachines/Inkling-2-Mini | `fcd43a42…` (20.19 GB: 19.53 GB weights + 0.64 GB DSpark draft) | `sewshi doctor` blob-hash check |
| v0.32.0 image contents | vllm 0.32.0, fastsafetensors 0.5.0, flashinfer 0.7.0.post1 (+cubin, jit-cache cu130), cuDNN 9.20.0.48, torch 2.13.0+cu130, transformers 5.19.0 | `pip list` in the image |
| v0.31.0 image contents | vllm 0.31.0, fastsafetensors 0.4.0, instanttensor 0.2.0, flashinfer 0.7.0.post1 (+cubin, sm121a jit-cache), cuDNN 9.20.0.48, torch 2.13.0+cu130, transformers 5.17.0 | `pip list` in the image |
| v0.28.0 image contents | vllm 0.28.0, fastsafetensors 0.3.3, flashinfer 0.6.16.post3 (+cubin, jit-cache cu130), cuDNN 9.20.0.48, torch 2.13.0+cu130, transformers 5.15.1 | `pip list` in the image |

## Startup and swap times (`coder`)

| Configuration | docker run → ready | Weights | Compile | Engine init |
|---|---|---|---|---|
| first start, `--load-format safetensors`, cold caches | 264 s | 120 s + 20 s (MTP) | 17.7 s | 79 s (incl. FlashInfer autotune 6 s) |
| warm caches, safetensors | 228 s | 142 s + 16 s | 0.5 s | 35 s |
| warm caches, fastsafetensors, `--kv-cache-memory-bytes` 12 GiB | 78–85 s | 9 s + 5 s | 0.6 s (AOT cache hit) | 32 s |
| **v0.32.0** (live since the M5 canary), warm caches, fastsafetensors 0.5.0 | **66–71 s** | 7 s + 2 s | 0.3 s | 28 s |
| v0.28.0 (`coder-028` canary), warm caches, fastsafetensors 0.3.3 | 102 s | 20 s + 4 s | 8.5 s | 24 s |

Rows above the v0.32.0 row are v0.31.0. Swap times are `sewshi use` wall time from another loaded model, so they include stopping it.

- Loading with safetensors is CPU-bound (one core at ~90%) at ~160 MB/s: GB10 pays ~2 ms per tensor and coder has 124K tensors. Fastsafetensors removes that cost.
- `deep` (v0.28.0) first start: 461 s, of which FlashInfer autotune 3.5 min (116 configs, now cached), torch.compile 40 s and graph capture 59 s. Warm swaps: 111–115 s.
- **`deep` on v0.32.0** (live since 2026-10-20): first start 838 s, of which torch.compile 37 s, FlashInfer autotune 11 min 10 s (132 configs) and graph capture 36 s. Warm swaps **72–77 s**: weights 3.1 s + 0.7 s, engine init 42–48 s. That needs `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm`; without it every warm swap re-profiles `fp4_gemm` and takes 719 s (see the round-2 canaries).
- `muse` (v0.28.0) first start 371 s; warm swaps 149–199 s: weights 15–28 s, FlashInfer autotune pass ~52 s even with every config a cache hit, graph capture 25 s.
- `muse` on v0.31.0 (live since the M5 canary): first start 230 s (compile 59 s, first autotune 73 s); warm swaps 126–142 s: weights 3.5 s + 0.9 s, graph capture 4 s, and the **same ~52 s autotune pass**. That pass was not tuning but the CUDA driver JIT-compiling ~190 MB of PTX with the GPU idle, which a `--rm` container redoes at every start. With the driver cache kept in the per-tag `vllm` mount (live since 2026-10-20) the pass takes 6.5 s, engine init 25 s and a **warm swap 61 s** (round-2 canaries).
- `ornith` (v0.31.0) first start 122 s; warm swaps 78–91 s. On v0.32.0 (live since M5): first start 99 s, warm swap 63 s.
- **M4 swap test** (`sewshi accept -k swap`, 2026-10-19 ~21:05): coder → deep 111 s → muse 371 s (cold) → ornith 122 s (cold) → coder 79 s. MemAvailable, sampled every 0.5 s, never fell below 21.2 GiB during swaps and was ≥ 65.8 GiB 60 s after each load. The memory guard rule (≥ 10 GiB) held throughout.
- **M4 swap test, second run** (all caches warm, now also sending `current` after each load): coder → deep 112 s → muse 189 s → ornith 89 s → coder 79 s. `current` never swapped the loaded model out. MemAvailable ≥ 21.0 GiB during swaps, ≥ 66.8 GiB 60 s after each load.
- **Prefix-cache test with nine answers**: deep (DFlash, hybrid GDN, v0.28.0) 15,697 tokens, 105,472 served from the cache, all exact; muse 10,151 tokens, 80,384 from the cache, all exact; coder 102,912 from the cache, all exact; ornith passed the three-answer version.
- **`inkling-mini`** (launch image, 2026-12-03): fastsafetensors loads the 18.24 GiB checkpoint in 2.8 s (Spark reports: 100–120 s with the default loader). First start 86 s (FlashInfer autotune 5 s, ~29 s of first-run kernel compiles, graph capture 1 s); warm swap **25 s** without the draft. The live recipe (DSpark, 8,192 batched tokens): 33 s cold and warm, weights 19.08 GiB in 5.4 s, engine init 12 s.
- vLLM logs a negative CUDA-graph memory estimate on v0.28.0 (`took -22 GiB`, #44740); harmless here because `--kv-cache-memory-bytes` skips the profile-based sizing.
- KV cache with 12 GiB fixed: 1,012,483 tokens (3.86 × 262K). Model weights 21.99 GiB. MemAvailable with only `coder` loaded: ~66–72 GiB.

## Latency (`sewshi bench`, concurrency 1, temperature 0.6, 512 output tokens)

Current live recipes. Decode is the median with the min–max range in brackets (bench prints the range since the M5 runs; earlier rows have medians only).

| Model | Image | Prompt | TTFT | Decode | Runs |
|---|---|---|---|---|---|
| coder (MTP k=3) | v0.32.0 | 49 tokens | 0.08 s | 100.7 tok/s (95.8–114.2) | 5 |
| coder | v0.32.0 | 9,277 tokens | 1.24 s | 111.0 tok/s (103.5–115.2) | 5 |
| deep (DFlash k=8) | v0.32.0 | 91 tokens | 0.24 s | 23.9 tok/s (23.2–24.7) | 5 |
| deep | v0.32.0 | 9,320 tokens | 3.58 s | 29.9 tok/s (27.2–34.6) | 5 |
| muse (DFlash k=15) | v0.31.0 | 81 tokens | 0.40 s | 24.9 tok/s (23.1–36.5) | 5 |
| muse | v0.31.0 | 7,281 tokens | 6.23 s | 27.9 tok/s (26.1–29.7) | 5 |
| ornith (MTP k=1) | v0.32.0 | 48 tokens | 0.07 s | 88.3 tok/s (86.8–89.9) | 3 |
| ornith | v0.32.0 | 9,278 tokens | 1.21 s | 94.8 tok/s (94.3–95.1) | 3 |
| inkling-mini (DSpark k=7) | inkling-2-mini | 44 tokens | 0.21 s | 52.8 tok/s (41.3–53.4) | 5 |
| inkling-mini | inkling-2-mini | 8,589 tokens | 2.72 s | 45.2 tok/s (40.0–51.6) | 5 |

DFlash speed depends heavily on the text (muse's short-prompt runs spread from 22 to 39 tok/s), so compare muse and deep only over 5+ runs. The deep and muse rows were measured on the canaries that became the live recipes (`deep-032`, `muse-nv`, 2026-10-20). The bench's long prompt now has 9.3K Qwen tokens; deep's earlier 7,850-token rows (v0.28.0: 22.9 / 31.6 tok/s, 2 runs) are not comparable.

The coder figure matches NVIDIA's 120.5 tok/s (SPEED-Bench coding, same image digest) within workload differences. The FlashInfer decode backend is `xqa`.

## M5 canaries: vLLM versions and MTP depth (2026-10-19 22:00–23:20)

Each canary ran `sewshi download`, `up`, `use` (first start), `use coder`, `use` again (warm swap), `accept --model <canary>` and `bench --runs 3` (5 runs for the head-to-heads). Canaries had no variants, so `accept` skipped the variant test there; the promoted aliases were re-accepted with their variants afterwards.

**coder by image** (same flags, MTP k=3). The canaries were `coder-028` and `coder-032`.

| Image | Decode, 49-token prompt | Decode, 9.3K-token prompt | TTFT short / long | Warm swap | First start | accept |
|---|---|---|---|---|---|---|
| v0.28.0 | 87.9 (84.9–90.2) | 99.9 (97.5–101.2) | 0.18 / 1.47 s | 102 s | 214 s | all pass |
| v0.31.0 (was live) | 100.2 (93.1–108.4), n=5 | 108.8 (103.9–110.8), n=5 | 0.12 / 1.24 s | 79–85 s | 264 s (safetensors loader) | all pass |
| **v0.32.0 (promoted)** | 100.7 (95.8–114.2), n=5 | 111.0 (103.5–115.2), n=5 | 0.08 / 1.24 s | 66–72 s | 126 s | all pass |

- #59770 does not hit coder. On v0.28.0 (FlashInfer 0.6.16.post3, whose autotuner still offers the cuDNN FP8-GEMM runner; 0.7.0.post1 logs only cuBLAS and CUTLASS), coder is 10–12% *slower* than on v0.31/v0.32. The regression stays Nemotron-specific.
- v0.32.0 decodes like v0.31.0. Its gain is load time (fastsafetensors 0.5.0: weights 9 s vs 14 s; graph capture 1 s) and a lower short-prompt TTFT. A 3-run bench gave 101.9 (99.7–116.0) and 111.1 (110.4–113.9).
- Real clients against `coder-032` in isolated HOMEs: Codex 0.163.0 `exec` (streaming `/v1/responses`, shell tool calls) created and ran `hello.sh` in 4 s, so v0.32.0's renamed Responses reasoning stream events did not break it. Claude Code 2.1.304 `-p` created and ran `greet.sh` in 6 s. opencode 2.0.32 `run --standalone --auto` ran two turns: `fib.py` (832040) in 10 s, then `test_fib.py` with a ValueError check, 6 tests passing, in 9 s. The model wrote opencode's files to `/tmp` and Claude Code's under a mangled copy of the work path; those are path choices, not protocol errors.
- v0.28.0 and v0.31/v0.32 log `EngineDeadError: AsyncLLM output_handler failed` whenever `docker stop` aborts the engine during a swap; it is shutdown noise.

**muse by image** (DFlash k=15). The canary was `muse-next`: v0.31.0 with `"attention_backend":"TRITON_ATTN"` in the speculative config, per the #60174 rule for DFlash plus prefix caching on ≥0.30.

| Image | Decode, 81-token prompt | Decode, 7.3K-token prompt | TTFT short / long | Warm swap | First start |
|---|---|---|---|---|---|
| v0.28.0 (was live) | 22.0 (21.6–24.8), n=5 | 27.2 (26.1–30.5), n=5 | 0.38 / 6.25 s | 149–199 s | 371 s |
| **v0.31.0 + Triton drafter attention (promoted)** | 26.8 (22.0–38.7), n=5 | 29.0 (28.2–29.8), n=5 | 0.39 / 6.24 s | 126–142 s | 230 s |

- No sign of #59770 on muse's FP8 attention projections: v0.31.0 decodes at least as fast and prefills identically. 3-run medians agreed (v0.28.0 22.1 / 27.9; v0.31.0 24.5 / 31.0), and a second 5-run set on v0.31.0 gave 36.6 / 27.8.
- `muse-next` passed every M1–M3 test, including the nine-answer prefix-cache test at 10,151 tokens with 80,384 tokens served from the cache, all exact.
- The swap gain comes from weights (4.4 s vs 15 s) and graph capture (4 s vs 25 s). The ~52 s autotune pass is the same on both images (see the startup section).

**ornith MTP depth** (v0.31.0; canaries `ornith-k2`, `ornith-k3`; bench n=3):

| k | Decode, 49-token prompt | Decode, 9.3K-token prompt | First start |
|---|---|---|---|
| **1 (kept)** | 88.8 (86.8–89.6) | 93.2 (91.3–93.4) | 122 s (warm swap 78 s) |
| 2 | 86.8 (85.4–87.5) | 93.5 (93.2–101.0) | 118 s |
| 3 | 80.4 (79.6–86.1) | 98.2 (90.5–99.9) | 107 s |

k=3 trades 9% on short prompts for 5% on long ones, so k=1 stays. Spark Arena reported 91.1 tok/s at k=1 and 72.9 at k=2.

**ornith on coder's image** (canary `ornith-032`: v0.32.0, k=1): 88.3 tok/s (86.8–89.9) short and 94.8 (94.3–95.1) long, against 88.8 and 93.2 on v0.31.0. TTFT was 0.07 / 1.21 s, the first start 99 s and the warm swap 63 s (78–91 s on v0.31.0). It passed every M1–M3 test (prefix cache: 15,697 tokens, 101,376 from the cache, nine exact answers), so `ornith` moved to v0.32.0 with coder.

After promotion, the live `coder`, `muse` and `ornith` passed the full `sewshi accept`, including `coder-instant`, `muse-quick` and `ornith-instant` without a reload. Promoted swaps took coder 66–72 s and muse 133 s. All six canaries (`coder-028`, `coder-032`, `muse-next`, `ornith-k2`, `ornith-k3`, `ornith-032`) were removed from the registry. MemAvailable with any one of these models loaded stayed at 72–76 GiB.

## Canaries, round 2: deep on v0.32.0 and muse's start-up (2026-10-20 00:00–01:30)

Each canary ran `sewshi download`, `up`, `use` (first start), `use coder`, `use` again (warm swap), `accept --model <canary>` and `bench --runs 5`. The live `deep` (v0.28.0) and `muse` were re-benched with 5 runs in the same session. Canaries had no variants; the promoted aliases were re-accepted with them.

**deep by image** (DFlash k=8, `--max-num-batched-tokens` 16384). The canaries were `deep-032` and `deep-032-notriton`.

| Configuration | Decode, 91-token prompt | Decode, 9.3K-token prompt | TTFT short / long | Warm swap | First start | accept |
|---|---|---|---|---|---|---|
| v0.28.0 (was live) | 23.6 (22.7–25.6) | 30.9 (27.0–33.0) | 0.26 / 4.25 s | 115 s | 461 s (2026-10-19) | all pass (2026-10-19) |
| v0.32.0 + Triton drafter attention | 24.4 (23.4–34.4) | 30.8 (28.1–32.3) | 0.24 / 3.56 s | **719 s** | 838 s | all pass |
| **+ `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm` (promoted)** | 23.9 (23.2–24.7) | 29.9 (27.2–34.6) | 0.24 / 3.58 s | 77 s | — | all pass |
| + driver PTX cache (promoted) | — | — | — | 72–73 s | 78 s | all pass, live `deep` with `deep-instant` |
| v0.32.0, default drafter attention | — | — | — | — | does not start | — |

- **#60174 on v0.32.0.** With Triton drafter attention the nine-answer prefix test passed three times (`deep-032` twice, the promoted `deep` once): 15,697 tokens, 105,472 served from the cache, all exact. Without it, deep does not start at all. The default drafter attention needs 20.2 GiB of KV for one 262K request against the fixed 16 GiB (vLLM: "no KV cache group could be identified as the draft model's"; 4 padding layers, up to 25% waste), so the drafter seems to lose its sliding-window KV saving. Triton drafter attention therefore stays for memory alone, and the #60174 fix without it was not testable at this context length.
- **Why the 719 s warm swap.** v0.32.0 serves deep's dense NVFP4 layers with `FlashInferCutlassNvFp4LinearKernel` (v0.28.0 did too). FlashInfer 0.7.0.post1 (in both v0.31.0 and v0.32.0) re-profiles `fp4_gemm` at every start, 3 shapes × 22 token buckets: 81 s + 57 s + 8 min 25 s, the last being the 248,320-column LM head at 16,384 tokens. The cache file holds all 66 of those entries, but while tuning, `AutoTuner.search_cache` ignores file entries for an op that asks for a non-default profiling policy (CUDA-graph replays or cold L2): "persisted v1 entries do not record per-entry replay/L2 policy". On v0.28.0 (FlashInfer 0.6.16.post3) the same op is a cache hit and the whole pass takes 8.8 s.
- **The fix.** `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm` leaves `fp4_gemm` out of the tuning pass, which then takes 7 s. Serving runs outside tune mode, so it reads the cached tactics (logged "Config cache hit for fp4_gemm (runner=CutlassFp4GemmRunner, source=config file)"), and `save_configs` keeps the loaded entries. Decode and TTFT match the run without the skip.
  - Neither the env var nor `--served-model-name` enters vLLM's config hash, so the promoted `deep` reused `deep-032`'s cache file (`78b9844a…`).
  - **Caveat:** any change to deep's flags creates a new cache file, which has no `fp4_gemm` entries, and the skip would then leave `fp4_gemm` on its untuned fallback. After a flag change, start deep once without the skip (~11 min of tuning).
- MemAvailable fell to 28 GiB during the cold `fp4_gemm` tuning at 16K tokens and stayed ≥ 63 GiB on the runs with the skip.
- Decode is unchanged within DFlash noise. The 9.3K-token prefill is 16% faster (TTFT 3.58 s vs 4.25 s).

**muse start-up** (v0.31.0, DFlash k=15, Triton drafter attention). The canaries were `muse-4k`, `muse-noat` and `muse-nv`.

| Configuration | Decode, 81-token prompt | Decode, 7.3K-token prompt | TTFT short / long | Warm swap | First start | accept |
|---|---|---|---|---|---|---|
| live (same session) | 24.4 (21.6–37.0) | 28.9 (27.7–31.0) | 0.40 / 6.21 s | 129 s | 230 s (2026-10-19) | — |
| `--max-num-batched-tokens 4096` | 23.8 (21.3–34.2) | 28.1 (26.5–31.2) | 0.29 / 6.18 s | 120 s | 207 s | all pass |
| `--kernel-config '{"enable_flashinfer_autotune":false}'` | 33.8 (21.3–43.6) | 27.9 (25.6–30.1) | 0.41 / **7.33 s** | 121–124 s | 121 s | all pass |
| **driver PTX cache kept (promoted)** | 24.9 (23.1–36.5) | 27.9 (26.1–29.7) | 0.40 / 6.23 s | **61 s** | 131 s | all pass |

- **The "~52 s autotune pass" was not tuning.** All 105 configs were cache hits (only `fp8_gemm`; muse's NVFP4 layers run on Marlin W4A16) and no op was re-profiled. GPU utilisation, sampled every 2 s, stayed at 0% through the silent stretches.
  - Turning the autotune off only moved the cost: 36 s of silence after "Skipping FlashInfer autotune", then 29 s on the first FULL CUDA graph.
  - The 4096 budget did the same: autotune 20 s, then 29 s on the first FULL graph.
- **The cause is the CUDA driver JIT-compiling PTX on first use.** `/root/.nv/ComputeCache` grows to 192 MB during every start, and the `--rm` container discards it.
  - `CUDA_CACHE_PATH=/root/.cache/vllm/nv-compute-cache` (inside the per-image-tag `vllm` mount) keeps it, together with `CUDA_CACHE_MAXSIZE=4294967296`, the maximum (the default is 256 MiB).
  - Engine init falls from 97 s to 25 s and the autotune pass from 56 s to 6.5 s.
  - The image's kernels evidently do not all ship SASS that sm_121 can run.
- Turning the autotune off loses the tuned FP8 tactics: the long-prompt TTFT rises 17% and the prefix test took 51.5 s against 36 s. Rejected. The 4K budget saved 9 s at most. Rejected.
- deep gains less from the driver cache (77 s → 72–73 s; its cache is 124 MB). **coder's container also JIT-compiles 124 MB of PTX per start**, so coder, ornith and super probably lose part of every swap the same way. They are unchanged here because they have no canary yet.

After promotion, the live `deep` (v0.32.0) swapped in from coder in 72 s and `muse` in 61 s. Both passed the full `sewshi accept`, including `deep-instant` and `muse-quick` without a reload. MemAvailable stayed ≥ 41 GiB throughout. All five canaries were removed from the registry: `deep-032`, `deep-032-notriton`, `muse-4k`, `muse-noat` and `muse-nv`.

## Acceptance (`sewshi accept`, loopback leg)

All M1–M3 tests pass on `coder` (2026-10-19 20:5x): key auth 200/401, streaming (first token 0.10–0.12 s), tool call → `finish_reason=tool_calls` → answer using the result, multi-turn with reasoning, prefix-cache retrieval at 11,320 tokens, exposure, Open WebUI sign-in + model list + chat + WebSocket upgrade (101), `coder-instant` without thinking and without a reload, `current` without a swap, `/v1/responses`, `/v1/messages`.

`deep`: all M1–M3 tests pass, including the prefix-cache test with DFlash on v0.28.0 (outside the #60174 range). Again on v0.32.0 with Triton drafter attention (2026-10-20): nine exact answers, 105,472 tokens from the cache.

`muse`: all M1–M3 tests pass (tools via the `muse_glimmer` parser, the patched chat template, `muse-quick`, Responses and Messages APIs). The first prefix run tripped only the length guard: Glimmer's tokenizer packs the records into 7,354 tokens, so the context was enlarged to 720 records (≈15.7K Qwen tokens).

`ornith`: all M1–M3 tests pass.

The prefix test now asks nine questions (one cold, eight from cache) and checks vLLM's `prefix_cache_hits_total`: on coder 102,912 prompt tokens came from the cache and all nine answers were exact.

**Prefix-replay finding.** Byte-identical replays fail on this stack even without any cache: four identical temperature-0, fixed-seed requests to coder (20K-token prompt) gave four different outputs, all coherent. The cause is MTP plus async scheduling (vLLM is not batch-invariant by default). The test now asks for exact values retrieved from ~10K tokens of records, cold and twice from the cache; all answers were exact.

## Clients (in isolated HOMEs against `http://127.0.0.1:9292/v1`)

| Client | Version | Result |
|---|---|---|
| opencode | 2.0.32 | `opencode models` lists every `spark/*` name with no diagnostics; `GET /api/model/default` = `spark/coder`. A two-turn `opencode run --auto` session wrote `fib.py`, ran it (832040), then added unittest tests and a ValueError check (4/4 pass), in 6.4 s and 7.4 s. The session title came through `current`. |
| Codex | 0.163.0 | `codex exec` reached `/v1/responses` and made shell tool calls. Its own bwrap sandbox fails when CODEX_HOME is under /tmp (refuses helper binaries); with the sandbox bypassed in a scratch dir it created and ran `hello.sh` in 4.7 s. |
| Claude Code | 2.1.304 | `claude -p` with the rendered env created and ran `greet.sh` through `/v1/messages` in 5.4 s. It warned about an unknown model's window, hence `CLAUDE_CODE_MAX_CONTEXT_TOKENS` in the config. |

## Tailnet HTTPS (2026-10-19)

- Tailscale Serve proxied HTTPS to loopback on ports 3000 and 9292. The first certificate request took 5.5 s.
- With the API key required, `models_auth`, `exposure` and `webui` passed. The dashboard, running models, logs, model list, upstream requests and unload routes returned 401 without the key. The authenticated dashboard returned 200. WebSocket upgrade returned 101.
- With `require_api_key: false`, the same tests and all seven original smoke checks passed. The dashboard and API responded without a key. The router omitted CORS permission for an unrelated origin.
- Open WebUI ran with `WEBUI_AUTH=false` on a fresh data volume. An existing account prevented startup with this setting. Browser testing confirmed the need for an HTTP redirect to HTTPS.

## Nemotron 3.5 Super-VL 120B-A12B (`super`, v0.32.0, LiLiCorr k=7, 16K context)

- First (cold) start 241 s: fastsafetensors loaded 70.03 GiB in 18.8 s, torch.compile 29.6 s across backbone and drafter, engine init 189 s. KV pool (8 GiB): 34,651 tokens, 2.11× a 16,384-token request, as predicted from the drafter's page padding.
- Memory and heat (1 s telemetry): MemAvailable never below 25.0 GiB during the load and tests, ~29 GiB at rest; hottest thermal zone 78 °C.
- `sewshi accept --model super`: all pass except the prefix test's cache check. All nine retrieval answers were exact, but `prefix_cache_hits_total` stayed at 0: with LiLiCorr the cache blocks grow to ~17K tokens (the drafter's 8-KV-head pages pad everything), larger than any prompt that fits 16K, so multi-turn chats re-prefill each turn. #60174 cannot trigger without hits.
- `sewshi bench super`: 53-token prompt TTFT 0.29 s, 29.2 tok/s; 8,833-token prompt TTFT 3.46 s, 43.1 tok/s (median of 2).
- **MTP canary** (`super-mtp`: the checkpoint's own MTP head, k=5, same everything else): cold start 242 s; KV pool 157,137 tokens in the same 8 GiB (9.59× a 16K request, no drafter page padding); all M1–M3 tests pass, and the prefix test served 99,840 tokens from the cache with nine exact answers (10.1 s vs 45.9 s). Bench: 54-token prompt TTFT 0.36 s, 26.0 tok/s; 8,833-token prompt TTFT 3.92 s, 32.8 tok/s.
- **Promoted `super` (MTP, `kv_cache_gib: 4`), final run:** warm swap from coder 106 s; all M1–M3 tests pass, including `super-instant` without thinking or reload and 99,840 cached prompt tokens with nine exact answers; MemAvailable ≥ 31.7 GiB and the hottest zone 76 °C during the swap and tests; coder back in 66 s.
- **Decision:** `super` now uses MTP with `kv_cache_gib: 4`. LiLiCorr decodes 10–25% faster on cold prompts, but without prefix hits a chat re-reads up to 16K tokens every turn (3–6 s before the first word), while MTP answers follow-ups from cache; MTP also has 4.5× the KV room and is outside #60174's class. `super` is `agents: false` (vllm#62078), so agent configs keep a 131,072-token window.

## Inkling 2 Mini (`inkling-mini`, launch image `inkling-2-mini`, 2026-12-03)

No vLLM release runs Inkling 2 yet (v0.35.0 will be the first), so it runs on vLLM's own launch build, pinned by digest (pins above). Inkling 2 Small cannot run on one Spark at all: 393.5 GB of weights, and the smallest build vLLM loads is 347.6 GB (research doc §10).

Every recipe below loaded the same weights, each as a canary alias, then ran `sewshi bench --runs 5`. The plain and DSpark-2,048 recipes were loaded from coder and accepted on loopback; the 8,192/32 GiB one was swapped in from the plain recipe and only benchmarked and shown images; the live recipe was accepted on both legs (22:07 and 22:16, and again at 23:37 and 23:40 after every change below).

| Recipe | KV pool, 262K requests | Swap (warm) | MemAvailable at rest | Decode short / 8.6K prompt | Code / edit | TTFT 8.6K | Images |
|---|---|---|---|---|---|---|---|
| plain: 2,048 batched tokens, 32 GiB | 710,029 tokens, 2.71x | 25 s | 61.2 GiB | 39.0 / 36.7 tok/s | 38.7 / 38.6 | 3.01 s | ≤ 2048 px |
| DSpark k=7, 2,048, 32 GiB | 625,528 tokens, 2.39x | 28 s | 60.6 GiB | 50.5 / 47.2 | 47.3 / 59.3 | 3.10 s | ≤ 2048 px |
| 8,192 batched tokens, 32 GiB | 369,713 tokens, 1.41x | 33 s | 62.0 GiB | 38.7 / 36.3 | — | 2.64 s | 12 MP |
| **live: DSpark k=7, 8,192, 40 GiB** | 408,882 tokens, 1.56x | 33 s | 52.0 GiB | **52.8 / 45.2** | **45.8 / 59.5** | 2.72 s | **12 MP** |

- **KV planning matched the model from vLLM's source exactly** (710,029 tokens, 2.71x; 625,528, 2.39x; 1.41x; 1.56x). Inkling keeps a separate cache per loop pass, and vLLM reserves sliding-window and short-conv blocks for 2 × `--max-num-batched-tokens` in-flight tokens per request: 11.81 GiB per 262K request at 2,048 batched tokens, 22.69 at 8,192, 13.41 / 25.64 with DSpark. 12 KV groups, 13 with DSpark (the expected "Add 6/5/7 padding layers" warnings).
- **Acceptance:** each accepted recipe passed all M1–M3 tests, including the nine-answer prefix test with DSpark and prefix caching (92,160 cached tokens, all exact); the live recipe passed them on loopback and over the tailnet, plus `api` (every level answers through the request `sewshi api` prints) and `chat`. Its first runs still had Low = effort `none` (651 tokens on the puzzle); the reruns after Low became `low` gave 778 and 1,191.
- **DSpark** decoded 22–54% faster on code and 29% faster on prose here (one Spark report had prose 15% slower). The draft is text-only for image prompts.
- **Images.** The processor never downscales: one token per 40×40 px cell. At 2,048 batched tokens the encoder budget was 2,704 tokens, so a 4032×3024 photo (7,676 tokens) got HTTP 400 (vllm#71353); at 8,192 it is read correctly in 5.5 s. `--encoder-cache-size` alone does not help: the scheduler also caps one image at the per-step budget (`max_num_batched_tokens`) and would never schedule it.
- **Streamed tool arguments do not stall on this build** (the research expected vllm#69297): an 8 KB `write_file` argument streamed at a steady 117 → 114 chars/s (80.8 s, versus 88.7 s non-streamed), 16 KB at 115 → 113 chars/s (151.8 s vs 179.6 s); content exact both times and `/health` never slower than 0.01 s.
- **Memory and heat** over the final 16-minute run (1 s samples): MemAvailable never below 47.5 GiB, GPU at most 75 °C and 99.6 W.
- **Thinking effort is only a hint** (live recipe, 4 samples per cell at the default temperature 1.0, reasoning tokens, median):

| Prompt | none | low | medium | high (default) | max |
|---|---|---|---|---|---|
| the 1/x+1/y puzzle (all 20 correct) | 748 | 823 | 638 | 1,079 | 910 |
| "capital of France" | 42 | 34 | 60 | 59 | 50 |
| a Fibonacci function | 222 | 82 | 194 | 266 | 427 |

  `none` never skipped thinking (0 of 12), so there is no Off level, and Low sends `low`. The levels are not strictly ordered: pick by feel, not by number.
- **Repeat runs give identical samples.** vLLM seeds sampling with 0 at each start, so the same request sequence after a fresh start reproduces the same outputs (two accept runs reported identical thinking-token counts). Vary the prompt or the order to get new samples.
- The first requests after the very first start pay Triton compiles (`_rel_attention_kernel`, `_expert_gemm` and others, vllm#69288); the per-tag `triton` cache (77 MB) keeps them for later starts.

## `sewshi chat` and `sewshi api` (2026-12-03)

- **The design was verified offline first** (research doc §11): opencode 2.0.32 in isolated HOME/XDG directories, internet blocked, mock OpenAI servers on loopback; captured request bodies carried each variant's fields (`#low` → `thinking_token_budget: 1024`).
- **One-shot** (`sewshi chat -p 'Reply with the single word: pong'` on the loaded coder): answered in 3.4 s, including the first config validation (`opencode models --standalone`); no opencode process left.
- **The TUI** (driven in a pseudo-terminal): up in 1.9–2.4 s showing the chosen model and level (`coder · instant` with `-e off`; `inkling-mini · low`/`medium`), streamed the thinking and the answer with the tokens-per-second footer, titled the session through `current` without a swap, quit on ctrl+c, nothing left running. A model that is not loaded is loaded first (`coder is ready (69s)` before the TUI starts).
- **`sewshi accept`'s `chat`** (two `sewshi chat -p --auto` turns in one session: create `notes.txt`, then append a line and count): coder 4 s + 5 s, deep 12 + 26 s, muse 24 + 9 s, ornith 5 + 5 s, inkling-mini 10 + 9 s, all with the file exactly right and no process left; super is skipped (16K context). A harder two-turn task on inkling-mini (write `fib.py` and run it, then a `ValueError` check and unit tests) passed in ~17 s per turn: `832040`, 5 tests OK (re-run independently).
- **`sewshi accept`'s `api`** (the exact body `sewshi api` prints, every level, answer contains "pong"): coder Off 2 / Low 156 / Medium 153 / High 158 completion tokens; deep 2 / 25 / 37 / 18; muse Low 40 / Medium 88 / High 99 / Max 102; ornith 2 / 32 / 28 / 36; super Off 3 / Medium 34 / High 43; inkling-mini Low 43 / Medium 45 / High 66 / Max 66. Over the tailnet too for inkling-mini.
- **Full `sewshi accept`** after all changes: coder (loopback) and inkling-mini (loopback and tailnet) pass every M1–M3 test. muse's prefix test, now at its fastest level (low strength): 10,151 tokens, nine exact answers, 80,384 tokens from the cache.

## Code review of `sewshi chat`/`sewshi api` and the fixes (2026-12-04)

Five reviewers (chat launcher, API command, tests, docs against the logs, registry entry), each followed by a verifier who tried to refute every finding: 48 findings, 46 confirmed or plausible, 2 refuted. All were fixed; the ones that changed behaviour:

- **A repo could steer `sewshi chat`.** Project `opencode.json` files outrank opencode's global directory for settings, so a repo could point the `spark` provider (or one model) at another URL, approve every edit and command, or start its own MCP server. Now the provider (each model's settings pinned), the approvals and the tool switches also travel in `OPENCODE_CONFIG_CONTENT`, which outranks project files, and policies deny MCP servers and plugins. `tests/test_opencode.py` proves it on the real opencode 2.0.32 against a mock server: with either fix removed (mutation run), its redirect or MCP check fails.
- **The `execute` tool** (code mode) could fetch any URL without asking even when `webfetch` asked: denied.
- **The never-run list matched only the plain spelling** (`env sudo`, `/usr/bin/tailscale down`, `bash -c '…'` and `X=1 …` got through under `--auto`). Patterns now match anywhere in a command line; the mock-server test runs those four wrappers of a stand-in `touch` under `--auto` (none ran) and a control command (it ran).
- **Slow piped input was dropped and its producer killed** (only 1 s was waited). It is now read to the end, with a note on stderr; live, a producer that waited 2 s had its code reviewed correctly.
- **`-f` was checked only after a possible model swap**; it is checked first. Resuming rules are consistent (a named model is preloaded; `-e` without a model is refused on a resumed session). A closed fd 0 no longer loses the prompt. The laptop command no longer depends on the laptop expanding `~`.
- **`sewshi api --stream --send` exited 0 on errors** inside the stream (llama-swap reports a failed cold start after HTTP 200) and crashed on dropped connections (the handler named a shadowed module; the new unit tests caught it). It now exits non-zero with the server's message, and notices a truncated stream. The "send it from here" line repeats the request exactly.
- **`accept`'s `chat` could pass without multi-turn memory or a correct count.** Turn two now appends a code word only the conversation holds, the file is checked after each turn, the count must be the last line, and leftovers are found by an environment marker instead of every `opencode` process on the box. `test_api` handles models without levels, and a test that raises `SystemExit` no longer ends the run.
- Docs: the max-tokens override is a server-wide ceiling (the registry now requires it to equal `max_output`), the fit rule in the recipe uses measured runtime overhead, and several claims about Inkling, the `current` selector and `sewshi chat` were narrowed to what holds.

**Live re-verification** (00:18–00:28): coder `chat` 5 + 4 s with the code word recalled, `api` at every level; `sewshi api --send` and `--stream --send`; `-p` without `--auto` refused an edit and left no file; inkling-mini passed all 15 M1–M3 tests including the new `chat` (19 + 10 s); the TUI started under the pinned config showing `inkling-mini · low` and quit cleanly. `scripts/checks/vision.py` (stdlib-drawn digits, fastest level): coder 0.3 / 1.0 / 6.8 s at 1024 / 2048 / 4032 px (11,872 prompt tokens for the 12 MP image), inkling-mini 4.4 / 3.7 / 61.9 s, all correct (the 62 s was 2,737 thinking tokens on the synthetic digits, even at Low). `codebench.py` on inkling-mini: code 53.9, edit 61.4 tok/s (2 runs). No opencode process left; coder loaded.

## Tab completion (2026-12-04)

- **Speed.** Every <tab> runs `sewshi __complete` once: 48–60 ms here (best of 5, for model, level, session and command lists in either shell's form), almost all of it Python start-up and `import sewshi.cli`.
  - `accept.py` had imported openai and anthropic at module level, which was 0.4 s of the 0.5 s every `sewshi` command spent starting. The tests that need them now import them, and `sewshi --help` went from 0.55 s to 0.05 s.
  - `tests/test_complete.py` runs real completions in a fresh interpreter and checks that neither SDK, nor huggingface_hub, gets imported.
  - oh-my-zsh's three-entry matcher-list made zsh call the completer up to three times per <tab> (150–200 ms when only a substring match fits); the glue now reuses the first answer for the rest of that <tab>.
- **Review.** Five reviewers (bash glue, zsh glue, the engine against argparse, robustness, tests and docs) each reported findings, and a verifier per reviewer tried to refute every one: 42 findings, 36 confirmed, 6 refuted. Several lenses found the same bugs. The fixes:
  - bash cut every reply at the last `=` or `:` of the unquoted word, but readline starts its word after an open quote and ignores escaped break characters. `--base-url 'http://127.0.0.1:9` became `'9292/v1'`, and `"http://` became `"//`. bash now hands the engine the raw line (COMP_LINE, COMP_POINT), which splits it by bash's quoting rules and cuts where readline does. A quote opened mid-word (`…:9'2`) was checked in real bash too.
  - Without bash-completion, the line was split at blanks inside quotes (`-p 'two words' de` completed nothing) and at a custom IFS. With the Python split, both bash setups read the line the same way, and redirections are left out (their targets complete as files).
  - bash paths: a name with a colon doubled its prefix (`log:log:12.txt`); `--cd=som` lost the option when `=` is not a word break (lldpcli's completion on this box empties COMP_WORDBREAKS); `-o nosort` left `-C`/`-f` listings in directory order; `set -u` with a missing venv threw away the typed line; and a script reached through a symlink or sourced with CDPATH set looked for sewshi in the wrong place.
  - zsh ignored the words after the cursor (`sewshi api -e <tab> super` offered coder's levels). Both shells now send the whole line.
  - zsh's grouped listing sorted the options, which made `--auto` the first menu pick and the autosuggestion; `list-grouped` is now off for sewshi. zsh also lost backslashes in descriptions, read `%` in a label as a prompt escape, and passed control bytes from session titles to the terminal.
  - The engine now reads runs of flags (`-cp 'msg'`, `-ce low`) and attached values being typed (`-eme`, `-Csom`) the way argparse does. Level lists say why when the command would refuse: no such model, a model too small for chat, a resumed session. `current` says which model chat would really use. A changed opencode schema says so instead of "no sessions", and sessions run on another provider show it (`opencode/mimo-…`). Help text is no longer cut at "e.g".
  - `sewshi chat` now expands a `~` the shell leaves alone (`--cd=~/x`, `--file=~/x`), a spelling completion produces.
  - Tests are isolated from `~/.inputrc` and `~/.bash_completion`, and pin each fix. They also cover menu-complete inserting bare values, engine stderr kept off the screen, llama-swap's 0.3 s cap against a socket that never answers, one engine run per zsh <tab>, and a real opencode run whose session completion must find (in `tests/test_opencode.py`, the opencode upgrade gate).
  - Refuted and left alone:
    - SQLite's `-wal`/`-shm` files next to opencode.db, which opencode's next write removes;
    - a peer trickling bytes on llama-swap's own port;
    - an exported proxy seeing the key, impossible while `require_api_key` is false;
    - sourcing the zsh script before compinit, which oh-my-zsh rules out and which would fail loudly;
    - sessions on hosted models, which now show their provider;
    - docs for already-open shells.
- **Second review** of the rework: three reviewers (bash, zsh, the engine and docs), each followed by a verifier. 17 findings, all confirmed; three were reported twice. The fixes:
  - bash paths: quoted names (`-f 'my f`, `-f "John's`, `-C Bob\'s\ dir/in`) completed nothing. Paths now go to `compgen` with readline's own word, as bash does for `ls` and `cd`. When readline replaces more or less of the word than the path, each reply is the word as typed plus what `compgen` added. A typed `~` or `$HOME` therefore stays as written (`printf %q` had escaped it), and with completion-ignore-case a case-folded match is no longer pasted after the typed prefix (`LOG:log:12.txt`).
  - The bash splitter cut `$(…)`, `${…}` and backquotes at their inner blanks; it now skips them whole. A value the shell has yet to expand (`-C $HOME`, `api $M`) gets "cannot tell which …", not "no sessions" or "no model".
  - zsh: a <tab> interrupted with ctrl+c left the cache keyed to that line, so the next <tab> replayed the previous line's answer (once `sewshi use off`); the key is now set only after the answer is in. zsh showed no message at all without a `format` style (oh-my-zsh sets none; this `.zshrc` does), so messages now fall back to plain text.
  - The engine reads `-ce=me` as argparse does (it drops that `=`). Level messages follow what `sewshi chat` would really do: a resumed chat changes model and level only inside it, unless `-p`. `current` says what chat loads when nothing answers.
  - `sewshi chat` expands `~` with `os.path.expanduser`, which leaves `~nobody/x` or an Office lock file `~$x.xlsx` alone where pathlib raised a traceback. The CLAUDE.md debug command passed POINT one past the line's end, and the README's flag-run example could not complete a level.
- **Mutation sweeps.** Each deliberate break failed at least one test:
  - first sweep: 25 breaks of the two scripts, the engine and `chat.py`. The open-quote rule was caught only after the `…:9'2` case was added;
  - second sweep: 16 more, on the second review's fixes.
- **Interactive shells**, driven in a pseudo-terminal. After the first rework, each completed line ran as a print-only `sewshi api … --only json|curl`:
  - zsh 5.9 with oh-my-zsh, powerlevel10k, zsh-autosuggestions, zsh-syntax-highlighting, vi keys and `menu select`. These all came out right:
    - a model;
    - `mini` → `inkling-mini` (substring);
    - a quoted URL (zsh closes the quote);
    - a model after a quoted prompt;
    - `-elo` → `-elow`;
    - `ma` → `max` with the cursor moved before `muse`;
    - `-e` as the first menu pick.
  - bash 5.2.21 with `.bashrc` (bash-completion 2.11, vi mode): the same, except substring matching, which bash does not do.
  - After the second review, in both shells, with `sewshi` replaced by an echo function in that throwaway shell, all nine cases passed:
    - a model;
    - `ma` → `max` with the cursor before `muse`;
    - a quoted file name with a space;
    - an apostrophe;
    - a colon;
    - `-C~/src/sew` and `-C $HOME/src/sew` → `sewshi/`;
    - a quoted URL;
    - two <tab>s into `Bob's dir/inner/`.
- zsh drops the slash of a completed directory when you press enter (`AUTO_REMOVE_SLASH`). That is zsh, not sewshi.

## Embeddings: `embed` (Qwen3-Embedding-4B on v0.32.0, 2026-12-05)

Chosen over Qwen3-Embedding-0.6B and Qwen3-VL-Embedding-2B (research doc §12). Pins: `Qwen/Qwen3-Embedding-4B` @ `5cf2132a…` (8.06 GB; `sewshi doctor` blob-hash check passes), image `vllm-0.32.0` as for coder.

**The recipe on its own** (`scripts/checks/embedcheck.py`: the registry's exact container on 127.0.0.1:19400, not under llama-swap, then the model card's own code in transformers on the same GPU, BF16):

| | default loader, cold caches | fastsafetensors | default loader, warm caches |
|---|---|---|---|
| docker run → healthy | 115.9 s (weights 43.0 s, torch.compile 16.3 s, CUDA graphs 18 s) | 55.3 s | 98.0 s (weights 48.7 s) |
| Resident after load (MemAvailable drop) | 17.7–18.1 GiB | 16.5–16.9 GiB | 15.6–16.4 GiB |
| Peak while starting | 19.6 GiB | 18.9 GiB | 18.3 GiB |
| Cosine to the card's code (4 short, a 30,002-token and a 582-token input) | 0.99962–0.99984 | 0.99963–0.99986 | 0.99963–0.99986 |
| The card's 2×2 example (card's vLLM: 0.7525 0.1143 / 0.0309 0.6240) | 0.7551 0.1159 / 0.0318 0.6256 | 0.7550 0.1147 / 0.0316 0.6258 | 0.7551 0.1159 / 0.0318 0.6256 |

- **Correctness** (every run): vectors of 2560 numbers of length 1.000; `/tokenize` ends with 151643 (`<|endoftext|>`, appended by the tokenizer); `dimensions: 256` equals the full vector's first 256 numbers rescaled (cosine 0.9999); a mixed-length batch equals one-by-one requests (cosine 1.000000); a 30,002-token input in 6.5 s; one over 32,768 tokens gets HTTP 400; `[short, long + truncate_prompt_tokens: -1]` in one request answers (the #55427 hang is fixed); `/v1/chat/completions` answers 404. No start-up hang (vllm#71186). Attention backend FLASH_ATTN (FlashAttention 2), V2 model runner, piecewise CUDA graphs ("Pooling models do not support full cudagraphs"), KV pool 36,400 tokens (1.11× a 32K input).
- **Speed** (one request at a time unless noted): a 50-token query 0.043 s (median of 30); 32 passages of ~355 tokens (11,374 tokens) 1.26 s, 9,000 tok/s; one ~11K-token text 1.61 s, 6,850 tok/s; 8 batches of 32 at once 9,650 tok/s.
- **Loader decision:** fastsafetensors gives the same vectors as the default loader here (the GB10 report of degraded embeddings, vllm#33954, was vLLM 0.15 with another model) and saves 40–60 s per start, so `embed` uses it like every other model.
- **Gate:** `gpu_memory_utilization: 0.17` (20.7 GiB) covers the 19.6 GiB start-up peak.
- **The committed script** (`scripts/checks/embedcheck.py embed`, the registry's recipe, 14:27 and, after it learned other pooling modes, 14:35): started in 55.8 and 53.2 s; 16.5 GiB resident, 19.4 GiB peak; the card's scores as above; cosine to the reference 0.99966–0.99986 over 4 short inputs, a 29,493-token and a 5,802-token one; `[short, over-long + truncate_prompt_tokens: -1]` answered 200; PASS both times, no container left.

**Under llama-swap, beside coder** (13:41–13:48):

- `sewshi up` restarted llama-swap with the matrix router, recreated Open WebUI with the document settings, created `embed`'s inactive row and recorded the embedding model (the volume held no documents, so nothing to re-index), then warmed coder (57 s) and `embed` (55 s; preloaded after coder, as configured; weights 3.6 s with fastsafetensors and a warm page cache). `/running` lists both; MemAvailable 57.6 GiB with coder, `embed` and Open WebUI loaded (116.4 before).
- `sewshi accept` on loopback: 17 of 17 pass on coder with `embed` beside it, including `prefix_replay` (102,912 cached tokens, nine exact answers), `thinking`, `chat`, `embeddings` (each query's passage first by a margin of at least 0.41; a 29,493-token input; the over-long one refused; coder stayed loaded) and `documents` (Open WebUI embedded a 4-section upload through `embed`, 1,160 tokens on its counter; the search returned the chunk with the code; coder answered it from the file; the file was deleted). `/v1/models` lists 8 entries (`embed` included), Open WebUI's menu 7 (it is not).
- `sewshi accept --model embed`: `models_auth`, `exposure`, `embeddings` and `documents` (answered by `current`) pass. Over the tailnet (API and Open WebUI over HTTPS): `models_auth`, `exposure`, `embeddings` and `documents` pass.
- `sewshi api embed --query -p 'What opens the vault?' --local --send` and `--dimensions 256`: 2560 and 256 numbers of length 1, 0.04 s each.
- `sewshi bench embed --runs 5`: a 51-token query 0.042 s (median of 50); 32 passages (11,368 tokens) 1.28 s, 8,860 tok/s; one 10,993-token text 1.62 s, 6,770 tok/s: what the container gives on its own.
- A repeated identical input is answered from vLLM's prefix cache (the 29K-token check took 0.6 s on a second run): correct, since the last token is always recomputed for LAST pooling, but the test now starts the long input with a fresh line so every run measures the full prefill.

**Beside every chat model, and what it costs them** (13:48–14:10, 1 s memory and heat log):

- **Swap under load** (`sewshi accept -k swap`, `embed` loaded first): PASS. Swaps deep 72 s, muse 82 s, ornith 72 s, super 109 s, inkling-mini 35 s, coder 70 s; against the times measured without `embed` (deep 72–77, muse ~60, ornith ~65, super 106, inkling-mini 33, coder 66–72), muse and ornith were slower, likely because 16 GiB less page cache leaves more of their weights to read from disk (not re-measured without `embed` in the same sequence). After each load `embed` was still loaded, answered a batch, and did not swap the chat model out; llama-swap's matrix evicted only the outgoing chat model each time (`evict=[ornith] target=[embed super]`). **Lowest MemAvailable 15.0 GiB, while super loaded** (super alone: 31.7 GiB), and at least 17.5 GiB 60 s after each load; super's 91.3 GiB start-up gate passed with `embed` resident. Hottest 70 °C, at most 100.6 W.
- **Contention** (`sewshi bench coder --runs 3`): with `embed` loaded but idle, 102.6 / 113.2 tok/s and TTFT 0.08 / 1.23 s (short / 9,278-token prompt), coder's usual speed. While back-to-back batches of 32 passages streamed into `embed`, 45.6 / 46.4 tok/s and TTFT 0.21 / 2.64 s; `embed` meanwhile averaged 7,360 tok/s. The two time-share the GPU: heavy indexing roughly halves chat speed while it runs, and a single query (0.04 s) does not show.
- **Cold start racing a swap:** `sewshi unload embed` (MemAvailable 56.1 → 71.8 GiB: 15.7 GiB resident under llama-swap), then `sewshi use deep` and an embeddings request at the same moment: the embedding answered after 68 s (its own ~55 s start after coder's container stopped), deep was ready after 81 s (72–77 s alone), both stayed loaded, and MemAvailable never went below 46.5 GiB.

**Reviews and the final pass** (13:41–14:15): four researchers with a checker each (research doc §12), then six code reviewers with a skeptic per finding: 22 findings, 18 confirmed and fixed (among them `--dimensions` unchecked, the replay hint for a text starting with `-`, the curl URL unquoted, a trailing-slash base URL, the document test when no chat model was loaded or `embed` was cold, a compose file broken by an emoji in the query prefix, `embedcheck.py` leaving its container on SIGTERM, the re-index note counting chat photos and missing memories, `-k` selecting nothing passing silently). Of the 4 refuted, 3 were made anyway as improvements (tab offering only the options that fit the model, YAML-mapping args rendered as JSON, the long input's vector checked) and 1 was already fixed. After the fixes, `sewshi up` again (llama-swap restarted for `concurrencyLimit: 256`; coder 65 s, `embed` 55 s), and on loopback `embeddings`, `documents`, `models_auth`, `webui` (7 menu entries) and `sewshi accept --model embed` pass; `-k stream` on `embed` and `--dimensions 0` are refused (exit 1); `sewshi bench embed` repeats 6,725 tok/s on the long text; the re-index count reads 0 files, 0 knowledge bases and 0 memories from the real Open WebUI (the tests' uploads were deleted). Then `sewshi down`, as the stack was found.

## Thinking/instant without reloads (2026-10-20 ~13:55)

- **Report:** "switching from thinking to instant reloads the model". Open WebUI's chat history showed the actual sequence `super` → `deep` → `coder-instant`: a different model each time. Within one model the switch was already free (API and Open WebUI: 0.13–0.22 s, no reload). The menu's twelve near-identical entries (`Qwen3.8 27B`, `Qwen3.6 35B-A3B (instant)`, …) invited picking another model's variant.
- **Fix:** variants are unlisted again (agents still request them by name), the menu lists each model once as `alias · name` plus `current`, and an Open WebUI **Instant** toggle filter applies the loaded model's no-thinking parameters.
- **Verified:** `sewshi accept -k webui` on both legs: 6 menu entries; Instant toggle cut a 17×23 answer from 242–331 completion tokens to 4 with no reload; `variant`, `current_selector` and the rest of M1–M3 pass on coder.

## Thinking slider (2026-10-23)

- **Report:** "I can't change the thinking level." Open WebUI had no level control: its built-in per-model "model controls" only render for models that have an Open WebUI model row, and sewshi created none; its generic "Reasoning Effort" param reaches vLLM as `reasoning_effort`, which Qwen3.6's template ignores (only `none` matters). Qwen3.8's template raised on `minimal`/`high`/`max`, so Claude Code (default `high`) and Codex/opencode effort settings got 400s from `deep`.
- **Fix:** a `thinking` level map per model in the registry, rendered into an Open WebUI Thinking slider (one model row per alias with `params.model_controls`), opencode variants, and `deploy/templates/qwen3.8.jinja` mapping effort names. The Instant filter is gone.
- **vLLM's `thinking_token_budget`** (coder, v0.32.0): no budget 5,110 reasoning tokens (37 s, correct); 1,024 → 1,023 tokens (7.7 s, correct); 256 → 255 tokens (2.1 s, wrong answer). It forces `</think>` exactly at the cap; Low = 1,024, Medium = 4,096.
- **All five models, `sewshi accept`** (puzzle "pairs with 1/x+1/y=1/12", 8,192-token cap per level, single samples): coder Off 3 / Low 1,028 / Medium 3,310 / High ≥ 8,192; ornith Off 2 / Low 1,324 / Medium 1,567 / High 1,925 (Medium's cap untested on that run); muse Low 752 / Medium 1,227 / High 1,521 / Max 1,906; super Off 2 / Medium 516 / High 1,757; deep Off 2 / Low 4,567 / Medium 578 / High 410 (soft levels: one sample at temperature 1.0 is not ordered). No level change reloaded a model. `effort` (every Chat/Responses/Messages effort name, including deep's former 400s) and every other M1–M3 test pass on all five.
- **deep's own effort levels don't work as a knob:** 3 prompts × 2 samples per level (chat_template_kwargs reasoning_effort): low median 436 reasoning tokens (mean 466), medium 382 (462), xhigh/default 415 (347). So deep's Low/Medium now use the same thinking budgets as coder. Rerun of the thinking test with corrected checks: deep (old levels) Off 2 / Low 1,922 / Medium 1,130 / High 696, pass; ornith Off 2 / Low 1,027 / Medium 1,686 / High 1,743, pass (Medium's 4,096 cap untested: High stayed under it).
- **Final run, corrected checks, deep on budgets** (`-k thinking`, `-k effort` per model; reasoning tokens): coder Off 0 / Low 1,023 / Medium 4,095 / High ≥ 8,192 (cap); deep Off 0 / Low 551 / Medium 508 / High 687 (it rarely thinks past 1,024 on this puzzle, so its budgets only bind on harder questions); ornith Off 0 / Low 1,023 / Medium 947 / High 1,127; super Off 0 / Medium 940 / High 1,826; a direct 128-token budget gave 127 reasoning tokens on coder, deep and ornith. muse's parser reports 0 reasoning tokens, so the test now reports total tokens. All `effort` checks pass; no level change reloaded a model.
- **opencode 2.0.32** (isolated HOME, loopback): `-m spark/coder#instant` → 4 output tokens; `#low` on the puzzle → 1,027 output tokens (the budget reached vLLM) and the correct answer.

## Not yet verified

- Embeddings: a large real document (a 100-page PDF) uploaded through the browser, `scripts/laptop-smoke.sh`'s new embeddings check from the laptop itself, and `embed` after a reboot (preloaded by the unit, not by `sewshi up`).

- `sewshi chat`: a mid-session `/models` switch between sewshi models (opencode 2.3.1 fixed a bug there for OpenAI-compatible providers) and a cold swap inside the TUI (llama-swap's loading text arrives as reasoning).
- vllm#70043 on inkling-mini: concurrent requests that share a fresh prefix (parallel sub-agents) and may read stale short-conv state; the sequential prefix test cannot see it.
- Whether a CUDA 13.2.1 vLLM image (v0.35.0's base, and every later one) runs on driver 580.

- The SSH-tunnel path from a LAN device (verified on the Spark: Open WebUI now accepts `http://localhost:3000` as a WebSocket origin, 101; a foreign origin still gets 403).
- The phone PWA, and a run of `scripts/laptop-smoke.sh` from the laptop itself (the same script passed from the Spark over the tailnet hairpin).
- The reboot test, and the units without the `sg docker` wrapper being needed (the user manager predates the docker group).
- `scripts/root-setup.sh` (needs sudo; syntax-checked only).

## Muse Glimmer 1.5 — `muse-15` (2026-12-19)

- Baseline on GB10, driver 580.178.04, 121.7 GiB unified memory. All 287 existing tests and `sewshi doctor` passed. The default is `coder`. Before testing, `inkling-mini` and `embed` were resident with 29.6 GiB available.
- [Research and pins](research-2026-10-19.md#13-muse-glimmer-15-2026-12-19). The safetensors indexes total 17,401,429,896 bytes for the target and 1,870,207,632 for the draft. Estimated 18 GiB weights + 16 GiB KV + 10–20 GiB runtime beside the resident embedder. The startup gate is 0.50.
- Docker manifest for `vllm/vllm-openai:v0.35.0` is `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`, arm64 child `sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b`, 11,513,885,988 compressed layer bytes.
- Offline preflight with the snapshot's chat template (SHA-256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`). Transformers 5.20.2 rendered all four strengths, a developer instruction, one image placeholder and a tool result matched by ID. The temporary registry passed llama-swap v265 validation with all existing model commands unchanged.
- The 0.35.0 arm64 image contains torch 2.14.0+cu132, Transformers 5.25.1 and FlashInfer 0.7.6.post1. Its loader hashes to `31570e7b0666a976402b23aa80a464a49eab90dfb7b905c4476d8f04fe88e85b`. The container verifies the backport result `47650fafdac2281a84f9c1eb126f445e71a7ab3f1f9b457a5a77f107a0b04e5c` before serving. The CLI probe failed device detection without CDI, then passed with `--device nvidia.com/gpu=all`. All doctor checks passed. Independently hashed all five weight shards, the tokenizer and the draft, all identical to the Hub's LFS SHA-256 values.
- First load beside `embed` after `sewshi up` (coder 73 s, embed 55 s). Target weight read 2.58 s, draft 0.35 s, total model load 7.90 s and 18.48 GiB. Marlin for the W4A16 projections, FlashInfer CUTLASS for FP4 MLPs and MXFP8 vision layers. Eight padding layers reported for the five-layer draft, 256-token target and 64-token draft blocks. The 16 GiB BF16 pool still holds 982,504 tokens (3.75 × 262,144). This is a capacity estimate. The model's full 1M window would exceed it. Compilation took 22.45 s for the backbone, 6.30 s for the draft and 0.24 s for the selector.
- First start 278 s, including 232.94 s of engine initialization. FlashInfer autotune from 15:32:02 to 15:34:44 UTC included two `fp4_gemm` sweeps of 21 profiles each (80 s and 58 s). With `embed` resident, MemAvailable was 58.4 GiB when healthy and 55.47 GiB after 60 s.
- Live `/tokenize` + `/detokenize` kept the developer message and rendered 8 / 32 / 256 / 512 for Low / Medium / High / Max. Agent values none / minimal / low / medium / high / xhigh / max rendered 8 / 8 / 8 / 32 / 256 / 512. A manual `sewshi api muse-15 -e low --stream --send` returned the requested “Glimmer ready” (161 input, 48 completion, 1.0 s).
- Loopback `sewshi accept --model muse-15` passed all 17 checks, including Responses, Messages, seven Chat and Responses effort names, all four API snippets (49 / 90 / 46 / 44 completion tokens), WebSocket, tools, `muse-15-quick`, `current`, 29,485-token embedding and document upload, retrieval, answer and cleanup. The nine-answer prefix test was exact at 10,247 prompt tokens with 70,144 cached. WebUI puzzle completion tokens 480 / 975 / 655 / 1,026 without reload.
- opencode v2.0.32 passed the automated two-turn file edit and recall (20 s + 13 s) and an interactive `sewshi chat muse-15 -e low` session in a temporary directory. It wrote and ran `even_sum`, recalled a list with negative numbers on the next turn and added four tests (12.6 s + 9.1 s). All four passed independently.
- `vision.py` read 4172 at 1024×768, 2048×1536 and 4032×3024 (1,140 / 4,183 / 4,183 prompt tokens, 3.0 / 6.0 / 6.0 s). The processor downsizes large photos. These timings overlapped other checks.
- `efforts.py` with completion counts also logged, two samples per level. Median reasoning tokens by increasing effort were 346 / 612 / 575 / 988 for the puzzle, 38 / 124 / 169 / 236 for the capital, and 112 / 356 / 714 / 734 for code. All 24 passed the script's answer checks. The levels are hints, with overlapping distributions.
- Tailnet acceptance from the Spark over HTTPS passed all 16 applicable checks. The coding CLI test runs only on loopback. Nine exact answers with 70,144 cached tokens again. Thinking totals 325 / 510 / 1,241 / 1,179, API totals 27 / 101 / 140 / 138. Both routes answered from the 1,160-token upload and deleted the test file. The two suites and effort samples overlapped, so the latency measurements below use separate runs.
- `toolstream.py muse-15 8` returned the exact 8 KB argument twice. Non-streamed 20.1 s for 2,510 tokens and streamed 18.7 s. The slowest of 36 concurrent health probes took 0.11 s. The parser delivered the complete arguments without enough intermediate fragments to measure a rate by quarter.
- Warm switch from `coder` to `muse-15` took 47 s with `embed` running. Weight reads 2.49 + 0.34 s, total load 7.26 s, compilation 0.28 s. FlashInfer 0.7.6.post1 preloaded 42/42 managed cache entries and hit `fp4_gemm`. Autotune took 3.75 s and engine initialization 18.51 s. Keep the driver and FlashInfer caches, with no skip flag. The prefix test passed again after the swap.

The temporary `muse-15-plain` entry used the same image, patch, target, context, KV pool and generation settings. Its only launch changes were the alias and removal of `--speculative-config`. First load 67 s with FP4 tuning already cached, 16.70 GiB for model load, 1,065,055 cache tokens (4.06×) and a passing streaming check.

Five consecutive runs per prompt using `sewshi bench` and `codebench.py`, temperature 0.6, up to 512 output tokens. Times are median seconds to first token. Speed is median decode tokens/s with the observed range in parentheses.

| Prompt | Plain time | Plain speed | DFlash-2 time | DFlash-2 speed | Speedup |
|---|---:|---:|---:|---:|---:|
| Prose, 177 tokens | 0.90 | 14.1 (14.1–14.2) | 0.78 | 55.3 (49.0–64.7) | 3.92× |
| Prose, 7,376 tokens | 4.04 | 13.8 (13.8–13.8) | 4.47 | 43.9 (40.5–56.7) | 3.18× |
| Write an LRU cache | 0.90 | 14.1 (14.1–14.1) | 0.80 | 48.5 (46.0–50.2) | 3.44× |
| Edit a function | 0.92 | 14.1 (14.1–14.1) | 0.81 | 67.3 (58.3–75.0) | 4.77× |

Keep DFlash-2 at k=15 with Triton draft attention. It improved decode speed on all four workloads and passed both acceptance routes. Time to first token on the long prompt increased by 0.43 s.

During the first Glimmer load, acceptance checks and five-run benchmarks, the one-second logger recorded at least 54.00 GiB available with `embed` resident, a maximum temperature of 83 °C and peak power of 100.95 W. Testing covered the swaps to and from the default model and the temporary plain model. This 19.3 GB pair fits the existing chat budget without changing other models' memory allocations.

Removed the plain comparison entry and applied the final registry. `uv run pytest` passed all 307 tests and every `sewshi doctor` check passed. `sewshi up` restored `coder` (65 s) and `embed` (55 s). Both API routes listed the same nine names including `muse` and `muse-15`. The WebUI menu, socket upgrade and default-model chat passed again. Only `coder` and `embed` were running as managed model containers, with 57.4 GiB available. No check containers remained.

## Portable deployment checks (2026-12-19)

- Python 3.12 on Linux ARM64, uv 0.13.1. All 342 tests passed on the Spark.
  A second installation from the locked dependencies in an empty home passed
  337 tests. Five skipped because the pinned llama-swap binary, opencode and
  the cached upstream Qwen template were absent.
- All 11 doctor checks passed. The discovered Tailscale hostname produced the
  same router and Compose files as the installed deployment. The pinned
  llama-swap binary validated a temporary configuration. No unit restart was
  needed.
- The live loopback streaming test passed on `coder`. The laptop smoke script
  ran from the Spark over tailnet HTTPS with `SEWSHI_MODEL=current` and passed
  the API, dashboard, WebUI, streaming and embedding checks. This exercised
  the Spark's own tailnet connection. A separate laptop was not used.
