# Model registry

[models.yaml](models.yaml) controls model selection, image digests, memory
limits, API authentication and per-model thinking levels. Edit this file
in the checkout. The next `uv run sewshi up` regenerates the deployment.

## Choose a recipe

A plain `uv run sewshi download` fetches `coder` and `embed`.
For any other row, use `uv run sewshi download <alias>`. That includes
the model's pinned drafter, if present. Allow extra time for the first
load of each image. Consult the linked model cards for usage terms.

| Alias | Model card | Serving notes |
| --- | --- | --- |
| `coder` | [Qwen3.6 35B-A3B](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) | Default chat and coding model. MTP predicts three extra tokens. |
| `deep` | [Qwen3.8 27B](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | Dense model with a [DFlash drafter](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). Initial tuning took about 14 minutes. |
| `muse` | [Muse Glimmer 30B](https://huggingface.co/nvidia/Muse-Glimmer-30B-NVFP4) | Original Glimmer with a [separate drafter](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant) and patched chat template. |
| `muse-15` | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | Experimental image and text support with a [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant). See below. |
| `ornith` | [Ornith 1.5 35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4) | One MTP token gave better throughput than two or three in testing. |
| `super` | [Nemotron 3.5 Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4) | Experimental. Loads model-provided code. Keep the 16K cap and 30-minute idle timeout. Excluded from agent configs due to tool parsing and context limits. |
| `inkling-mini` | [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Uses the pinned vLLM launch build. Resize large photos to 4032 × 3024 or smaller. |
| `embed` | [Qwen3 Embedding 4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | BF16 pooling model for document retrieval. Stays loaded beside the active chat model. |

### Glimmer 1.5

Only `muse-15` mounts the [loader patch](../deploy/glimmer-1.5/loader.patch).
The container applies the [vLLM changes](https://github.com/vllm-project/vllm/pull/75696)
on startup, checks the resulting file's SHA-256 and exits if it differs.
The base image and `muse` stay unchanged. Video is disabled. Validate structured
responses in your application because of a [reported JSON schema issue](https://github.com/vllm-project/vllm/issues/75779).

Target, drafter and image add about 31 GB of downloads on a fresh host.
The [benchmark log](../docs/validation.md#muse-glimmer-15--muse-15-2026-12-19)
compares plain decoding with 15 draft tokens, including the first 278-second
load and a warm 47-second switch.

## Change a recipe

- Set `default` to a downloaded chat alias. The startup sequence preloads it
  and the embedding models. Background requests use `current`.
- Pin weights and separate drafters to full Hub revisions. Pin each container
  by tag and digest in `images`.
- Set `kv_cache_gib` for the KV pool and `gpu_memory_utilization` for the
  startup memory check. On GB10, watch `MemAvailable` during swaps.
- Preserve the existing `thinking` keys. Open WebUI stores selections by key.
  The first variant is the fast choice used by `current`.
- Use a temporary alias for a chat model change. For embeddings, test a
  separate registry copy and plan to reindex saved documents if vectors change.

Follow the [full integration checklist](../docs/adding-a-model.md) before
replacing a working model. See the [research notes](../docs/research-2026-10-19.md)
for the memory estimates that rule out Muse Spark Open and Inkling 2 Small
on one Spark.
