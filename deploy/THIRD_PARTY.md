# Bundled upstream code

The following files incorporate upstream work distributed under the
[Apache License, Version 2.0](Apache-2.0.txt).

| File | Upstream | Local changes |
| --- | --- | --- |
| [Muse template](templates/muse-glimmer.jinja) | [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B), revision `a4e59da5` | Preserve developer instructions and map reasoning effort to strength. |
| [Qwen template](templates/qwen3.8.jinja) | [NVIDIA Qwen3.8 27B NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4), revision `482ca0f3` | Translate client effort names accepted by coding agents. |
| [Glimmer 1.5 loader patch](glimmer-1.5/loader.patch) | [vLLM contributors](https://github.com/vllm-project/vllm/blob/main/LICENSE), [PR #75696](https://github.com/vllm-project/vllm/pull/75696) through `0302f31b` | Rebase text and image support onto v0.35.0. Omit later video changes. |

This notice applies to those components. Weights, container images and
llama-swap are downloaded separately. See the [registry](../config/README.md)
for model sources and pins.
