# Attribution

PLASMA-specific source is available under the project MIT license. The native inference executables include a modified ggml-org/llama.cpp at 756aea708a097e27c1aa437c4f1a2059c592ab8a. The integration script applies the PLASMA kernels and policies to the verified upstream tree. The upstream MIT text and dependency license notices are included here. [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/756aea708a097e27c1aa437c4f1a2059c592ab8a)

The optional llama-modchip comparator is a separate upstream release, downloaded and hash-verified by its setup script. Its project uses Apache-2.0 and includes third-party code with its own notices. The PLASMA package does not redistribute that binary. [Modchip license](https://github.com/synchopate/llama-modchip/blob/0eb4347c7de671b17ae0ba51d2b29fba4ddd302c/LICENSE)

Qwen4-35B-A3B and its official Unsloth quantizations have their own Apache-2.0 model license. Model weights and evaluation datasets are acquired separately. Respect the licenses attached to each dataset. [Official model](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Unsloth license](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/LICENSE)

