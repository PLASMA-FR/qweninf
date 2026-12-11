# Attribution

PLASMA-specific source is available under the project MIT license. The native inference executables include a modified ggml-org/llama.cpp at 756aea708a097e27c1aa437c4f1a2059c592ab8a. The integration script applies the PLASMA kernels and policies to the verified upstream tree. The upstream MIT text and dependency license notices are included here. [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/756aea708a097e27c1aa437c4f1a2059c592ab8a)

The optional llama-modchip comparator is a separate upstream release, downloaded and hash-verified by its setup script. Its project uses Apache-2.0 and includes third-party code with its own notices. The PLASMA package does not redistribute that binary. [Modchip license](https://github.com/synchopate/llama-modchip/blob/v4.1.0/LICENSE)

Qwen4-35B-A3B and its official Unsloth quantizations have their own Apache-2.0 model license. Model weights and evaluation datasets are acquired separately. Respect the licenses attached to each dataset. [Official model](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Unsloth license](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/LICENSE)

The optional Vulkan executables use the Vulkan headers and Vulkan-Hpp, copyright 2015–2025 The Khronos Group Inc., under [Apache-2.0](Apache-2.0.txt). The system supplies the Vulkan loader and GPU driver. PLASMA modifies the pinned ggml Q4_K and Q5_K compute shaders and their dispatch. The original shaders and quantization tables are covered by the llama.cpp MIT notice.
