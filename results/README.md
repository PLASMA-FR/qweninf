# Development measurements

All checked-in measurements were collected on an AMD EPYC 9V74 VM with no exposed GPU. Model runs used the official Unsloth Dynamic v3.1 Qwen4-35B-A3B UD-IQ2_XXS files. No Latitude measurement is included.

| Artifact | Contents |
|---|---|
| [Hardware](dev-hardware.json) | CPU, caches, block devices, detected drivers, measured memory bandwidth and direct I/O |
| [Quantization inventory](quant-inventory.json) | Remote GGUF headers for all 21 listed variants at the pinned revision. Includes output-head precision, first-shard size and selected-expert byte estimates. |
| [Tensor inventory](dev-tensors.json) | Original per-shard tensor types, example shapes and byte spans |
| [First stock run](dev-stock-smoke/results.md) | 32 generated tokens, 8K context capacity |
| [Seven-way screen](dev-comparison/results.json) | Named experiments, configuration, token digests, per-request rates and raw telemetry |
| [Kernel sweep](kernel-sweep.json) | Three rotating repetitions and bitwise output fingerprints |
| [Clang kernels](clang-kernels.json) and [wide GCC kernels](wide-kernels.json) | Separate development builds |
| [Tuner evidence](dev-tuning/results.json) | Candidate configurations and fresh-server confirmation |
| [Four read hints](dev-prefetch-4/results.json) and [unlimited](dev-prefetch-all/results.json) | Packaged backend, one cold process per case, same two 64-token outputs. Harmonic rates 9.79 and 8.91 tokens/s respectively. |
| [Occupied 8K run](dev-occupied/results.md) and [raw telemetry](dev-occupied/results.json) | 7,600 input tokens and 128 output tokens on the packaged CPU backend. TTFT 240.07 s, prefill 31.66 tokens/s, decode 10.87 tokens/s and peak sampled RSS 12.57 GB. |
| [Longer 8K run](dev-sustained/results.md) and [raw data](dev-sustained/results.json) | 12 requests, 1,536 generated tokens, 181.24 request-seconds. Harmonic decode rate 9.15 tokens/s, 12.47 GB peak sampled RSS. |
| [Math regression replay](dev-math-ablation/quality.json) | With drafting disabled and direct expert dispatch retained, the packaged backend reproduced the stock completion and passed the previously failing MATH-500 item. |
| [Paired academic smoke](dev-academic-smoke/quality.json) | One real item per task. Stock 4/6, tuned PLASMA 3/6. MATH-500 changed from a pass to a failure. |
| [Paired application probes](dev-quality/quality.json) | Tool call, retrieval, strict-answer arithmetic and JSON scores |

Run the [local evaluation procedure](../docs/evaluation.md) for comparable results. The short screening series includes noisy trials from concurrent builds. Generation rates use client-delivered IDs and exclude TTFT. PSS, mapped-file residency and cgroup usage overlap. Additions of those three numbers do not measure total memory.


## 11 December 2026 follow-up

All full-model runs below use the official UD-IQ2_XXS pair on the AMD EPYC VM. The benchmark uses four threads and f16 KV. Each row in the following table represents eight independent prompts with cache reuse disabled, two rounds of the same four tasks, 128 delivered tokens per request and an 8,192-token capacity. This is short-prompt decoding. The speed column excludes prefill and the first delivered token of each request, counting 1,016 timed tokens per row.

| Configuration | Pooled generation tok/s | Drafts accepted / proposed | Peak sampled process RSS |
|---|---:|---:|---:|
| [Reference CPU kernels, no MTP](dec11-final-0-stock/results.json) | 9.55 | 0 / 0 | 12.39 GB |
| [New IQ2 kernels, no MTP](dec11-final-0-vnni/results.json) | 10.63 | 0 / 0 | 12.39 GB |
| [Reference CPU kernels, depth 2](dec11-final-2-stock/results.json) | 10.36 | 602 / 824 | 12.47 GB |
| [IQ2, fused verification and 65,536-row proposal head, depth 2](dec11-final-2-vnni/results.json) | 13.00 | 600 / 830 | 12.47 GB |
| [Same kernels with adaptive depth](dec11-final-auto-vnni/results.json) | 12.21 | 619 / 959 | 12.49 GB |

[Expert kernel comparison](dec11-compare-experts/comparison.md) · [Combined MTP comparison](dec11-compare-mtp/comparison.md) · [Earlier verifier-only comparison](dec11-compare-verifier/comparison.md)

The reference rows above use PLASMA with the original ggml operations selected. The paired quality test uses an independent, unmodified stock binary. MTP and ordinary decoding produced different 128-token sequences. A [MATH-500 smoke replay](dec11-math/quality.json) reproduced an accuracy regression with MTP. The [expert-only replay](dec11-math-experts/quality.json) passed with [the same completion hash as stock](dec11-math-experts/digests.json). No full academic accuracy claim follows from one item. The fastest row is experimental.

* [Single-token graph](dec11-trace-0/results.json), [depth-two graph](dec11-trace-2/results.json) and [shorter proposal graph](dec11-trace-optimized/results.json) describe logical operand spans, including live expert selections. Use untraced runs to judge speed.
* [Rotating SIMD tests](dec11-dot.json), [interleaved IQ2 pairs](dec11-dot-paired.json) and [K-block timing tests](dec11-kernels.json) include numeric fingerprints.
* [Full draft head](dec11-head-0/results.json), [32K prefix](dec11-head-32768/results.json) and [64K prefix](dec11-head-65536/results.json) show short 2K and 8K comparisons.
* [Validated shader modules](dec11-spirv.json) record SPIR-V fingerprints and checked block strides.
* [Vulkan availability](dec11-vulkan.json) shows the device enumeration blocker. The [journal](../docs/journal.md) explains accepted and rejected changes.

The CPU inference cap is 16,000,000,000 bytes including file cache. Inherited cgroup telemetry includes the 1,179,869,184-byte reservation used to tighten the swapless VM's limit. RSS, PSS and page residency overlap. Raw samples lack hardware temperature and package power sensors on this VM.

### Independent comparators and release verification

Unmodified llama.cpp delivered 10.49 tokens/s. The IQ2-optimized PLASMA run delivered 10.63 (+1.42%). All eight output hashes matched. [Independent stock data](dec11-stock-reference/results.json) · [Paired comparison](dec11-compare-stock/comparison.md). The internal 9.55 tokens/s baseline came from a different build with PLASMA optimizations switched off. A single ordered pair cannot separate elapsed-time drift from an implementation effect.

[RouteCrack v4.1.0](dec11-routecrack/results.json) reached 12.67 tokens/s and accepted 570 of 676 drafts. The [matched comparison](dec11-compare-routecrack/comparison.md) shows only one of eight output hashes matching PLASMA MTP. Each request used the same prompt text, context, seed and delivered token count. The difference in generated sequences can also change future acceptance and expert routing. The results do not imply a quality advantage.

The [build report](dec11-build.json) includes the packaged executables' SHA-256 fingerprints. Both GCC variants and the Clang CPU test build passed the five CTest groups. The control suite covers 21 tests. A temporary installation from the release archive passed kernel, model inspection, comparison, backend device listing and uninstallation checks. The Vulkan release links the compiled Vulkan ggml libraries to the same pinned model, CLI and server objects used in the CPU release. The accelerator backend remained idle because no render node was available.

The release CPU server matches the binary hash recorded in the final IQ2, depth-two and adaptive runs. Early isolated experiments used intermediate builds. Each benchmark records its binary digest. Versions of the profiling code, settings and timing instrumentation differ across development runs. The packaged comparison command checks prompt hashes on new results. The fixed prompts used here are in [control/runtime.py](../control/runtime.py).
