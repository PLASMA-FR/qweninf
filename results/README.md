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

