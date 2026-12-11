# Paired generation rates

AMD EPYC 9V74 80-Core Processor

Rates exclude prefill, the first delivered token of each request and rejected proposals. Digest matches test these sequences only.

## 8192 token capacity

Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

8 of 8 paired output hashes matched.

Legacy run files identify prompts by task, length and seed. Check the original prompt text separately.

* verify changed from stock to fused

| Workload | Before tok/s | After tok/s | Change |
|---|---:|---:|---:|
| coding | 10.70 | 12.19 | +13.89% |
| conversation | 9.08 | 10.45 | +15.04% |
| math | 10.58 | 11.44 | +8.09% |
| reasoning | 11.08 | 11.38 | +2.70% |
| Pooled | 10.30 | 11.33 | +9.98% |
