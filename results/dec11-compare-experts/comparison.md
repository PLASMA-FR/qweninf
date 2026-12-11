# Paired generation rates

AMD EPYC 9V74 80-Core Processor

Rates exclude prefill, the first delivered token of each request and rejected proposals. Digest matches test these sequences only.

## 8192 token capacity

Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

8 of 8 paired output hashes matched.

Legacy run files identify prompts by task, length and seed. Check the original prompt text separately.

* dot changed from stock to vnni

| Workload | Before tok/s | After tok/s | Change |
|---|---:|---:|---:|
| coding | 9.60 | 10.67 | +11.10% |
| conversation | 9.32 | 10.40 | +11.65% |
| math | 9.61 | 10.77 | +12.01% |
| reasoning | 9.67 | 10.71 | +10.77% |
| Pooled | 9.55 | 10.63 | +11.38% |
