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
| coding | 10.13 | 10.67 | +5.31% |
| conversation | 10.69 | 10.40 | -2.74% |
| math | 10.59 | 10.77 | +1.71% |
| reasoning | 10.55 | 10.71 | +1.52% |
| Pooled | 10.49 | 10.63 | +1.42% |
