# Paired generation rates

AMD EPYC 9V74 80-Core Processor

Rates exclude prefill, the first delivered token of each request and rejected proposals. Digest matches test these sequences only.

## 8192 token capacity

Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

1 of 8 paired output hashes matched.

Legacy run files identify prompts by task, length and seed. Check the original prompt text separately.

* dot changed from stock to vnni
* draft_vocab changed from 0 to 65536
* verify changed from stock to fused

| Workload | Before tok/s | After tok/s | Change |
|---|---:|---:|---:|
| coding | 13.54 | 13.52 | -0.21% |
| conversation | 10.89 | 11.53 | +5.90% |
| math | 13.23 | 13.65 | +3.14% |
| reasoning | 13.42 | 13.56 | +1.04% |
| Pooled | 12.67 | 13.00 | +2.61% |
