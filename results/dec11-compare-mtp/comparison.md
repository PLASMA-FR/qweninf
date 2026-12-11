# Paired generation rates

AMD EPYC 9V74 80-Core Processor

Rates exclude prefill, the first delivered token of each request and rejected proposals. Digest matches test these sequences only.

## 8192 token capacity

Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

8 of 8 paired output hashes matched.

Legacy run files identify prompts by task, length and seed. Check the original prompt text separately.

* dot changed from stock to vnni
* draft_vocab changed from 0 to 65536
* verify changed from stock to fused

| Workload | Before tok/s | After tok/s | Change |
|---|---:|---:|---:|
| coding | 10.65 | 13.52 | +26.94% |
| conversation | 9.46 | 11.53 | +21.97% |
| math | 10.25 | 13.65 | +33.11% |
| reasoning | 11.24 | 13.56 | +20.65% |
| Pooled | 10.36 | 13.00 | +25.50% |
