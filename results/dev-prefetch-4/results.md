# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 64 | 10.76 | 11.77 | 1.285 | 12.43 |
| plasma | 8192 | math | 64 | 8.98 | 18.07 | 0.889 | 12.43 |
