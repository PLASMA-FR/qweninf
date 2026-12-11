# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 64 | 11.98 | 12.85 | 1.175 | 12.43 |
| plasma | 8192 | math | 64 | 10.75 | 19.04 | 0.844 | 12.43 |
| plasma | 8192 | reasoning | 64 | 10.08 | 16.99 | 1.417 | 12.45 |
| plasma | 8192 | conversation | 64 | 11.02 | 16.33 | 1.105 | 12.45 |
| plasma | 8192 | **Pooled** | 256 | **10.91** | | | 12.45 |
| plasma | 2048 | coding | 64 | 11.73 | 16.65 | 0.937 | 12.25 |
| plasma | 2048 | math | 64 | 10.82 | 19.77 | 0.847 | 12.26 |
| plasma | 2048 | reasoning | 64 | 11.49 | 18.96 | 1.267 | 12.27 |
| plasma | 2048 | conversation | 64 | 11.18 | 20.12 | 0.900 | 12.28 |
| plasma | 2048 | **Pooled** | 256 | **11.29** | | | 12.28 |
