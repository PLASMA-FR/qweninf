# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 64 | 13.19 | 12.94 | 1.161 | 12.43 |
| plasma | 8192 | math | 64 | 12.18 | 18.79 | 0.853 | 12.43 |
| plasma | 8192 | reasoning | 64 | 11.00 | 17.29 | 1.397 | 12.44 |
| plasma | 8192 | conversation | 64 | 8.43 | 20.33 | 0.887 | 12.45 |
| plasma | 8192 | **Pooled** | 256 | **10.88** | | | 12.45 |
| plasma | 2048 | coding | 64 | 12.09 | 16.74 | 0.925 | 12.25 |
| plasma | 2048 | math | 64 | 12.41 | 19.15 | 0.869 | 12.26 |
| plasma | 2048 | reasoning | 64 | 11.53 | 19.74 | 1.217 | 12.27 |
| plasma | 2048 | conversation | 64 | 11.07 | 21.08 | 0.855 | 12.28 |
| plasma | 2048 | **Pooled** | 256 | **11.75** | | | 12.28 |
