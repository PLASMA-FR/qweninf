# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 64 | 11.13 | 10.94 | 1.380 | 12.43 |
| plasma | 8192 | math | 64 | 10.77 | 17.28 | 0.927 | 12.43 |
| plasma | 8192 | reasoning | 64 | 10.93 | 18.03 | 1.336 | 12.44 |
| plasma | 8192 | conversation | 64 | 9.45 | 17.89 | 1.009 | 12.45 |
| plasma | 8192 | **Pooled** | 256 | **10.52** | | | 12.45 |
| plasma | 2048 | coding | 64 | 12.38 | 18.38 | 0.852 | 12.25 |
| plasma | 2048 | math | 64 | 11.14 | 18.32 | 0.904 | 12.26 |
| plasma | 2048 | reasoning | 64 | 11.74 | 20.52 | 1.177 | 12.27 |
| plasma | 2048 | conversation | 64 | 9.96 | 19.92 | 0.910 | 12.28 |
| plasma | 2048 | **Pooled** | 256 | **11.23** | | | 12.28 |
