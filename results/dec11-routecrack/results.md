# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| modchip | 8192 | coding | 128 | 13.47 | 11.71 | 1.290 | 12.44 |
| modchip | 8192 | math | 128 | 13.20 | 24.14 | 0.669 | 12.45 |
| modchip | 8192 | reasoning | 128 | 12.44 | 27.43 | 0.880 | 12.46 |
| modchip | 8192 | conversation | 128 | 9.57 | 16.50 | 1.107 | 12.47 |
| modchip | 8192 | coding | 128 | 13.62 | 17.40 | 0.870 | 12.47 |
| modchip | 8192 | math | 128 | 13.27 | 25.13 | 0.645 | 12.47 |
| modchip | 8192 | reasoning | 128 | 14.58 | 30.24 | 0.801 | 12.47 |
| modchip | 8192 | conversation | 128 | 12.63 | 20.54 | 0.886 | 12.48 |
| modchip | 8192 | **Pooled** | 1024 | **12.67** | | | 12.48 |
