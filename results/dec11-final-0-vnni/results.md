# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 128 | 10.69 | 14.31 | 1.053 | 12.36 |
| plasma | 8192 | math | 128 | 10.72 | 20.25 | 0.792 | 12.37 |
| plasma | 8192 | reasoning | 128 | 10.37 | 19.91 | 1.207 | 12.38 |
| plasma | 8192 | conversation | 128 | 9.71 | 21.63 | 0.834 | 12.39 |
| plasma | 8192 | coding | 128 | 10.65 | 19.73 | 0.762 | 12.39 |
| plasma | 8192 | math | 128 | 10.81 | 22.67 | 0.711 | 12.39 |
| plasma | 8192 | reasoning | 128 | 11.06 | 23.85 | 1.012 | 12.39 |
| plasma | 8192 | conversation | 128 | 11.20 | 22.58 | 0.798 | 12.39 |
| plasma | 8192 | **Pooled** | 1024 | **10.63** | | | 12.39 |
