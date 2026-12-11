# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| stock | 8192 | coding | 128 | 10.45 | 13.74 | 1.093 | 12.36 |
| stock | 8192 | math | 128 | 10.75 | 20.02 | 0.804 | 12.37 |
| stock | 8192 | reasoning | 128 | 10.66 | 19.25 | 1.248 | 12.38 |
| stock | 8192 | conversation | 128 | 10.63 | 21.24 | 0.849 | 12.39 |
| stock | 8192 | coding | 128 | 9.84 | 19.90 | 0.755 | 12.39 |
| stock | 8192 | math | 128 | 10.43 | 18.02 | 0.891 | 12.39 |
| stock | 8192 | reasoning | 128 | 10.43 | 23.57 | 1.024 | 12.39 |
| stock | 8192 | conversation | 128 | 10.76 | 22.39 | 0.809 | 12.39 |
| stock | 8192 | **Pooled** | 1024 | **10.49** | | | 12.39 |
