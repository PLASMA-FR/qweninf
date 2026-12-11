# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 128 | 12.76 | 13.29 | 1.133 | 12.45 |
| plasma | 8192 | math | 128 | 12.56 | 17.46 | 0.923 | 12.46 |
| plasma | 8192 | reasoning | 128 | 12.59 | 21.39 | 1.123 | 12.47 |
| plasma | 8192 | conversation | 128 | 11.04 | 19.50 | 0.930 | 12.48 |
| plasma | 8192 | coding | 128 | 12.30 | 16.27 | 0.933 | 12.49 |
| plasma | 8192 | math | 128 | 13.35 | 20.59 | 0.784 | 12.49 |
| plasma | 8192 | reasoning | 128 | 12.73 | 23.05 | 1.044 | 12.49 |
| plasma | 8192 | conversation | 128 | 10.81 | 16.54 | 1.093 | 12.49 |
| plasma | 8192 | **Pooled** | 1024 | **12.21** | | | 12.49 |
