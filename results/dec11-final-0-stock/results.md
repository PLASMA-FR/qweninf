# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 128 | 9.28 | 15.22 | 0.999 | 12.36 |
| plasma | 8192 | math | 128 | 9.78 | 19.49 | 0.827 | 12.37 |
| plasma | 8192 | reasoning | 128 | 9.43 | 20.90 | 1.152 | 12.38 |
| plasma | 8192 | conversation | 128 | 9.91 | 19.00 | 0.949 | 12.39 |
| plasma | 8192 | coding | 128 | 9.95 | 19.60 | 0.767 | 12.39 |
| plasma | 8192 | math | 128 | 9.45 | 18.73 | 0.860 | 12.39 |
| plasma | 8192 | reasoning | 128 | 9.91 | 19.49 | 1.232 | 12.39 |
| plasma | 8192 | conversation | 128 | 8.79 | 13.84 | 1.302 | 12.39 |
| plasma | 8192 | **Pooled** | 1024 | **9.55** | | | 12.39 |
