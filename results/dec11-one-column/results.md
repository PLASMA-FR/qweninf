# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 128 | 10.38 | 15.64 | 0.960 | 12.36 |
| plasma | 8192 | math | 128 | 10.61 | 21.65 | 0.746 | 12.37 |
| plasma | 8192 | reasoning | 128 | 10.99 | 20.06 | 1.198 | 12.38 |
| plasma | 8192 | conversation | 128 | 10.92 | 22.83 | 0.794 | 12.39 |
| plasma | 8192 | coding | 128 | 10.86 | 20.50 | 0.739 | 12.39 |
| plasma | 8192 | math | 128 | 10.31 | 24.30 | 0.660 | 12.39 |
| plasma | 8192 | reasoning | 128 | 11.10 | 24.90 | 0.969 | 12.39 |
| plasma | 8192 | conversation | 128 | 10.38 | 22.30 | 0.812 | 12.39 |
| plasma | 8192 | **Pooled** | 1024 | **10.68** | | | 12.39 |
