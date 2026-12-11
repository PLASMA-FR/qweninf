# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 128 | 13.79 | 15.85 | 0.950 | 12.43 |
| plasma | 8192 | math | 128 | 13.64 | 20.57 | 0.784 | 12.44 |
| plasma | 8192 | reasoning | 128 | 12.92 | 22.02 | 1.092 | 12.46 |
| plasma | 8192 | conversation | 128 | 11.44 | 16.83 | 1.071 | 12.47 |
| plasma | 8192 | coding | 128 | 13.25 | 17.53 | 0.863 | 12.47 |
| plasma | 8192 | math | 128 | 13.65 | 20.02 | 0.810 | 12.47 |
| plasma | 8192 | reasoning | 128 | 14.28 | 22.66 | 1.062 | 12.47 |
| plasma | 8192 | conversation | 128 | 11.63 | 22.27 | 0.815 | 12.47 |
| plasma | 8192 | **Pooled** | 1024 | **13.00** | | | 12.47 |
