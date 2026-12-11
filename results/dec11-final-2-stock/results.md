# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 128 | 10.29 | 12.84 | 1.172 | 12.43 |
| plasma | 8192 | math | 128 | 10.37 | 18.78 | 0.861 | 12.44 |
| plasma | 8192 | reasoning | 128 | 11.25 | 16.53 | 1.460 | 12.46 |
| plasma | 8192 | conversation | 128 | 9.39 | 19.22 | 0.943 | 12.47 |
| plasma | 8192 | coding | 128 | 11.03 | 17.82 | 0.849 | 12.47 |
| plasma | 8192 | math | 128 | 10.14 | 18.98 | 0.852 | 12.47 |
| plasma | 8192 | reasoning | 128 | 11.24 | 19.91 | 1.214 | 12.47 |
| plasma | 8192 | conversation | 128 | 9.53 | 19.12 | 0.952 | 12.47 |
| plasma | 8192 | **Pooled** | 1024 | **10.36** | | | 12.47 |
