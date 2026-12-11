# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 96 | 10.54 | 12.49 | 1.209 | 12.43 |
| plasma | 8192 | math | 96 | 10.44 | 19.76 | 0.813 | 12.44 |
| plasma | 8192 | reasoning | 96 | 10.73 | 18.91 | 1.276 | 12.45 |
| plasma | 8192 | conversation | 96 | 8.87 | 20.51 | 0.883 | 12.46 |
| plasma | 8192 | coding | 96 | 10.87 | 14.99 | 1.006 | 12.46 |
| plasma | 8192 | math | 96 | 10.73 | 17.13 | 0.936 | 12.46 |
| plasma | 8192 | reasoning | 96 | 11.46 | 19.90 | 1.214 | 12.46 |
| plasma | 8192 | conversation | 96 | 9.31 | 20.01 | 0.901 | 12.46 |
