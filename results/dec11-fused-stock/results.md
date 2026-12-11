# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 96 | 11.95 | 14.99 | 1.010 | 12.43 |
| plasma | 8192 | math | 96 | 11.52 | 19.31 | 0.835 | 12.44 |
| plasma | 8192 | reasoning | 96 | 10.82 | 16.64 | 1.452 | 12.45 |
| plasma | 8192 | conversation | 96 | 10.27 | 19.38 | 0.939 | 12.46 |
| plasma | 8192 | coding | 96 | 12.44 | 18.95 | 0.803 | 12.46 |
| plasma | 8192 | math | 96 | 11.36 | 18.91 | 0.852 | 12.46 |
| plasma | 8192 | reasoning | 96 | 12.01 | 20.69 | 1.161 | 12.46 |
| plasma | 8192 | conversation | 96 | 10.63 | 20.64 | 0.879 | 12.46 |
