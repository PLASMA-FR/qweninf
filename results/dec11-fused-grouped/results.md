# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 96 | 12.08 | 15.50 | 0.974 | 12.43 |
| plasma | 8192 | math | 96 | 11.23 | 19.03 | 0.850 | 12.44 |
| plasma | 8192 | reasoning | 96 | 11.93 | 18.71 | 1.287 | 12.45 |
| plasma | 8192 | conversation | 96 | 9.80 | 15.70 | 1.157 | 12.46 |
| plasma | 8192 | coding | 96 | 11.95 | 16.96 | 0.893 | 12.46 |
| plasma | 8192 | math | 96 | 11.23 | 19.92 | 0.812 | 12.46 |
| plasma | 8192 | reasoning | 96 | 10.80 | 17.73 | 1.357 | 12.46 |
| plasma | 8192 | conversation | 96 | 9.21 | 14.16 | 1.280 | 12.46 |
