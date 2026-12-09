# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 128 | 7.43 | 10.36 | 1.452 | 12.43 |
| plasma | 8192 | math | 128 | 8.95 | 11.11 | 1.447 | 12.44 |
| plasma | 8192 | reasoning | 128 | 10.27 | 17.79 | 1.361 | 12.45 |
| plasma | 8192 | conversation | 128 | 8.24 | 17.48 | 1.042 | 12.47 |
| plasma | 8192 | coding | 128 | 10.31 | 16.34 | 0.927 | 12.47 |
| plasma | 8192 | math | 128 | 9.15 | 19.20 | 0.848 | 12.47 |
| plasma | 8192 | reasoning | 128 | 9.67 | 14.66 | 1.642 | 12.47 |
| plasma | 8192 | conversation | 128 | 8.39 | 12.19 | 1.510 | 12.47 |
| plasma | 8192 | coding | 128 | 10.35 | 18.15 | 0.833 | 12.47 |
| plasma | 8192 | math | 128 | 9.75 | 18.69 | 0.863 | 12.47 |
| plasma | 8192 | reasoning | 128 | 10.21 | 19.51 | 1.233 | 12.47 |
| plasma | 8192 | conversation | 128 | 8.31 | 18.46 | 0.983 | 12.47 |
