# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| stock | 8192 | coding | 64 | 9.36 | 13.49 | 1.115 | 12.35 |
| stock | 8192 | math | 64 | 9.74 | 15.84 | 1.016 | 12.36 |
| stock | 8192 | conversation | 64 | 9.52 | 19.80 | 0.912 | 12.36 |
| stock | 8192 | reasoning | 64 | 9.05 | 17.56 | 1.371 | 12.37 |
| plasma | 8192 | coding | 64 | 9.15 | 13.92 | 1.083 | 12.35 |
| plasma | 8192 | math | 64 | 10.43 | 19.03 | 0.846 | 12.36 |
| plasma | 8192 | conversation | 64 | 9.19 | 20.50 | 0.883 | 12.37 |
| plasma | 8192 | reasoning | 64 | 5.62 | 19.37 | 1.241 | 12.37 |
| plasma | 8192 | coding | 64 | 7.21 | 12.17 | 1.237 | 12.35 |
| plasma | 8192 | math | 64 | 7.63 | 14.37 | 1.120 | 12.36 |
| plasma | 8192 | conversation | 64 | 9.14 | 13.79 | 1.313 | 12.36 |
| plasma | 8192 | reasoning | 64 | 10.14 | 17.24 | 1.402 | 12.37 |
| plasma | 8192 | coding | 64 | 9.74 | 13.48 | 1.115 | 12.35 |
| plasma | 8192 | math | 64 | 9.25 | 18.51 | 0.869 | 12.36 |
| plasma | 8192 | conversation | 64 | 9.16 | 19.17 | 0.944 | 12.37 |
| plasma | 8192 | reasoning | 64 | 9.36 | 19.28 | 1.249 | 12.37 |
| plasma | 8192 | coding | 64 | 9.04 | 13.16 | 1.151 | 12.42 |
| plasma | 8192 | math | 64 | 3.71 | 13.81 | 1.160 | 12.43 |
| plasma | 8192 | conversation | 64 | 6.95 | 11.76 | 1.535 | 12.43 |
| plasma | 8192 | reasoning | 64 | 6.87 | 11.57 | 2.078 | 12.44 |
| unsloth | 8192 | coding | 64 | 10.63 | 15.21 | 0.990 | 12.43 |
| unsloth | 8192 | math | 64 | 9.70 | 16.69 | 0.970 | 12.43 |
| unsloth | 8192 | conversation | 64 | 8.29 | 13.43 | 1.349 | 12.44 |
| unsloth | 8192 | reasoning | 64 | 8.41 | 16.42 | 1.471 | 12.45 |
| modchip | 8192 | coding | 64 | 11.76 | 19.23 | 0.786 | 12.43 |
| modchip | 8192 | math | 64 | 11.16 | 21.15 | 0.760 | 12.44 |
| modchip | 8192 | conversation | 64 | 11.47 | 18.41 | 0.991 | 12.44 |
| modchip | 8192 | reasoning | 64 | 10.40 | 19.99 | 1.203 | 12.45 |
