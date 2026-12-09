# Generation measurements

Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.

| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |
|---|---:|---|---:|---:|---:|---:|---:|
| plasma | 8192 | coding | 32 | 7.00 | 11.33 | 1.325 | 12.35 |
| plasma | 8192 | math | 32 | 7.30 | 13.69 | 1.170 | 12.36 |
| plasma | 8192 | coding | 32 | 7.19 | 14.04 | 1.101 | 12.35 |
| plasma | 8192 | math | 32 | 6.39 | 15.67 | 1.022 | 12.35 |
| plasma | 8192 | coding | 32 | 4.64 | 12.93 | 1.194 | 12.35 |
| plasma | 8192 | math | 32 | 7.85 | 3.51 | 4.571 | 12.36 |
| plasma | 8192 | coding | 32 | 10.30 | 16.55 | 0.914 | 12.35 |
| plasma | 8192 | math | 32 | 10.50 | 19.56 | 0.827 | 12.36 |
| plasma | 8192 | coding | 32 | 7.56 | 10.52 | 1.431 | 12.35 |
| plasma | 8192 | math | 32 | 6.90 | 17.56 | 0.917 | 12.36 |
| plasma | 8192 | coding | 32 | 7.59 | 15.22 | 1.026 | 12.35 |
| plasma | 8192 | math | 32 | 7.17 | 17.54 | 0.918 | 12.36 |
| plasma | 8192 | coding | 32 | 9.95 | 17.29 | 0.869 | 12.35 |
| plasma | 8192 | math | 32 | 9.55 | 17.83 | 0.907 | 12.35 |
| plasma | 8192 | coding | 32 | 10.73 | 18.86 | 0.842 | 12.35 |
| plasma | 8192 | math | 32 | 9.65 | 20.31 | 0.828 | 12.36 |
| plasma | 8192 | coding | 32 | 9.54 | 15.10 | 1.010 | 12.36 |
| plasma | 8192 | math | 32 | 9.31 | 18.45 | 0.881 | 12.36 |
| plasma | 8192 | coding | 32 | 8.92 | 13.29 | 1.134 | 12.87 |
| plasma | 8192 | math | 32 | 9.88 | 19.46 | 0.831 | 12.87 |
| plasma | 8192 | coding | 32 | 9.30 | 20.19 | 0.780 | 12.35 |
| plasma | 8192 | math | 32 | 9.65 | 18.98 | 0.852 | 12.36 |
| plasma | 8192 | coding | 32 | 10.38 | 15.79 | 0.998 | 12.35 |
| plasma | 8192 | math | 32 | 9.92 | 19.21 | 0.840 | 12.36 |
| plasma | 8192 | coding | 32 | 10.19 | 18.28 | 0.859 | 12.42 |
| plasma | 8192 | math | 32 | 10.29 | 18.88 | 0.882 | 12.42 |
| plasma | 8192 | coding | 32 | 12.09 | 14.02 | 1.109 | 12.42 |
| plasma | 8192 | math | 32 | 10.55 | 19.07 | 0.880 | 12.43 |
| plasma | 8192 | coding | 32 | 8.99 | 15.92 | 0.981 | 12.43 |
| plasma | 8192 | math | 32 | 9.54 | 18.32 | 0.909 | 12.43 |
| plasma | 8192 | coding | 32 | 8.16 | 11.12 | 1.387 | 12.43 |
| plasma | 8192 | math | 32 | 8.55 | 16.59 | 0.972 | 12.44 |
| plasma | 8192 | coding | 32 | 9.16 | 14.23 | 1.093 | 12.44 |
| plasma | 8192 | math | 32 | 8.93 | 14.56 | 1.105 | 12.44 |
| plasma | 8192 | coding | 32 | 9.78 | 12.71 | 1.217 | 12.44 |
| plasma | 8192 | math | 32 | 9.82 | 15.00 | 1.074 | 12.44 |
| plasma | 8192 | coding | 32 | 12.17 | 12.78 | 1.183 | 12.42 |
| plasma | 8192 | math | 32 | 10.72 | 18.90 | 0.852 | 12.43 |
| plasma | 8192 | coding | 32 | 9.74 | 17.82 | 0.875 | 12.35 |
| plasma | 8192 | math | 32 | 9.18 | 18.42 | 0.874 | 12.36 |
