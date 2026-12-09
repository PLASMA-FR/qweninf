# PLASMA Inference

PLASMA runs the official Qwen4-35B-A3B Unsloth Dynamic v3.1 GGUF locally on Linux. It includes native CPU inference, an interactive CLI, a streaming OpenAI-compatible server and a measurement-driven tuner for four-core Tiger Lake laptops. Its custom kernels run inside the GGUF backend.

**Target verification is open.** The development machine is an AMD EPYC VM with a four-CPU quota and no Intel render device. The longer VM run delivered **9.15 generated tokens/s** across 1,536 tokens at an 8,192-token capacity and reached 12.47 GB peak sampled process RSS. Sustained 20 tokens/s on a Latitude 7420, Iris Xe performance and 98% aggregate academic accuracy still require evidence. [Optimization journal](docs/journal.md) · [Results](results/README.md)

## Install

```bash
git clone https://github.com/PLASMA-FR/qweninf.git && ./qweninf/install.sh
```

The script verifies and installs the bundled Linux x86-64 release under ~/.local/opt/plasma-inference and creates ~/.local/bin/plasma. Put ~/.local/bin on PATH or invoke the executable by its full path. Installation requires Python 3.10+, Bash and standard Linux utilities. The packaged native baseline requires AVX2, F16C, FMA and BMI2. It was built on Debian 13 with GCC 14 and uses system libstdc++, OpenMP and OpenSSL. The installer tests the binaries and falls back to a source build if the runtime cannot load them.

Use ./install.sh --source for a local build. Install CMake 3.20+, a C/C++17 toolchain, Make or Ninja and OpenSSL development files for this path. The build downloads a SHA-256-pinned source archive. Set PLASMA_PREFIX to choose an installation prefix and PLASMA_JOBS to limit build parallelism. The source installer also builds the wide backend on compatible CPUs.

## Run Qwen4

```bash
plasma models
plasma download --quant UD-IQ2_XXS
plasma inspect --model UD-IQ2_XXS
plasma hardware --model UD-IQ2_XXS
plasma chat --model qwen4 --profile turbo --ram-limit 16G
plasma serve --model qwen4 --port 8080
```

UD-IQ2_XXS is the first measured candidate. Its two official files need 23.40 GB of disk space. The second file holds the n-gram table and is read on demand. The downloader resumes byte ranges, checks SHA-256 and publishes each verified shard atomically. Shared identical table shards can use hard links across quantizations. PLASMA_MODELS selects a model directory. A single installed quant is detected automatically. With several variants, pass the quant name or first-shard path, or use a saved campaign selection.

The default context is 8,192. The CPU path enforces a decimal 16 GB budget including file cache through cgroup v2, with swap disabled for the workload. Use a Linux desktop session with a user systemd manager or an already appropriately bounded environment. Avoid opening the same model concurrently from another cgroup during a measured run. [Memory accounting](docs/architecture.md)

```bash
plasma chat --model UD-IQ2_XXS --reasoning off --session ./work-session.json
plasma chat --model UD-IQ2_XXS --reasoning on --prompt 'Explain why the series converges.'
plasma serve --model UD-IQ2_XXS --ctx 8192 --sessions ~/.local/share/plasma/slots
```

Persistent chat sessions store local message history. The server's slot-save path also supports the backend's KV save/restore endpoints. The API serves model ID qwen4 on 127.0.0.1. Configure OpenCode or another OpenAI-compatible client with base URL http://127.0.0.1:8080/v1 and model qwen4. Use a placeholder local key if the client requires one. Tool calls are returned to the client for handling.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain cache locality."}],"stream":true}'
```

The same endpoint accepts OpenAI tools and response_format, including JSON schemas supported by the native backend. The GGUF chat template controls serialization. /metrics exposes backend counters. plasma monitor --pid PID streams memory, I/O, CPU and available thermal/GPU counters for a native backend process.

## Tuning and evaluation

```bash
plasma kernels
plasma autotune --model qwen4 --profile turbo
plasma benchmark --model qwen4 --profile turbo --ctx 8192 --output my-baseline
plasma benchmark --all
```

The release includes the pinned, unmodified stock CPU server. The first all-backend benchmark fetches and verifies the matching modchip comparator. Source installs can build stock on first use. Supply --stock and --modchip paths for offline comparisons.

Use plasma autotune --extended to also compare context capacities, KV precisions and available GPU placements. This mode requires the academic suite dependencies to promote a faster compressed KV configuration.

Autotuning can take hours with the default workload. It saves settings keyed to the machine, binary and quantization. --tokens, --tasks and --repeats support short exploratory runs. The hardware profile needs sustained trials before it can support a thermal-performance claim.

| Profile | Behavior |
|---|---|
| turbo | Tunes for sustained decode throughput under the memory boundary. |
| balanced | Uses physical cores by default. A completed campaign can select a measured quality/speed candidate. |
| maximum-quality | A completed academic campaign selects the highest measured quality among candidates passing its gates. Before that, pass the intended quant explicitly. |
| battery-saver | Uses fewer threads and disables busy polling. The tuner uses RAPL power where exposed. |

For reference numerical behavior, use --profile lossless. It fixes CPU reference kernels, f16 KV and disabled drafting, independent of saved tuning results. The development six-item academic smoke test scored 3/6 with the tuned depth-two configuration and 4/6 with stock. [Paired scores](results/dev-academic-smoke/quality.json)

Custom profiles are JSON files under ~/.config/plasma/profiles. For example, save the following as quiet.json, then pass --profile quiet. Set XDG_CONFIG_HOME to relocate profiles. Source tree parameter definitions are in control/runtime.py.

```json
{"threads": 2, "affinity": "physical", "poll": 0, "ctx": 4096, "draft": 0, "kv": "f16"}
```

Use --draft 0 through --draft 5 for fixed verified MTP, or --draft auto for the adaptive controller. The portable backend uses AVX2 for general CPU kernels. --engine avx512 selects the separate wide build on supported systems. The default uses stock numerical paths until a profile opts in to measured changes.

The quality suite compares the same official model on a stock server and PLASMA. The quantization campaign ranks measured configs and records failures. Hardware, cache conditions, prompts, raw samples, context occupancy, throughput and quality must accompany a result. [Benchmark and evaluation instructions](docs/evaluation.md) · [Research and compatibility](docs/research.md) · [Architecture](docs/architecture.md)

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target application -j4
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$HOME/.local/opt/plasma-dev"
```

The native tests compare output bits across row-decode and dot-product variants, and compare whole expert graphs at different shapes, thread counts and expert IDs. The policy tests cover adaptive draft ceilings and atomic GPU buffer reservations. The integration measurements use the real model server. Upstream source and model licenses are documented in [notices](notices/README.md).

For an optional user service, copy scripts/plasma.service to ~/.config/systemd/user/plasma.service, run systemctl --user daemon-reload and systemctl --user enable --now plasma. Set an explicit model in the unit when multiple variants are installed.

Run ./uninstall.sh to remove the installed PLASMA binaries and launcher. Model downloads, evaluation results and session files are retained. For a custom prefix use the same PLASMA_PREFIX at installation and uninstallation.

