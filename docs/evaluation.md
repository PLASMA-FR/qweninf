# Reproducing the measurements

Install the release. Download both official shards and build the comparators. The following commands use the AVX-512 modchip binary that the comparator script selects on Tiger Lake. On a CPU without the required features use the AVX2 filename printed by that script.

```bash
plasma download --quant UD-IQ2_XXS
./scripts/build-comparators.sh
export PLASMA_STOCK="$HOME/.cache/plasma/comparators/stock-build/bin/llama-server"
export PLASMA_MODCHIP="$HOME/.cache/plasma/comparators/modchip-4.1.0/llama-server-modchip-linux-x86_64-avx512"
plasma hardware --model UD-IQ2_XXS
plasma inspect --model UD-IQ2_XXS
plasma autotune --model UD-IQ2_XXS --profile turbo
plasma benchmark --all --model UD-IQ2_XXS --profile turbo --output local-results
```

The default all-backend matrix uses 2K, 4K, 8K, 16K and 32K capacities, four tasks, three repetitions and 256 generated tokens per request. Each server starts after file eviction advice. The first request pays cold-start costs and later requests warm the same server. For independent cold-process trials, rerun the command with distinct output directories and --cold. Start from an idle laptop with a consistent AC/battery state and power profile. Compare trials under the same conditions. Linux needs cgroup v2 memory accounting and a user systemd manager on an unconstrained desktop.

For a near-full context trial use the following command. At 8K capacity it leaves enough positions for the requested generation. For a sustained run raise the repeat count. Review per-trial power, clocks and temperatures to see whether a stable regime was reached.

```bash
plasma benchmark --model UD-IQ2_XXS --ctx 8192 --prompt-tokens 7600 --tokens 512 --repeats 3 --output occupied-8k
plasma benchmark --model UD-IQ2_XXS --profile turbo --ctx 8192 --tokens 512 --repeats 3 --minimum-seconds 1200 --output sustained-8k
```

The minimum duration counts decode seconds only. Each round finishes all selected requests. Results include pooled rates, per-round rates, timing samples, accepted and proposed counts, and per-request output hashes. Use a separate `--trace` run to measure CPU phases. Trace timings include collection overhead.

## Reproduce the December 11 experiments

Start with an untuned profile or an empty configuration directory. These commands use the same quant, contexts and workloads as the paired VM experiments. They preserve separate result files for each case. Later builds can include additional kernel changes as recorded in the journal.

```bash
export XDG_CONFIG_HOME="$(mktemp -d)"
common=(--model UD-IQ2_XXS --ctx 8192 --threads 4 --tokens 128 --repeats 2)
plasma benchmark "${common[@]}" --backend stock --draft 0 --output stock
plasma benchmark "${common[@]}" --backend modchip --draft 2 --output routecrack
plasma benchmark "${common[@]}" --dot stock --draft 0 --output plain
plasma benchmark "${common[@]}" --dot vnni --draft 0 --output experts
plasma compare --before plain --after experts --output expert-pair
plasma compare --before stock --after experts --output stock-pair
plasma benchmark "${common[@]}" --draft 2 --output mtp
plasma benchmark "${common[@]}" --draft 2 --verify fused --dot vnni --draft-vocab 65536 --output tuned-mtp
plasma compare --before mtp --after tuned-mtp --output mtp-pair
plasma benchmark "${common[@]}" --draft auto --verify fused --dot vnni --draft-vocab 65536 --output adaptive
plasma benchmark --model UD-IQ2_XXS --ctx 8192 --draft 2 --tasks coding --trace --tokens 64 --repeats 1 --output trace
```

`plasma compare` needs successful, untraced runs with the same context set, machine, sampling, prompt order, lengths, KV precision and cache advice. Legacy files from before prompt hashing use task, length and seed as identifiers. A different completion hash signals a change in the delivered token sequence. Measure the resulting task accuracy independently.

For a draft-only head sweep, run the following script from the repository root after installing PLASMA.

```bash
for k in 0 32768 65536 131072; do
    plasma benchmark --model UD-IQ2_XXS --contexts 8192 2048 --threads 4 --draft 2 \
        --verify fused --draft-vocab "$k" --tokens 64 --repeats 1 --output "head-$k"
done
```

## Quality

After installing the evaluation dependencies below, replay the single-item MATH-500 regression using these commands. A limited run only tests that item.

```bash
plasma quality --model UD-IQ2_XXS --ctx 8192 --suite academic --academic-tasks minerva_math500 \
    --limit 1 --draft 2 --verify fused --draft-vocab 65536 --output math-mtp
plasma quality --model UD-IQ2_XXS --ctx 8192 --suite academic --academic-tasks minerva_math500 \
    --limit 1 --draft 0 --dot vnni --output math-iq2
```

The paired probes use the same model on the pinned stock backend and PLASMA. They record raw chat messages, tool name and arguments, parsed JSON, exact-format arithmetic and a long-context passphrase. They test the real HTTP interface. A strict format failure affects the score even if the arithmetic value is correct.

```bash
plasma quality --model UD-IQ2_XXS --stock "$PLASMA_STOCK" --ctx 8192 --output quality-probes
```

For the academic suite, run PLASMA from a Python environment with lm-eval, datasets, the task dependencies and its local API adapter. The driver invokes lm-eval's MMLU-Pro, GSM8K, minerva_math500 and IFEval tasks. It also runs HumanEval and MBPP using their pinned datasets, chat prompts, greedy one-sample decoding and isolated pass/fail tests. This coding protocol has its own prompts and should be compared using its paired results. The output includes task scores, their unweighted macro-average and the ratio to the stock macro-average.

```bash
python3 -m venv ~/.local/share/plasma/eval-venv
source ~/.local/share/plasma/eval-venv/bin/activate
pip install 'lm_eval[api,ifeval,math] @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@4490c7bfd2444febf50103c5b607927ae80ea80b' datasets
python -m nltk.downloader punkt_tab
podman pull python:3.12-alpine
plasma quality --model UD-IQ2_XXS --stock "$PLASMA_STOCK" --suite academic --output quality-full
```

The model requests go only to the loopback server. Dataset fetching and package/image installation require network access when their local caches are empty. Use a rootless Podman or Docker installation. PLASMA invokes the grader with networking disabled and a read-only filesystem. Set PLASMA_GRADER_IMAGE to a locally available immutable image reference for an archival run. --academic-tasks selects specific academic tasks and omits local probes. --limit applies a sample limit per task for testing the academic pipeline. A limited run cannot establish full-suite accuracy.

## Quantization selection

```bash
plasma campaign --quants UD-IQ2_XXS UD-IQ2_XS UD-IQ2_S --download \
  --reference-quant UD-IQ2_S --stock "$PLASMA_STOCK" --modchip "$PLASMA_MODCHIP" \
  --output quant-campaign
```

Run scripts/quant-inventory.py --output quant-inventory.json for a header-only survey of all pinned files. Per-tensor byte spans include alignment padding. The routed-weight estimate counts eight of 256 experts and excludes the MTP layer. It cannot predict whole-model throughput.

Pass the intended reference quant explicitly and include it among the candidates. A reference that cannot run within the budget leaves automatic selection unavailable. The campaign records every failed case. It writes the measured Pareto frontier and requires an academic run, at least 20 generated tokens/s and the 98% relative-accuracy gate for a speed-qualified selection. Maximum Quality can select a slower eligible quant. Use --suite probes for a functional dry run. The Q1 formats are available by explicit selection for secondary comparisons.

## Additional experiments

* Run scripts/ablation.py with the printed installation prefix and both comparator paths for independent CPU kernel, MoE and MTP trials.
* Run scripts/compiler-sweep.sh for GCC/Clang, AVX2/AVX-512 and LTO builds. scripts/pgo.sh trains GCC PGO on real inference, rebuilds at the same object paths and repeats the workload.
* Run `./scripts/iris-sweep.sh UD-IQ2_XXS iris-results` with the packaged release or a Vulkan source installation. It varies offloaded layers and CPU expert placement at draft depths zero and two. Override `TOKENS`, `REPEATS` and `PLASMA_BIN` if needed. `--xe-kernel packed` loads a 16-byte block header, `subgroup` and `large` also change the reduction group, and `stock` retains default backend dispatch. Use `--flash on` and `--flash off` for separate attention trials. The visible Intel render node, hardware device marker and positive per-client engine activity are required. Verify driver memory accounting and the full quality suite before accepting a GPU result. The sweep reports failure if no GPU trial succeeds.
* CPU repacking, KV precision and context size are independently configurable in a named profile. Reduced KV precision requires paired quality results. The default tuner keeps f16 KV fixed while comparing lossless settings. Run plasma autotune --extended to follow this with separately memory-bounded context, KV and available GPU trials. It requires full paired academic scoring before selecting a different KV format and confirms the finalist on fresh servers. GPU measurements remain experimental pending driver-memory accounting on the laptop. When enabled, upstream Flash Attention and backend support determine which KV formats the graph accepts.


### Native kernel and shader tests

After a release build, run `ctest --test-dir build --output-on-failure`. For per-row matrix timings run `PLASMA_VERIFY=stock build/bin/plasma-verify-test time` and repeat with `PLASMA_VERIFY=fused`. The output fields are type, width, number of columns, numeric fingerprint and nanoseconds per output row across all columns.

For a Vulkan build in `build-vulkan`, use SPIRV-Tools and run the following command. It validates the compiled modules and checks the header offsets in the disassembly. Only GPU execution can test numerical accuracy and dispatch speed on a driver.

```bash
python3 tests/check_spirv.py build-vulkan/_deps/engine-build/ggml/src/ggml-vulkan/vulkan-shaders.spv
```
