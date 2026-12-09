# Architecture and measurement

## Inference path

The native Linux launcher resolves its installation prefix through /proc/self/exe. Python performs setup, model acquisition, measurement and process supervision. The model graph, sampler, token verification, HTTP service and interactive CLI run in native code. The pinned GGUF backend owns tokenizer semantics, the Qwen4 template, hybrid attention, tensor decoding, tool parsing and its thread pool.

CMake verifies the upstream source archive and integrates PLASMA into a private build directory. Three inference operations have independently selectable CPU implementations.

* IQ4_NL row decode loads the original signed 16-entry codebook into a SIMD register. The AVX2 and AVX-512 paths unpack both nibbles, use byte shuffles, sign-extend the values and apply the original FP16 block scale. The hot PLE row has 128 output values.
* IQ2_XXS by Q8_K processes 64 weights per iteration, gathers magnitudes and parity-derived signs and uses VPDPBUSD. Signed activation negation, per-subblock odd scaling and the final eight floating-point accumulator lanes follow the pinned x86 reference. Runtime ISA checks protect the entry point.
* Single-token MoE dispatch uses the already selected expert IDs. Each worker owns a disjoint range of output tiles. It uses the original dot-product trait, activation row stride and scale stage. It handles repeated IDs, the missing-slot sentinel and non-divisible row counts. Batched prefill uses upstream dispatch. Repacking can select a different backend kernel and bypass this operation.

The native MTP controller can choose a draft ceiling from one to five. Each slot samples verified delivery rate by ceiling, includes replay time, tracks acceptance and probes neighboring lengths. Context availability caps each proposal. The MTP loop observes the limit before computing another candidate. Target sampling and verification stay in llama.cpp. CPU load, memory stalls and thermal throttling affect measured throughput. There is currently no separate per-request thermal predictor, performance-counter bandwidth model or prompt classifier.

## Memory

The CPU path uses the original read-only model mappings and file-backed lazy PLE. The loader retains the model's selected expert semantics. The optional recent-page hint table bounds its metadata per calling thread. It can suppress redundant madvise hints. The prefetch-depth setting bounds merged MADV_WILLNEED ranges per call, including during batched prefill. Zero permits all merged ranges. It cannot suppress a model load. Linux controls eviction of real pages.

PLASMA interprets 16G as 16,000,000,000 bytes. Before loading, it requests eviction of the model's pre-existing clean file cache and measures residual residency with mincore. On a regular systemd desktop it enters a user scope with MemoryMax and MemorySwapMax. The supervisor rechecks the effective cgroup v2 limits before starting inference. Pre-existing external resident bytes count against available space. The accounting assumes exclusive use of the model files during the run. Simultaneous loading of the same shards from an unrelated cgroup invalidates external-cache attribution.

Inside an already constrained, swapless environment, the supervisor can reserve up to 2 GB of anonymous pages to tighten the inherited limit. The backend lifetime is bound to the reservation holder. The development VM's inherited ceiling was 17,179,869,184 bytes. With zero residual external model cache, the reservation reduces this to at most 16,000,000,000 bytes for all other charged work. Shared group telemetry includes unrelated activity and the reservation. Process PSS, resident model file bytes and group charge describe overlapping sets and must be reported separately.

An optional Vulkan build tracks non-imported model buffers across allocations with atomic leases, including retry and destruction paths. Imported host buffers share the CPU backing. The CPU budget leaves space for a configurable Vulkan allocation allowance. This conservative reservation may leave capacity unused if the kernel already charges a buffer to the cgroup. DRM client data is recorded separately. Driver-internal allocations and the actual Iris Xe accounting still require laptop validation. GPU runs are experimental and cannot certify the memory target.

## Measurement

The benchmark starts a local native server for each case. It disables prompt caching and uses a fixed greedy workload. The client counts delivered token IDs and requires the final target-model count to match. Decode rate is (delivered IDs minus one) divided by elapsed time from first to last ID. TTFT starts before sending the request. Prompt rate comes from the backend's separate prefill timer. A speculative stream can deliver several tokens together. Latency percentiles reflect client delivery and the JSON records grouped arrivals.

The report preserves context capacity, actual input token count, seed, token-sequence digest and sampling information. Use --prompt-tokens to fill the context with tokenized premises before generation. Cache-cold advice affects only the selected files. Residency is measured afterward. Repeated requests on the same process warm the weights. Temperature, CPU clocks, package energy and driver counters appear where Linux exposes them. An empty sensor field means unavailable. The VM's block timings describe its virtual filesystem.

The tuner screens SIMD kernels for output identity, times candidates and then compares whole-model trials on multiple prompt types. It tests whole-backend ISA, physical versus logical CPUs, batch and microbatch sizes, repacking, recent page hints, direct dispatch and MTP depth. It requires matching greedy output digests for a new configuration and rechecks the winner. Floating-point differences between batch kernels can change greedy completions. The strict comparison can reject a valid speculative configuration. The quality suite assesses accuracy independently.

The campaign compares official quantizations and writes the speed, accuracy and memory Pareto frontier. It measures the same files on the unmodified reference and also compares aggregate accuracy to the explicitly selected reference quantization. Battery Saver uses low polling and a smaller thread budget. Where RAPL is exposed it optimizes delivered tokens per joule. Without energy sensors the score is throughput within the reduced thread budget. Extended tuning launches independent memory-scoped context, compressed KV and optional Vulkan trials. It also measures host-expert placement with bounded 64, 256 and 512 MiB device caches through the upstream MoE cache. Each device cache comes from the GPU allowance. The compiler and PGO sweeps run separately.

