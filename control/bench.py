import hashlib
import json
import os
import statistics
import threading
import time
from pathlib import Path

from guard import BOUNDARY
from hardware import (
    cgroup,
    drm_clients,
    integer,
    inventory,
    read,
    residency,
    sensor_values,
    shards,
)
from runtime import PROMPTS, atomic_json, executable, request, server


def counters(path):
    content = read(path) or ""
    return {
        k.rstrip(":"): int(v.split()[0])
        for line in content.splitlines()
        if len(pair := line.split(None, 1)) == 2
        for k, v in [pair]
        if v.split()[0].isdigit()
    }


def process_stat(pid):
    fields = (read(f"/proc/{pid}/stat") or "").rpartition(") ")[2].split()
    if len(fields) < 22:
        return {}
    return dict(
        major_faults=int(fields[9]),
        cpu_ticks=int(fields[11]) + int(fields[12]),
        read_bytes=counters(f"/proc/{pid}/io").get("read_bytes", 0),
    )


def telemetry(pid):
    mem = counters(f"/proc/{pid}/smaps_rollup")
    group = cgroup(pid)
    return dict(
        monotonic_ns=time.monotonic_ns(),
        rss_bytes=mem.get("Rss", 0) * 1024,
        pss_bytes=mem.get("Pss", 0) * 1024,
        charged_bytes=integer(group / "memory.current"),
        file_bytes=counters(group / "memory.stat").get("file"),
        cpu_khz=sensor_values("devices/system/cpu/cpu*/cpufreq/scaling_cur_freq"),
        temperatures_c=sensor_values("class/hwmon/hwmon*/temp*_input", 1000),
        drm_clients=drm_clients(pid),
        gpu_busy_pct=sensor_values("class/drm/card*/device/gpu_busy_percent"),
        package_uj={
            k: v
            for k, v in sensor_values(
                "class/powercap/intel-rapl:[0-9]*/energy_uj"
            ).items()
            if (read(Path(k).parent / "name") or "").startswith("package-")
        },
        **process_stat(pid),
    )


def gpu_engine_utilization(first, last):
    elapsed = last["monotonic_ns"] - first["monotonic_ns"]
    if elapsed <= 0:
        return {}
    usage = {}
    for client in first["drm_clients"].keys() & last["drm_clients"].keys():
        old, new = first["drm_clients"][client], last["drm_clients"][client]
        for name, counter in new.items():
            if (
                not name.startswith("drm-engine-")
                or not counter.endswith(" ns")
                or name not in old
            ):
                continue
            engine = name.removeprefix("drm-engine-")
            capacity = int(new.get("drm-engine-capacity-" + engine, "1"))
            delta = int(counter.split()[0]) - int(old[name].split()[0])
            if delta >= 0 and capacity > 0:
                usage[f"{client}/{engine}"] = 100 * delta / (elapsed * capacity)
    return usage


def build_prompt(port, kind, used):
    prompt = PROMPTS[kind]
    if not used:
        return prompt
    with request(port, "/tokenize", {"content": prompt}) as r:
        suffix = json.load(r)["tokens"]
    with request(
        port,
        "/tokenize",
        {
            "content": " Notes from the lab record power, temperature and elapsed time.\n"
        },
    ) as r:
        prefix = json.load(r)["tokens"]
    if used < len(suffix):
        raise ValueError("prompt token count shorter than task")
    length = used - len(suffix)
    return (prefix * (length // len(prefix) + 1))[:length] + suffix


def trial(port, pid, kind, count, prompt_tokens, seed):
    prompt = build_prompt(port, kind, prompt_tokens)
    samples = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            samples.append(telemetry(pid))
            stop.wait(1)

    worker = threading.Thread(target=monitor)
    worker.start()
    ids, arrivals = [], []
    t0 = time.monotonic()
    final = None
    try:
        payload = dict(
            prompt=prompt,
            n_predict=count,
            cache_prompt=False,
            stream=True,
            return_tokens=True,
            temperature=0.0,
            seed=seed,
            ignore_eos=True,
        )
        with request(
            port, "/completion", payload, timeout=max(600, prompt_tokens)
        ) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                raw = line[6:].strip()
                if raw == b"[DONE]":
                    break
                packet = json.loads(raw)
                if packet.get("error"):
                    raise RuntimeError(str(packet["error"]))
                if packet.get("stop"):
                    final = packet
                elif tokens := packet.get("tokens"):
                    ids.extend(tokens)
                    arrivals.extend([time.monotonic()] * len(tokens))
    finally:
        stop.set()
        worker.join()
    if not final or len(ids) != count or final["timings"]["predicted_n"] != len(ids):
        raise ValueError(
            f"incomplete generation, delivered {len(ids)} of {count} tokens"
        )
    if final.get("truncated"):
        raise ValueError("prompt was truncated")
    if final.get("tokens_cached", 0) and final.get("tokens_evaluated", 0) < 1:
        raise ValueError("unexpected prompt replay")
    samples.append(telemetry(pid))
    delta = arrivals[-1] - arrivals[0]
    if len(ids) < 2 or delta <= 0:
        raise ValueError("need at least two separately delivered token events")
    lat = [1000 * (b - a) for a, b in zip(arrivals, arrivals[1:])]
    timings = final["timings"]
    duration = time.monotonic() - t0
    first, last = samples[0], samples[-1]
    power = {
        k: (v - first["package_uj"][k]) / 1e6 / duration
        for k, v in last["package_uj"].items()
        if k in first["package_uj"] and v >= first["package_uj"][k]
    }
    return dict(
        task=kind,
        prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        requested_tokens=count,
        prompt_n=timings["prompt_n"],
        seed=seed,
        generated=len(ids),
        tg_tps=(len(ids) - 1) / delta,
        prompt_tps=timings["prompt_per_second"],
        server_tg_tps=timings["predicted_per_second"],
        ttft_s=arrivals[0] - t0,
        latency_median_ms=statistics.median(lat),
        latency_worst_ms=max(lat),
        batched_arrivals=lat.count(0),
        wall_s=duration,
        output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        rss_peak=max(s["rss_bytes"] for s in samples),
        rss_mean=statistics.mean(s["rss_bytes"] for s in samples),
        pss_mean=statistics.mean(s["pss_bytes"] for s in samples),
        drm_engine_utilization_pct=gpu_engine_utilization(first, last),
        pss_peak=max(s["pss_bytes"] for s in samples),
        cgroup_sampled_peak=max(s["charged_bytes"] for s in samples),
        read_bytes=last["read_bytes"] - first["read_bytes"],
        major_faults=last["major_faults"] - first["major_faults"],
        cpu_core_equivalents=(last["cpu_ticks"] - first["cpu_ticks"])
        / os.sysconf("SC_CLK_TCK")
        / duration,
        draft_n=timings.get("draft_n", 0),
        draft_accepted=timings.get("draft_n_accepted", 0),
        package_w=power or None,
        samples=samples,
    )


def timed_seconds(row):
    return (row["generated"] - 1) / row["tg_tps"]


def aggregate(rows):
    n = sum(r["generated"] - 1 for r in rows)
    decode_s = sum(map(timed_seconds, rows))
    proposals = sum(r["draft_n"] for r in rows)
    accepted = sum(r["draft_accepted"] for r in rows)
    if not 0 <= accepted <= proposals:
        raise ValueError("inconsistent speculative counts")
    rounds = {}
    for row in rows:
        run = rounds.setdefault(row["repeat"], [0, 0.0])
        run[0] += row["generated"] - 1
        run[1] += timed_seconds(row)
    return dict(
        delivered_tokens=sum(r["generated"] for r in rows),
        timed_tokens=n,
        decode_seconds=decode_s,
        generation_tps=n / decode_s,
        repeat_tps=[total / seconds for total, seconds in rounds.values()],
        worst_request_tps=min(r["tg_tps"] for r in rows),
        peak_rss_bytes=max(r["rss_peak"] for r in rows),
        peak_pss_bytes=max(r["pss_peak"] for r in rows),
        accepted=accepted,
        proposed=proposals,
        acceptance=accepted / proposals if proposals else None,
        major_faults=sum(r["major_faults"] for r in rows),
        read_bytes=sum(r["read_bytes"] for r in rows),
    )


def run_case(
    exe,
    model,
    cfg,
    kind,
    out,
    tasks,
    tokens,
    repeats,
    prompt_tokens=0,
    cold=False,
    minimum_seconds=0,
):
    if prompt_tokens + tokens >= cfg["ctx"]:
        raise ValueError("requested prompt plus generation exceeds context capacity")
    out.mkdir(parents=True, exist_ok=True)
    files = shards(model)
    resolved_binary = executable(exe, cfg)
    with resolved_binary.open("rb") as binary:
        binary_hash = hashlib.sha256(binary.read()).hexdigest()
    result = dict(
        backend=kind,
        binary=str(resolved_binary),
        binary_sha256=binary_hash,
        model=model.name,
        config=cfg,
        boundary=BOUNDARY.copy(),
        residency_before_bytes=residency(files, evict=cold),
        cold_advice=cold,
        sampler={
            "temperature": 0.0,
            "seed": 42,
            "ignore_eos": True,
            "cache_prompt": False,
        },
        trials=[],
    )
    path = out / "case.json"
    atomic_json(path, result)
    try:
        with server(exe, model, cfg, kind, out / "server.log") as (port, proc):
            if cfg["gpu_layers"]:
                logs = (out / "server.log").read_text(errors="replace")
                marker = next(
                    (
                        line
                        for line in logs.splitlines()
                        if line.startswith("PLASMA_INTEL_VK ")
                    ),
                    None,
                )
                if not marker:
                    raise RuntimeError(
                        "Intel Vulkan device initialization was not confirmed"
                    )
                result["vulkan_device"] = marker
            result["resident_after_load_bytes"] = residency(files)
            decode_s = 0.0
            repeat = 0
            while repeat < repeats or decode_s < minimum_seconds:
                for task in tasks:
                    row = trial(port, proc.pid, task, tokens, prompt_tokens, 42)
                    decode_s += timed_seconds(row)
                    row["repeat"] = repeat
                    row["cache_condition"] = (
                        "first request after load"
                        if not result["trials"]
                        else "same-process warm weights"
                    )
                    result["trials"].append(row)
                    atomic_json(path, result)
                repeat += 1
            result["residency_after_bytes"] = residency(files)
        rows = result["trials"]
        result["aggregate"] = aggregate(rows)
        if cfg.get("trace"):
            from decode_trace import parse_trace

            result["cpu_trace"] = parse_trace(out / "server.log")
        if cfg["gpu_layers"] and not any(
            any(float(v) > 0 for v in r["drm_engine_utilization_pct"].values())
            for r in result["trials"]
        ):
            raise RuntimeError(
                "no positive per-client Intel DRM engine activity observed"
            )
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        result["error"] = str(error)
    atomic_json(path, result)
    return result


def report(out, cases):
    atomic_json(out / "results.json", dict(hardware=inventory(), cases=cases))
    lines = [
        "# Generation measurements",
        "",
        "Client decode speed excludes the first token and prompt time. Each rate counts delivered token IDs. Context is allocated capacity. See JSON for occupied prompt length and raw samples.",
        "",
        "| Backend | Context | Task | Output tokens | Decode tok/s | Prompt tok/s | TTFT s | Peak sampled RSS GB |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        for r in case["trials"]:
            lines.append(
                f"| {case['backend']} | {case['config']['ctx']} | {r['task']} | {r['generated']} | {r['tg_tps']:.2f} | {r['prompt_tps']:.2f} | {r['ttft_s']:.3f} | {r['rss_peak'] / 1e9:.2f} |"
            )
        aggregate = case.get("aggregate")
        if aggregate and not case.get("error"):
            lines.append(
                f"| {case['backend']} | {case['config']['ctx']} | **Pooled** | {aggregate['delivered_tokens']} | **{aggregate['generation_tps']:.2f}** | | | {aggregate['peak_rss_bytes'] / 1e9:.2f} |"
            )
        if case.get("decision"):
            lines.append(
                f"| {case['backend']} | {case['config']['ctx']} | {case['decision']} | | | | | |"
            )
        if case.get("error"):
            lines.append(
                f"| {case['backend']} | {case['config']['ctx']} | {case['error']} | | | | | |"
            )
    (out / "results.md").write_text("\n".join(lines) + "\n")
