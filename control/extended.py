"""Independently bounded full-model trials for context, KV and device placement."""

import json
import statistics
import subprocess
import sys
from pathlib import Path

from hardware import inventory
from runtime import CONFIG, LIB, atomic_json, load_profile, profile_key


def extended_tune(args, model, argv, out):
    app = [sys.executable, str(LIB / "app.py")]
    out.mkdir(parents=True, exist_ok=True)
    # Start each device candidate outside any prior candidate's memory scope.
    subprocess.run(
        app + [v for v in argv if v != "--extended"] + ["--output", str(out / "cpu")],
        check=True,
    )
    baseline = load_profile(args.profile, model)
    common = [
        "--model",
        str(model),
        "--profile",
        args.profile,
        "--ram-limit",
        str(args.ram_limit),
    ]
    results = []
    report = out / "placements.json"

    def flags(cfg):
        return [
            "--ctx",
            str(cfg["ctx"]),
            "--kv",
            cfg["kv"],
            "--gpu-layers",
            str(cfg["gpu_layers"]),
            "--expert-cache-mib",
            str(cfg.get("expert_cache_mib", 0)),
            "--gpu-budget",
            str(cfg["gpu_budget"]),
        ]

    def measure(cfg):
        folder = out / f"placement-{len(results):03d}"
        row = {"config": cfg}
        results.append(row)
        cmd = app + [
            "benchmark",
            *common,
            *flags(cfg),
            "--tokens",
            str(args.tokens),
            "--repeats",
            str(args.repeats),
            "--prompt-tokens",
            str(args.prompt_tokens),
            "--tasks",
            *args.tasks,
            "--output",
            str(folder),
        ]
        status = subprocess.run(cmd).returncode
        row["exit_code"] = status
        if status == 0:
            case = json.loads((folder / "results.json").read_text())["cases"][0]
            trials = case["trials"]
            rates = [t["tg_tps"] for t in trials]
            row["decode_tps"] = statistics.harmonic_mean(rates)
            row["score"] = row["decode_tps"]
            if args.profile == "battery-saver" and all(t["package_w"] for t in trials):
                row["score"] = statistics.median(
                    t["tg_tps"] / max(0.01, sum(t["package_w"].values()))
                    for t in trials
                )
            row["output_hashes"] = [t["output_sha256"] for t in trials]
        atomic_json(report, results)
        return row

    first = measure(baseline)
    if first["exit_code"]:
        raise RuntimeError(f"extended baseline failed, see {out}")
    best = first
    minimum_ctx = args.ctx or baseline["ctx"]
    stages = [
        [{"ctx": ctx} for ctx in (minimum_ctx, 16384, 32768) if ctx >= minimum_ctx],
        [{"kv": kind} for kind in ("f16", "q8_0", "q4_0")],
    ]
    if inventory()["gpu"]:
        stages.append(
            [{"gpu_layers": n} for n in (1, 4, 8, 20, 41)]
            + [{"gpu_layers": 41, "expert_cache_mib": size} for size in (64, 256, 512)]
        )
    for stage in stages:
        incumbent = best["config"]
        for change in stage:
            cfg = {**incumbent, **change}
            if cfg == incumbent:
                continue
            row = measure(cfg)
            if row["exit_code"] or row["score"] <= best["score"] * 1.02:
                continue
            if cfg["gpu_layers"]:
                row["decision"] = (
                    "experimental GPU result requires driver-memory validation"
                )
                continue
            if cfg["kv"] != baseline["kv"]:
                folder = out / f"quality-{len(results):03d}"
                cmd = app + [
                    "quality",
                    *common,
                    *flags(cfg),
                    "--suite",
                    "academic",
                    "--output",
                    str(folder),
                ]
                if args.stock:
                    cmd += ["--stock", str(args.stock)]
                if subprocess.run(cmd).returncode:
                    row["decision"] = "quality evaluation unavailable"
                    continue
                ratio = json.loads((folder / "quality.json").read_text())[
                    "relative_accuracy"
                ]
                row["relative_accuracy"] = ratio
                if ratio is None or ratio < 0.98:
                    continue
            elif row["output_hashes"] != first["output_hashes"]:
                continue
            best = row
    if best is not first:
        confirmed = measure(best["config"])
        reference = measure(baseline)
        if (
            confirmed["exit_code"] == 0
            and reference["exit_code"] == 0
            and confirmed["score"] > 1.02 * reference["score"]
            and confirmed["output_hashes"] == best["output_hashes"]
        ):
            atomic_json(
                CONFIG / "tuning" / profile_key(model) / (args.profile + ".json"),
                best["config"],
            )
            best["decision"] = "confirmed and saved"
    atomic_json(report, results)
    print(report)
