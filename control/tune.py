import json
import os
import statistics
import subprocess
from pathlib import Path

from bench import report, run_case
from hardware import cores, profile_hardware
from runtime import CONFIG, LIB, atomic_json, profile_key, wide_available


def kernel_sweep():
    flags = (
        Path("/proc/cpuinfo").read_text().split("flags", 1)[-1].splitlines()[0].split()
    )
    choices = [("stock", "stock")]
    if "avx2" in flags and "f16c" in flags:
        choices.append(("avx2", "stock"))
    if "avx512bw" in flags and "f16c" in flags:
        choices.append(("avx512", "stock"))
    if "avx512_vnni" in flags and "avx512dq" in flags:
        choices.append(("stock", "vnni"))
    trials = []
    for repeat in range(3):
        for rows, dot in (
            choices[repeat % len(choices) :] + choices[: repeat % len(choices)]
        ):
            r = json.loads(
                subprocess.check_output(
                    [LIB / "plasma-kernels"],
                    env=dict(os.environ, PLASMA_ROWS=rows, PLASMA_DOT=dot),
                )
            )
            trials.append(dict(rows=rows, dot=dot, repeat=repeat, **r))
    if len({(r["row_hash"], r["dot_hash"]) for r in trials}) != 1:
        raise RuntimeError("kernel output differs from the reference")

    def pick(key, metric):
        groups = {}
        for r in trials:
            groups.setdefault(r[key], []).append(r[metric])
        name = min(groups, key=lambda v: statistics.median(groups[v]))
        return (
            name
            if statistics.median(groups[name])
            < 0.98 * statistics.median(groups["stock"])
            else "stock"
        )

    return trials, dict(
        rows=pick("rows", "row_ns_per_128"), dot=pick("dot", "dot_ns_per_2048")
    )


def optimize(args, model, cfg, out):
    atomic_json(
        out / "hardware.json", profile_hardware(LIB / "plasma-bandwidth", model)
    )
    kernels, choice = kernel_sweep()
    atomic_json(out / "kernels.json", kernels)
    cases = []

    def score(case):
        rows = case["trials"]
        if case.get("error") or len(rows) != len(args.tasks) * args.repeats:
            return 0
        if args.profile == "battery-saver" and all(r["package_w"] for r in rows):
            return statistics.median(
                r["tg_tps"] / max(0.01, sum(r["package_w"].values())) for r in rows
            )
        return statistics.harmonic_mean(r["tg_tps"] for r in rows)

    def measure(c):
        case = run_case(
            LIB / "llama-server",
            model,
            c,
            "plasma",
            out / f"trial-{len(cases):03}",
            args.tasks,
            args.tokens,
            args.repeats,
            args.prompt_tokens,
        )
        cases.append(case)
        report(out, cases)
        return case

    best = measure(cfg)
    if not score(best):
        raise RuntimeError(f"baseline failed, see {out}")
    base_ids = [r["output_sha256"] for r in best["trials"]]
    physical, logical = cores()
    # Search one setting group at a time, preserving the incumbent.
    stages = [
        [dict(engine="avx512")] if wide_available() else [],
        [choice],
        [dict(experts="direct")],
        [
            dict(threads=n, affinity=a)
            for n, a in [
                (max(1, len(physical) - 1), "physical"),
                (len(physical), "physical"),
                (len(logical), "logical"),
            ]
        ],
        [dict(batch=b, ubatch=u) for b, u in ((128, 64), (512, 128), (512, 256))],
        [dict(repack=True)],
        [dict(prefetch="recent"), dict(prefetch="off")],
        [dict(prefetch_depth=depth, prefetch="upstream") for depth in (4, 16, 64)],
        [dict(draft=n) for n in [1, 2, 3, 4, 5, "auto"]],
    ]
    if args.profile == "battery-saver":
        stages[3] = [
            dict(threads=n, affinity="physical", poll=0)
            for n in range(1, max(2, len(physical) // 2 + 1))
        ]
    seen = {json.dumps(cfg, sort_keys=True)}
    for stage in stages:
        start = best["config"]
        for change in stage:
            attempt = {**start, **change}
            key = json.dumps(attempt, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            case = measure(attempt)
            same = base_ids == [r["output_sha256"] for r in case["trials"]]
            if same and score(case) > 1.02 * score(best):
                best = case
    # Recheck the finalist and the baseline on a fresh server before saving it.
    confirm = measure(best["config"])
    reference = measure(cfg)
    winner = (
        confirm
        if score(confirm) > 1.02 * score(reference)
        and base_ids == [r["output_sha256"] for r in confirm["trials"]]
        else reference
    )
    if not score(winner):
        raise RuntimeError("confirmation failed")
    target = CONFIG / "tuning" / profile_key(model) / (args.profile + ".json")
    atomic_json(target, winner["config"])
    print(target)
