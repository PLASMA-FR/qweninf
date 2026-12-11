"""Paired, end-to-end decode comparisons. No inference or model loading."""

import json
from pathlib import Path

from bench import aggregate
from runtime import atomic_json


def compare(before, after):
    def cases(data):
        result = {}
        for c in data["cases"]:
            ctx = c["config"]["ctx"]
            if c.get("error") or not c["trials"] or ctx in result:
                raise ValueError("need one successful case per context in each input")
            result[ctx] = c
        return result

    keys = ("cpu", "product", "quota", "allowed_cpus", "kernel")
    if any(before["hardware"].get(k) != after["hardware"].get(k) for k in keys):
        raise ValueError("hardware or CPU allowance differs")
    left, right = cases(before), cases(after)
    if not left or left.keys() != right.keys():
        raise ValueError("context sets differ or are empty")
    pairs = []
    for ctx, a in left.items():
        b = right[ctx]
        if any(a[k] != b[k] for k in ("model", "sampler", "cold_advice")):
            raise ValueError("model, sampler or cache advice differs")
        if a["config"].get("trace") or b["config"].get("trace"):
            raise ValueError("rerun without profiling to compare generation rates")
        if a["config"]["kv"] != b["config"]["kv"]:
            raise ValueError("KV precision differs")

        def identity(row):
            return tuple(
                row.get(k)
                for k in (
                    "task",
                    "repeat",
                    "prompt_sha256",
                    "prompt_n",
                    "requested_tokens",
                    "seed",
                    "generated",
                )
            )

        ar, br = a["trials"], b["trials"]
        if list(map(identity, ar)) != list(map(identity, br)):
            raise ValueError("workload, repetition order or delivered lengths differ")
        if any(r["generated"] != r["requested_tokens"] for r in ar + br):
            raise ValueError("incomplete trial")
        diff = [
            dict(task=l["task"], repeat=l["repeat"])
            for l, r in zip(ar, br)
            if l["output_sha256"] != r["output_sha256"]
        ]

        def summary(x, y):
            old, new = aggregate(x), aggregate(y)
            return dict(
                before=old,
                after=new,
                change_percent=100
                * (new["generation_tps"] / old["generation_tps"] - 1),
            )

        tasks = sorted(set(r["task"] for r in ar))
        pairs.append(
            dict(
                ctx=ctx,
                model=a["model"],
                before_backend=a["backend"],
                after_backend=b["backend"],
                prompt_digests_checked=all(r.get("prompt_sha256") for r in ar),
                before_sha256=a["binary_sha256"],
                after_sha256=b["binary_sha256"],
                changed_settings={
                    k: [a["config"].get(k), b["config"].get(k)]
                    for k in sorted(a["config"].keys() | b["config"].keys())
                    if a["config"].get(k) != b["config"].get(k)
                },
                paired_requests=len(ar),
                output_mismatches=diff,
                pooled=summary(ar, br),
                tasks={
                    task: summary(
                        [r for r in ar if r["task"] == task],
                        [r for r in br if r["task"] == task],
                    )
                    for task in tasks
                },
            )
        )
    return {"machine": {k: before["hardware"].get(k) for k in keys}, "pairs": pairs}


def write_report(args):
    def read(path):
        return json.loads(
            (path / "results.json" if path.is_dir() else path).read_text()
        )

    result = compare(read(args.before), read(args.after))
    out = Path(args.output)
    atomic_json(out / "comparison.json", result)
    lines = [
        "# Paired generation rates",
        "",
        str(result["machine"]["cpu"]),
        "",
        "Rates exclude prefill, the first delivered token of each request and rejected proposals. Digest matches test these sequences only.",
        "",
    ]
    for pair in result["pairs"]:
        n = pair["paired_requests"]
        same = n - len(pair["output_mismatches"])
        lines.extend(
            [
                f"## {pair['ctx']} token capacity",
                "",
                pair["model"],
                "",
                f"{same} of {n} paired output hashes matched.",
                "",
            ]
        )
        if not pair["prompt_digests_checked"]:
            lines.extend(
                [
                    "Legacy run files identify prompts by task, length and seed. Check the original prompt text separately.",
                    "",
                ]
            )
        for k, (x, y) in pair["changed_settings"].items():
            lines.append(f"* {k} changed from {x} to {y}")
        lines.extend(
            [
                "",
                "| Workload | Before tok/s | After tok/s | Change |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, p in {**pair["tasks"], "Pooled": pair["pooled"]}.items():
            lines.append(
                f"| {name} | {p['before']['generation_tps']:.2f} | {p['after']['generation_tps']:.2f} | {p['change_percent']:+.2f}% |"
            )
        lines.append("")
    (out / "comparison.md").write_text("\n".join(lines))
    print(out / "comparison.md")
