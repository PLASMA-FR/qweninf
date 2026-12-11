"""Run comparators and rank measured official quantizations on this machine."""

import json
import subprocess
import sys
from pathlib import Path

from models import CATALOG, ROOT, download, resolve
from runtime import CONFIG, atomic_json, profile_key

PRIMARY = "UD-IQ2_XXS UD-IQ2_XS UD-IQ2_S UD-IQ2_M UD-Q2_K_XL UD-IQ3_XXS UD-IQ3_S UD-Q3_K_XL UD-IQ4_XS UD-Q4_K_M UD-Q4_K_XL".split()


def frontier(points):
    def dominates(a, b):
        return (
            a["tps"] >= b["tps"]
            and a["accuracy"] >= b["accuracy"]
            and a["peak_pss"] <= b["peak_pss"]
            and (
                a["tps"] > b["tps"]
                or a["accuracy"] > b["accuracy"]
                or a["peak_pss"] < b["peak_pss"]
            )
        )

    return [p for p in points if not any(dominates(other, p) for other in points)]


def campaign(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    quants = args.quants or [
        q
        for q in PRIMARY
        if args.download or (ROOT / CATALOG["quants"][q][0]["path"]).is_file()
    ]
    if not quants:
        raise ValueError(
            "no installed quantizations; select --quants and --download to fetch them"
        )
    if args.reference_quant not in quants:
        raise ValueError("include --reference-quant in the campaign candidates")
    points = []
    failures = {}
    for q in quants:
        try:
            if args.download:
                download(q)
            model = resolve(q)
            folder = out / q
            cli = [sys.executable, str(Path(__file__).with_name("app.py"))]
            shared = ["--model", str(model), "--ctx", "8192", "--profile", "turbo"]
            subprocess.run(
                cli
                + [
                    "autotune",
                    *shared,
                    "--tokens",
                    str(args.tokens),
                    "--repeats",
                    str(args.repeats),
                    "--output",
                    str(folder / "tune"),
                ],
                check=True,
            )
            subprocess.run(
                cli
                + [
                    "benchmark",
                    *shared,
                    "--all",
                    "--contexts",
                    "8192",
                    "--stock",
                    str(args.stock),
                    "--modchip",
                    str(args.modchip),
                    "--tokens",
                    str(args.tokens),
                    "--repeats",
                    str(args.repeats),
                    "--output",
                    str(folder / "bench"),
                ],
                check=True,
            )
            subprocess.run(
                cli
                + [
                    "quality",
                    *shared,
                    "--stock",
                    str(args.stock),
                    "--suite",
                    args.suite,
                    "--output",
                    str(folder / "quality"),
                ],
                check=True,
            )
            quality = json.loads((folder / "quality" / "quality.json").read_text())
            cases = json.loads((folder / "bench" / "results.json").read_text())["cases"]
            measured = next(c for c in cases if c["backend"] == "plasma")
            if quality["configuration"] != measured["config"]:
                raise RuntimeError("quality and benchmark configurations disagree")
            screen = measured["aggregate"]["generation_tps"]
            sustained = False
            if (
                args.suite == "academic"
                and screen >= 20
                and (quality["relative_accuracy"] or 0) >= 0.98
            ):
                # Only prospective speed winners need the extra thermal run.
                folder_thermal = folder / "sustained"
                subprocess.run(
                    cli
                    + [
                        "benchmark",
                        *shared,
                        "--minimum-seconds",
                        str(args.minimum_seconds),
                        "--tokens",
                        str(max(args.tokens, 256)),
                        "--repeats",
                        str(max(args.repeats, 3)),
                        "--output",
                        str(folder_thermal),
                    ],
                    check=True,
                )
                confirm = json.loads((folder_thermal / "results.json").read_text())[
                    "cases"
                ][0]
                if (
                    confirm["config"] != measured["config"]
                    or confirm["binary_sha256"] != measured["binary_sha256"]
                ):
                    raise RuntimeError(
                        "changed configuration during sustained confirmation"
                    )
                measured = confirm
                sustained = (
                    measured["aggregate"]["decode_seconds"] >= args.minimum_seconds
                )
            rows = measured["trials"]
            points.append(
                dict(
                    quant=q,
                    configuration=measured["config"],
                    path=str(model),
                    machine_model_key=profile_key(model),
                    tps=measured["aggregate"]["generation_tps"],
                    screening_tps=screen,
                    confirmed_duration=sustained,
                    decode_seconds=measured["aggregate"]["decode_seconds"],
                    final_round_tps=measured["aggregate"]["repeat_tps"][-1],
                    accuracy=quality["macro_average"]["plasma"],
                    relative=quality["relative_accuracy"],
                    peak_pss=max(r["pss_peak"] for r in rows),
                    reference_accuracy=quality["macro_average"]["stock"],
                )
            )
        except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as e:
            failures[q] = str(e)
        atomic_json(
            out / "frontier.json",
            dict(points=points, frontier=frontier(points), failures=failures),
        )
    reference = next((p for p in points if p["quant"] == args.reference_quant), None)
    quality_eligible = [
        p
        for p in points
        if reference
        and p["accuracy"] >= 0.98 * reference["reference_accuracy"]
        and p["relative"] is not None
        and p["relative"] >= 0.98
    ]
    # Only the academic suite can select a deployment model automatically.
    chosen = {}
    eligible = [
        p
        for p in quality_eligible
        if p["tps"] >= 20 and p["confirmed_duration"] and p["final_round_tps"] >= 20
    ]
    if args.suite == "academic" and quality_eligible:
        chosen["maximum-quality"] = max(
            quality_eligible, key=lambda p: (p["accuracy"], -p["peak_pss"])
        )
    if args.suite == "academic" and eligible:
        for mode, func in [
            ("turbo", lambda p: p["tps"]),
            ("balanced", lambda p: (p["accuracy"], p["tps"])),
        ]:
            chosen[mode] = max(eligible, key=func)
    if args.suite == "academic" and reference:
        atomic_json(CONFIG / "selection.json", chosen)
    atomic_json(
        out / "frontier.json",
        dict(
            points=points,
            frontier=frontier(points),
            failures=failures,
            selected=chosen,
            reference_quant=args.reference_quant,
            suite=args.suite,
        ),
    )
    print(out / "frontier.json")
    return int(bool(failures))
