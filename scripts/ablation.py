#!/usr/bin/env python3
"""Repeat the original four-prompt CPU screen with a selected PLASMA install."""

import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument(
    "--prefix", type=Path, required=True, help="installation containing lib/plasma"
)
p.add_argument("--model", required=True)
p.add_argument("--stock", type=Path, required=True)
p.add_argument("--modchip", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--tokens", type=int, default=64)
p.add_argument("--repeats", type=int, default=1)
args = p.parse_args()
sys.path.insert(0, str(args.prefix.resolve() / "lib/plasma"))
from bench import report, run_case
from guard import guarded
from models import resolve
from runtime import LIB, defaults

model = resolve(args.model)
cfg = defaults("turbo")
cases = []


def run():
    specs = [
        ("stock", "stock", {}),
        ("rows", "plasma", dict(rows="avx512")),
        ("experts", "plasma", dict(experts="direct")),
        ("combined", "plasma", dict(experts="direct", rows="avx512")),
        ("mtp1", "plasma", dict(experts="direct", rows="avx512", draft=1)),
        ("unsloth", "unsloth", dict(draft=2)),
        ("modchip", "modchip", dict(draft=2)),
    ]
    for tag, kind, change in specs:
        exe = {
            "stock": args.stock,
            "unsloth": args.stock,
            "modchip": args.modchip,
            "plasma": LIB / "llama-server",
        }[kind]
        case = run_case(
            exe,
            model,
            {**cfg, **change},
            kind,
            args.output / tag,
            ["coding", "math", "conversation", "reasoning"],
            args.tokens,
            args.repeats,
            cold=True,
        )
        case["experiment"] = tag
        cases.append(case)
        report(args.output, cases)
    return int(any(c.get("error") for c in cases))


sys.exit(guarded(16_000_000_000, [model], run))
