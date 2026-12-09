#!/usr/bin/env python3
"""Inspect published GGUF headers at a fixed revision without fetching tensor data."""

import argparse
import concurrent.futures
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "control"))
from gguf_meta import inspect_file
from models import CATALOG
from runtime import atomic_json


def inspect_quant(quant):
    weight, table = CATALOG["quants"][quant]
    url = f"https://huggingface.co/{CATALOG['repository']}/resolve/{CATALOG['revision']}/{weight['path']}"
    # Start with a bounded prefix. Some tokenizers have large merge tables.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(weight["path"]).name
        for limit in (8 << 20, 16 << 20, 32 << 20):
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{limit - 1}"})
            with urllib.request.urlopen(req, timeout=90) as response:
                if (
                    response.headers.get("Content-Range")
                    != f"bytes 0-{limit - 1}/{weight['bytes']}"
                ):
                    raise ValueError("unexpected GGUF byte range")
                data = response.read(limit + 1)
                if len(data) != limit:
                    raise ValueError("incomplete GGUF header download")
            path.write_bytes(data)
            try:
                report = inspect_file(path, payload_file_size=weight["bytes"])
                break
            except ValueError:
                if limit == 32 << 20:
                    raise
    return quant, dict(
        weight_file_bytes=weight["bytes"],
        ngram_file_bytes=table["bytes"],
        header_prefix_bytes=limit,
        header_prefix_sha256=hashlib.sha256(data).hexdigest(),
        selected_expert_weight_bytes_estimate=report[
            "selected_expert_weight_bytes_estimate"
        ],
        output_head=report["examples"]["output.weight"],
        tensor_counts=report["tensor_counts"],
        spans_by_type_bytes=report["span_bytes"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        quants = dict(pool.map(inspect_quant, CATALOG["quants"]))
    atomic_json(
        args.output,
        dict(
            repository=CATALOG["repository"],
            revision=CATALOG["revision"],
            quants=quants,
        ),
    )
    print(args.output)


if __name__ == "__main__":
    main()
