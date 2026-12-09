"""Charge weights, page cache and inference to a cgroup v2 memory boundary."""

import mmap
import os
import subprocess
import sys

from hardware import cgroup, group_limit, read, residency, shards

BOUNDARY = {}


def parse_limit(value):
    units = {"G": 10**9, "GB": 10**9, "M": 10**6, "MB": 10**6, "": 1}
    import re

    m = re.fullmatch(r"(\d+)(GB|MB|G|M)?", str(value).upper())
    if not m:
        raise ValueError("use a byte count or decimal GB/MB")
    size = int(m[1]) * units[m[2] or ""]
    if not 0 < size <= 16_000_000_000:
        raise ValueError("the maximum PLASMA inference budget is 16 GB")
    return size


def guarded(limit, models, fn):
    # Flush pre-existing clean cache for these exact files before the first map.
    # Reserve for pages still charged to a different group (e.g. other readers).
    files = sorted({s for model in models for s in shards(model)})
    external = residency(files, evict=True)
    ceiling = group_limit("memory.max")
    swap_disabled = (
        group_limit("memory.swap.max") == 0
        or len((read("/proc/swaps") or "").splitlines()) == 1
    )
    needed = max(0, ceiling - limit + external) if ceiling is not None else None
    if swap_disabled and needed is not None and needed <= 2_000_000_000:
        BOUNDARY.update(
            budget_bytes=limit,
            cgroup=str(cgroup()),
            ceiling_bytes=ceiling,
            reservation_bytes=needed,
            external_file_bytes=external,
            swap_disabled=swap_disabled,
        )
        if not needed:
            return fn()
        # A small, already-capped, swapless container can reserve the difference.
        # Private anonymous pages stay charged until the supervised work ends.
        with mmap.mmap(
            -1, needed, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        ) as reserve:
            for offset in range(0, needed, mmap.PAGESIZE):
                reserve[offset] = 1
            return fn()
    if os.environ.get("PLASMA_IN_SCOPE") or limit <= external:
        raise RuntimeError(
            f"unable to enforce {limit} bytes in {cgroup()}; external resident bytes {external}"
        )
    cmd = [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "-p",
        f"MemoryMax={limit}",
        "-p",
        "MemorySwapMax=0",
        "--",
        sys.executable,
        *sys.argv,
    ]
    return subprocess.call(cmd, env=dict(os.environ, PLASMA_IN_SCOPE="1"))
