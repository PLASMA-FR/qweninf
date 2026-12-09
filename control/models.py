"""Download the two official shards transactionally. No model code is executed."""

import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("models.json").read_text())
ROOT = Path(os.environ.get("PLASMA_MODELS", Path.home() / ".local/share/plasma/models"))
CHUNK = 32 << 20


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while block := f.read(4 << 20):
            h.update(block)
        return h.hexdigest()


def fetch(entry, directory, workers=6):
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / Path(entry["path"]).name
    with dst.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dst.is_file() and digest(dst) == entry["sha256"]:
            return dst
        # Many official variants use a byte-identical second shard. Share the
        # immutable inode after checking its complete digest.
        if "-00002-of-" in dst.name:
            for other in directory.parent.glob("UD-*/*-00002-of-00002.gguf"):
                if (
                    other != dst
                    and other.stat().st_size == entry["bytes"]
                    and digest(other) == entry["sha256"]
                ):
                    link = dst.with_suffix(".link")
                    link.unlink(missing_ok=True)
                    try:
                        os.link(other, link)
                    except OSError:
                        continue
                    link.replace(dst)
                    return dst
        size = entry["bytes"]
        partial = dst.with_suffix(".partial")
        index = dst.with_suffix(".ranges")
        done = set()
        if partial.exists() and partial.stat().st_size == size and index.exists():
            done = set(map(int, index.read_text().split()))
        blocks = list(range(0, size, CHUNK))
        needed = sum(min(CHUNK, size - i) for i in blocks if i not in done)
        if shutil.disk_usage(directory).free < needed:
            raise OSError(f"need space for {needed} more bytes under {directory}")
        url = f"https://huggingface.co/{CATALOG['repository']}/resolve/{CATALOG['revision']}/{entry['path']}"
        with partial.open("r+b" if partial.exists() else "w+b") as out:
            out.truncate(size)

            def read(start):
                end = min(size, start + CHUNK) - 1
                for attempt in range(4):
                    try:
                        req = urllib.request.Request(
                            url, headers={"Range": f"bytes={start}-{end}"}
                        )
                        with urllib.request.urlopen(req, timeout=90) as response:
                            if (
                                response.headers.get("Content-Range")
                                != f"bytes {start}-{end}/{size}"
                            ):
                                raise ValueError("incorrect HTTP byte range")
                            pos = start
                            while buf := response.read(1 << 20):
                                if pos + len(buf) > end + 1 or os.pwrite(
                                    out.fileno(), buf, pos
                                ) != len(buf):
                                    raise OSError("invalid range write")
                                pos += len(buf)
                            if pos != end + 1:
                                raise OSError("incomplete response")
                        return start
                    except (OSError, ValueError):
                        if attempt == 3:
                            raise
                        time.sleep(2**attempt)

            with (
                concurrent.futures.ThreadPoolExecutor(workers) as pool,
                index.open("a" if done else "w") as log,
            ):
                jobs = [pool.submit(read, i) for i in blocks if i not in done]
                for job in concurrent.futures.as_completed(jobs):
                    print(job.result(), file=log, flush=True)
            os.fsync(out.fileno())
        if digest(partial) != entry["sha256"]:
            index.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dst.name}")
        partial.replace(dst)
        index.unlink(missing_ok=True)
        return dst


def download(quant):
    files = CATALOG["quants"][quant]
    paths = [fetch(e, ROOT / quant) for e in files]
    return paths[0]


def resolve(model):
    if model == "qwen4":
        models = sorted(ROOT.glob("UD-*/*-00001-of-00002.gguf"))
        if len(models) != 1:
            raise ValueError(
                "select --model UD-... or a GGUF path when zero or multiple models are installed"
            )
        model = str(models[0])
    if model in CATALOG["quants"]:
        model = ROOT / CATALOG["quants"][model][0]["path"]
    path = Path(model).expanduser().resolve(strict=True)
    from gguf_meta import inspect_file

    identity = inspect_file(path, identity_only=True)
    name = identity.get("general.name", "").lower()
    if (
        identity.get("general.architecture") != "qwen4exp"
        or "qwen4-35b-a3b" not in name
    ):
        raise ValueError("expected the first Qwen4-35B-A3B GGUF shard")
    return path
