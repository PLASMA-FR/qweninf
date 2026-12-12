"""Download the two official shards transactionally. No model code is executed."""

import concurrent.futures
import fcntl
import hashlib
import http.client
import json
import os
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("models.json").read_text())
ROOT = Path(os.environ.get("PLASMA_MODELS", Path.home() / ".local/share/plasma/models"))
CHUNK = 32 << 20


def notice(message):
    print(message, file=sys.stderr, flush=True)


class Progress:
    """Report activity on stderr, keeping stdout usable as a model path."""

    def __init__(self, label, size, offset=0):
        self.label = label
        self.size = size
        self.offset = self.previous = offset
        self.started = self.active = time.monotonic()
        self.next_update = 0
        self.update(offset)

    def update(self, count, *, final=False):
        now = time.monotonic()
        if count != self.previous:
            self.previous, self.active = count, now
        if now < self.next_update and not final:
            return
        tty = sys.stderr.isatty()
        self.next_update = now + (1 if tty else 30)
        elapsed = now - self.started
        speed = (count - self.offset) / elapsed if elapsed else 0
        text = (
            f"{self.label} {100 * count / self.size:5.1f}%  "
            f"{count / 1e9:.3f}/{self.size / 1e9:.3f} GB"
        )
        if now - self.active >= 5:
            text += f"  waiting for data {int(now - self.active)}s"
        elif elapsed and count > self.offset:
            text += f"  {speed / 1e6:.2f} MB/s"
        if tty:
            text = "\r\033[K" + text
        print(text, end="\n" if final or not tty else "", file=sys.stderr, flush=True)


def digest(path):
    notice(f"Verifying {path.name}")
    with path.open("rb") as f:
        h = hashlib.sha256()
        meter = Progress("SHA-256", max(1, os.fstat(f.fileno()).st_size))
        while block := f.read(4 << 20):
            h.update(block)
            meter.update(f.tell())
        meter.update(f.tell(), final=True)
        return h.hexdigest()


def fetch(entry, directory, workers=6):
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / Path(entry["path"]).name
    with dst.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            notice(f"Another download holds {dst.name}. Waiting for it to finish.")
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
            stopped = threading.Event()
            # Each worker owns one slot per range. A retry overwrites its
            # previous byte count, so retransmitted bytes never inflate progress.
            received = [0] * len(blocks)
            if done:
                notice(f"Resuming with {len(done)}/{len(blocks)} chunks saved")
            meter = Progress("Download", size, size - needed)

            def read(start):
                end = min(size, start + CHUNK) - 1
                for attempt in range(4):
                    if stopped.is_set():
                        return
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
                            while buf := response.read(256 << 10):
                                if stopped.is_set():
                                    return
                                if pos + len(buf) > end + 1 or os.pwrite(
                                    out.fileno(), buf, pos
                                ) != len(buf):
                                    raise OSError("invalid range write")
                                pos += len(buf)
                                received[start // CHUNK] = pos - start
                            if pos != end + 1:
                                raise OSError("incomplete response")
                        return start
                    except (OSError, ValueError, http.client.HTTPException) as exc:
                        if attempt == 3:
                            raise OSError(
                                f"{dst.name} at byte {start} failed after 4 attempts: {exc}"
                            ) from exc
                        received[start // CHUNK] = 0
                        notice(
                            f"\nRetry {attempt + 1}/3 at byte {start} in {2**attempt}s ({exc})"
                        )
                        if stopped.wait(2**attempt):
                            return

            with (
                concurrent.futures.ThreadPoolExecutor(workers) as pool,
                index.open("a" if done else "w") as log,
            ):
                try:
                    jobs = {pool.submit(read, i) for i in blocks if i not in done}
                    while jobs:
                        ready, jobs = concurrent.futures.wait(
                            jobs,
                            timeout=1,
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )
                        for job in ready:
                            print(job.result(), file=log, flush=True)
                        meter.update(size - needed + sum(received))
                except BaseException:
                    stopped.set()
                    pool.shutdown(wait=False, cancel_futures=True)
                    notice(
                        "\nStopping transfer. Rerun the same command to resume saved chunks."
                    )
                    raise
            meter.update(size, final=True)
            notice("Saving to disk")
            os.fsync(out.fileno())
        if digest(partial) != entry["sha256"]:
            index.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dst.name}")
        partial.replace(dst)
        index.unlink(missing_ok=True)
        return dst


def download(quant):
    files = CATALOG["quants"][quant]
    directory = ROOT / quant
    total = sum(entry["bytes"] for entry in files)
    notice(f"{quant} ({total / 1e9:.2f} GB) in {directory}")
    paths = []
    for i, entry in enumerate(files, 1):
        notice(f"[{i}/{len(files)}] {Path(entry['path']).name}")
        paths.append(fetch(entry, directory))
    notice("All model files verified.")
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
