import contextlib
import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from hardware import cgroup, cores, read

LIB = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "plasma"
PROMPTS = {
    "coding": "Implement a bounded LRU cache in C++ and explain iterator invalidation.",
    "math": "Derive the sum of the first n cubes using induction. Show each step.",
    "reasoning": "Three boxes are labeled apples, oranges and mixed. Every label is wrong. Explain the minimum draws to identify all boxes.",
    "conversation": "Explain how to plan a three-day walking holiday for two friends with different fitness levels.",
}


def defaults(mode):
    physical, logical = cores()
    quota = (read(cgroup() / "cpu.max") or "max 1").split()
    count = (
        min(len(physical), max(1, int(quota[0]) // int(quota[1])))
        if quota[0] != "max"
        else len(physical)
    )
    return dict(
        threads=max(1, count // 2) if mode == "battery-saver" else count,
        affinity="physical",
        engine="avx2",
        experts="stock",
        verify="stock",
        draft_vocab=0,
        xe_kernel="stock",
        cpu_moe=False,
        trace=False,
        flash="auto",
        draft=0,
        rows="stock",
        dot="stock",
        ctx=8192,
        batch=256,
        ubatch=128,
        kv="f16",
        poll=0 if mode == "battery-saver" else 50,
        gpu_layers=0,
        gpu_budget=1_000_000_000,
        prefetch="upstream",
        prefetch_depth=0,
        expert_cache_mib=0,
        repack=False,
    )


def profile_key(model):
    cpu = (read("/proc/cpuinfo") or "").split("\n\n")[0]
    keys = [
        s
        for s in cpu.splitlines()
        if s.startswith(("model name", "flags", "microcode"))
    ]
    st = model.stat()
    binary = LIB / "llama-server"
    identity = [
        str(model),
        st.st_size,
        st.st_mtime_ns,
        cores(),
        keys,
        read(cgroup() / "cpu.max"),
        [
            (str(p), p.stat().st_size, p.stat().st_mtime_ns)
            for p in [binary, LIB / "avx512/llama-server", LIB / "vulkan/llama-server"]
            if p.exists()
        ],
    ]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]


def load_profile(name, model):
    import re

    if not re.fullmatch("[a-z0-9_-]+", name):
        raise ValueError("invalid profile name")
    cfg = defaults(name)
    if name == "lossless":
        return cfg
    custom = CONFIG / "profiles" / (name + ".json")
    if custom.exists():
        vals = json.loads(custom.read_text())
        if set(vals) - set(cfg):
            raise ValueError("unknown custom profile field")
        cfg.update(vals)
    elif name not in ("balanced", "turbo", "maximum-quality", "battery-saver"):
        raise ValueError(f"missing custom profile {custom}")
    tuned = CONFIG / "tuning" / profile_key(model) / (name + ".json")
    if tuned.exists():
        cfg.update(json.loads(tuned.read_text()))
    return cfg


def atomic_json(path, data):
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def options(model, cfg, kind="plasma"):
    if cfg["gpu_layers"]:
        if kind != "plasma" or not any(
            read(d) == "0x8086"
            for d in Path("/sys/class/drm").glob("renderD*/device/vendor")
        ):
            raise ValueError(
                "GPU experiments require the PLASMA Vulkan build and a visible Intel render node"
            )
        if not 0 < cfg["gpu_budget"] < 16_000_000_000:
            raise ValueError("invalid GPU buffer reservation")

    cmd = [
        "-m",
        str(model),
        "-c",
        str(cfg["ctx"]),
        "-t",
        str(cfg["threads"]),
        "-tb",
        str(cfg["threads"]),
        "-b",
        str(cfg["batch"]),
        "-ub",
        str(cfg["ubatch"]),
        "-ngl",
        str(cfg["gpu_layers"]),
        "--poll",
        str(cfg["poll"]),
        "-ctk",
        cfg["kv"],
        "-ctv",
        cfg["kv"],
        "--offline",
        "--fit",
        "off",
        "--no-warmup",
        "--temp",
        "1",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0",
    ]
    if cfg.get("flash", "auto") != "auto":
        cmd += ["--flash-attn", cfg["flash"]]
    cmd += ["--load-mode", "mmap", "--lazy-mode", "on"]
    cmd += ["--device", "Vulkan0" if cfg["gpu_layers"] else "none"]
    if not cfg["repack"]:
        cmd += ["--no-repack"]
    cmd += ["-ot", "per_layer_token_embd=CPU"]
    if cfg.get("cpu_moe") and cfg["gpu_layers"]:
        cmd.append("--cpu-moe")
    cache = cfg.get("expert_cache_mib", 0)
    if cache:
        if not cfg["gpu_layers"] or cache * 1024**2 >= cfg["gpu_budget"]:
            raise ValueError(
                "expert cache requires GPU layers and space inside the GPU allocation budget"
            )
        if "--cpu-moe" not in cmd:
            cmd.append("--cpu-moe")
        cmd += ["--moe-cache-mib", str(cache)]
    d = cfg["draft"]
    strategy = "routecrack2" if kind == "modchip" else "draft-mtp"
    cmd += ["--spec-type", strategy if d else "none"]
    if d:
        cmd += ["--spec-draft-n-max", str(5 if d == "auto" else d)]
    return cmd


def wide_available():
    flags = (read("/proc/cpuinfo") or "").split("\n\n")[0].split()
    return (
        all(
            x in flags
            for x in (
                "avx512f",
                "avx512bw",
                "avx512dq",
                "avx512cd",
                "avx512vl",
                "avx512_vnni",
                "avx512vbmi",
            )
        )
        and (LIB / "avx512/llama-server").is_file()
    )


def executable(exe, cfg):
    exe = Path(exe)
    if cfg["gpu_layers"] and exe.parent == LIB:
        if cfg["engine"] != "avx2":
            raise ValueError("select --engine avx2 for the Vulkan backend")
        vulkan = LIB / "vulkan" / exe.name
        return vulkan if vulkan.is_file() else exe
    if (
        cfg["engine"] == "avx512"
        and exe.parent == LIB
        and exe.name in ("llama-server", "llama-cli")
    ):
        if not wide_available():
            raise ValueError(
                "AVX-512/VNNI backend or required CPU features unavailable"
            )
        exe = LIB / "avx512" / exe.name
    return exe


def check_vulkan_device(line):
    name = line.lower()
    if (
        not name.startswith("vulkan0:")
        or "intel" not in name
        or any(
            token in name
            for token in ("llvmpipe", "lavapipe", "swiftshader", "software")
        )
    ):
        raise RuntimeError(
            f"expected an Intel Vulkan0 device, found {line or 'no Vulkan backend'}"
        )


def spawn(exe, args, cfg, **kwargs):
    exe = executable(exe, cfg)
    env = dict(os.environ)
    for key in (
        # The upstream server offers synthetic acceptance for testing. It must
        # never replace target sampling in an inherited shell environment.
        "LLAMA_ARG_SPEC_SYNTH_LEN",
        "LLAMA_ARG_SPEC_SYNTH_RATES",
        "LLAMA_ARG_SPEC_DRAFT_SAMPLING",
        "PLASMA_INTEL_ONLY",
        "PLASMA_XE_HEADER",
        "PLASMA_XE_WG",
        "PLASMA_TRACE",
    ):
        env.pop(key, None)
    env.pop("PLASMA_DRAFT_VOCAB", None)
    if cfg.get("draft_vocab") and cfg["draft"]:
        env["PLASMA_DRAFT_VOCAB"] = str(cfg["draft_vocab"])
    if cfg.get("trace"):
        env["PLASMA_TRACE"] = "1"
    if cfg.get("dot") == "vnni":
        features = (read("/proc/cpuinfo") or "").split("\n\n")[0].split()
        if not {
            "avx512_vnni",
            "avx512vbmi",
            "avx512bw",
            "avx512dq",
            "f16c",
            "fma",
        }.issubset(features):
            raise ValueError(
                "IQ2 kernels require AVX-512 VBMI, VNNI, BW, DQ, FMA and F16C"
            )
    if cfg.get("verify") == "fused":
        features = (read("/proc/cpuinfo") or "").split("\n\n")[0].split()
        if not all(
            f in features
            for f in ("avx512_vnni", "avx512bw", "avx512dq", "fma", "f16c")
        ):
            raise ValueError(
                "fused verification requires AVX-512 VNNI, BW, DQ, FMA and F16C"
            )
    if cfg["gpu_layers"]:
        env["PLASMA_INTEL_ONLY"] = "1"
        # Query the selected executable. A CPU-only build can otherwise accept
        # -ngl, warn and silently execute the entire benchmark on the CPU.
        listing = subprocess.run(
            [exe, "--list-devices"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=True,
        )
        device = next(
            (
                s.strip()
                for s in listing.stdout.splitlines()
                if s.strip().startswith("Vulkan0:")
            ),
            "",
        )
        check_vulkan_device(device)
        kernel = cfg.get("xe_kernel", "stock")
        if kernel != "stock":
            env["PLASMA_XE_HEADER"] = "1"
            env["PLASMA_XE_WG"] = kernel
    physical, logical = cores()
    mask = (physical if cfg["affinity"] == "physical" else logical)[: cfg["threads"]]
    return subprocess.Popen(
        [
            str(LIB / "plasma-child"),
            str(os.getpid()),
            "taskset",
            "-c",
            ",".join(map(str, mask)),
            str(exe),
            *args,
        ],
        env=dict(
            env,
            PLASMA_VERIFY=cfg.get("verify", "stock"),
            PLASMA_PREFETCH=cfg["prefetch"],
            PLASMA_PREFETCH_DEPTH=str(cfg.get("prefetch_depth", 0)),
            PLASMA_GPU_BUDGET=str(cfg["gpu_budget"]),
            PLASMA_ADAPT_DRAFT="1" if cfg["draft"] == "auto" else "0",
            PLASMA_EXPERTS=cfg["experts"],
            PLASMA_DOT=cfg["dot"],
            PLASMA_ROWS=cfg["rows"],
        ),
        **kwargs,
    )


def local_url(port, path):
    return f"http://127.0.0.1:{port}{path}"


def request(port, path, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    return urllib.request.urlopen(
        urllib.request.Request(
            local_url(port, path), data, headers={"Content-Type": "application/json"}
        ),
        timeout=timeout,
    )


def port_number():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_args(port):
    return [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        "1",
        "--metrics",
        "--alias",
        "qwen4",
        "--jinja",
        "--cache-ram",
        "0",
        "--no-cache-prompt",
    ]


@contextlib.contextmanager
def server(exe, model, cfg, kind, logpath):
    port = port_number()
    with logpath.open("w") as log:
        proc = spawn(
            exe,
            options(model, cfg, kind) + server_args(port),
            cfg,
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 360
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with request(port, "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(
                    f"server failed to load ({proc.poll()}), see {logpath}"
                )
            yield port, proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
