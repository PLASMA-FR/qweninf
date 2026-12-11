import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from bench import gpu_engine_utilization, report, run_case, telemetry
from guard import guarded, parse_limit
from hardware import profile_hardware
from models import CATALOG, download, resolve
from runtime import (
    CONFIG,
    LIB,
    PROMPTS,
    atomic_json,
    load_profile,
    options,
    request,
    server,
    server_args,
    spawn,
)
from tune import kernel_sweep, optimize


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def parser():
    p = argparse.ArgumentParser(prog="plasma")
    subs = p.add_subparsers(dest="cmd", required=True)
    compare = subs.add_parser("compare")
    for field in ("before", "after", "output"):
        compare.add_argument("--" + field, type=Path, required=True)
    ins = subs.add_parser("inspect")
    ins.add_argument("--model", default="qwen4")
    h = subs.add_parser("hardware")
    h.add_argument("--model", help="also measure direct storage reads at this model")
    subs.add_parser("kernels")
    f = subs.add_parser("download")
    f.add_argument("--quant", choices=list(CATALOG["quants"]), default="UD-IQ2_XXS")
    subs.add_parser("models")
    m = subs.add_parser("monitor")
    m.add_argument("--pid", type=positive, required=True)
    suite = subs.add_parser("campaign")
    suite.add_argument("--quants", choices=list(CATALOG["quants"]), nargs="+")
    suite.add_argument(
        "--reference-quant", choices=list(CATALOG["quants"]), required=True
    )
    suite.add_argument("--download", action="store_true")
    suite.add_argument("--stock", type=Path, required=True)
    suite.add_argument("--modchip", type=Path, required=True)
    suite.add_argument("--suite", choices=("academic", "probes"), default="academic")
    suite.add_argument(
        "--minimum-seconds",
        type=positive,
        default=1200,
        help="decode time for speed finalist confirmation",
    )
    suite.add_argument("--tokens", type=positive, default=256)
    suite.add_argument("--repeats", type=positive, default=3)
    suite.add_argument("--output", type=Path, required=True)
    for name in ("serve", "chat", "benchmark", "autotune", "quality"):
        c = subs.add_parser(name)
        c.add_argument("--model", default="qwen4")
        c.add_argument("--profile", default="balanced")
        c.add_argument("--ram-limit", type=parse_limit, default=16_000_000_000)
        c.add_argument("--ctx", type=positive)
        c.add_argument("--batch", type=positive)
        c.add_argument("--ubatch", type=positive)
        c.add_argument("--kv", choices=("f16", "q8_0", "q4_0"))
        c.add_argument("--affinity", choices=("physical", "logical"))
        c.add_argument("--rows", choices=("stock", "avx2", "avx512"))
        c.add_argument("--dot", choices=("stock", "vnni"))
        c.add_argument("--experts", choices=("stock", "direct"))
        c.add_argument("--prefetch", choices=("upstream", "recent", "off"))
        c.add_argument(
            "--prefetch-depth",
            type=int,
            choices=(0, 1, 4, 16, 64, 256),
            help="maximum merged n-gram SSD hints per call (0 for unlimited)",
        )
        c.add_argument(
            "--expert-cache-mib",
            type=int,
            choices=(0, 64, 128, 256, 512),
            help="GPU cache for host-resident experts",
        )
        c.add_argument(
            "--draft-vocab",
            type=int,
            choices=(0, 32768, 65536, 131072),
            help="CPU MTP proposal vocabulary prefix (0 for full vocabulary)",
        )
        c.add_argument("--verify", choices=("stock", "fused"))
        c.add_argument("--xe-kernel", choices=("stock", "packed", "subgroup", "large"))
        c.add_argument("--flash", choices=("auto", "on", "off"))
        c.add_argument("--engine", choices=("avx2", "avx512"))
        c.add_argument("--threads", type=positive)
        c.add_argument("--gpu-layers", type=int, choices=range(43), metavar="0..42")
        c.add_argument("--cpu-moe", action=argparse.BooleanOptionalAction, default=None)
        c.add_argument("--gpu-budget", type=parse_limit)
        c.add_argument(
            "--draft",
            type=lambda x: "auto" if x == "auto" else int(x),
            choices=[0, 1, 2, 3, 4, 5, "auto"],
        )
        c.add_argument("--reasoning", choices=("auto", "on", "off"), default="auto")
        if name == "serve":
            c.add_argument("--port", type=positive, default=8080)
            c.add_argument("--sessions", type=Path)
        if name == "chat":
            c.add_argument(
                "--session", type=Path, help="save and resume local message history"
            )
            c.add_argument("--prompt")
        if name in ("benchmark", "autotune", "quality"):
            c.add_argument("--output", type=Path)
            c.add_argument("--stock", type=Path, default=os.environ.get("PLASMA_STOCK"))
        if name in ("benchmark", "autotune"):
            c.add_argument("--tokens", type=positive, default=256)
            c.add_argument("--tasks", choices=PROMPTS, nargs="+", default=list(PROMPTS))
            c.add_argument("--repeats", type=positive, default=3)
            c.add_argument("--prompt-tokens", type=int, default=0)
        if name == "autotune":
            c.add_argument(
                "--extended",
                action="store_true",
                help="include separately scoped context, KV precision and GPU trials",
            )
        if name == "benchmark":
            c.add_argument(
                "--trace",
                action="store_true",
                default=None,
                help="record CPU phase timing and routed matrix bytes",
            )
            c.add_argument("--all", action="store_true")
            c.add_argument(
                "--minimum-seconds",
                type=positive,
                default=0,
                help="minimum pooled decode seconds excluding prefill and TTFT",
            )
            c.add_argument("--contexts", type=positive, nargs="+")
            c.add_argument(
                "--backend",
                choices=("stock", "plasma", "modchip", "unsloth"),
                default="plasma",
            )
            c.add_argument(
                "--modchip", type=Path, default=os.environ.get("PLASMA_MODCHIP")
            )
            c.add_argument("--cold", action="store_true")
        if name == "quality":
            c.add_argument(
                "--academic-tasks",
                nargs="+",
                choices=(
                    "mmlu_pro",
                    "mmlu_pro_math",
                    "gsm8k",
                    "minerva_math500",
                    "ifeval",
                    "humaneval",
                    "mbpp",
                ),
                help="run just these academic tasks, omitting local probes",
            )
            c.add_argument("--suite", choices=("probes", "academic"), default="probes")
            c.add_argument("--limit", type=positive)
    return p


def session_chat(model, cfg, args, out):
    history = (
        json.loads(args.session.read_text())
        if args.session and args.session.exists()
        else []
    )
    with server(LIB / "llama-server", model, cfg, "plasma", out) as (port, _):
        while True:
            try:
                msg = args.prompt if args.prompt is not None else input("> ")
            except EOFError:
                break
            if not msg:
                break
            messages = history + [{"role": "user", "content": msg}]
            body = dict(model="qwen4", messages=messages, stream=True)
            if args.reasoning != "auto":
                body["chat_template_kwargs"] = {
                    "enable_thinking": args.reasoning == "on"
                }
            content, thinking = [], []
            with request(port, "/v1/chat/completions", body) as r:
                for line in r:
                    if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                        continue
                    delta = json.loads(line[6:])["choices"][0]["delta"]
                    for key, bucket in (
                        ("reasoning_content", thinking),
                        ("content", content),
                    ):
                        if chunk := delta.get(key):
                            bucket.append(chunk)
                            print(chunk, end="", flush=True)
            print()
            reply = dict(role="assistant", content="".join(content))
            if thinking:
                reply["reasoning_content"] = "".join(thinking)
            history = messages + [reply]
            if args.session:
                atomic_json(args.session, history)
            if args.prompt is not None:
                break


def run(args, model, cfg):
    if args.cmd == "serve":
        extra = ["--reasoning", args.reasoning]
        if args.sessions:
            args.sessions.mkdir(parents=True, exist_ok=True)
            extra += ["--slot-save-path", str(args.sessions)]
        return foreground(
            spawn(
                LIB / "llama-server",
                options(model, cfg) + server_args(args.port) + extra,
                cfg,
            )
        )
    if args.cmd == "chat":
        if args.session or args.prompt is not None:
            import tempfile

            with tempfile.TemporaryDirectory(prefix="plasma-chat-") as d:
                session_chat(model, cfg, args, Path(d) / "server.log")
            return
        return foreground(
            spawn(
                LIB / "llama-cli",
                options(model, cfg) + ["--reasoning", args.reasoning],
                cfg,
            )
        )
    out = args.output or Path("plasma-runs") / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "quality":
        from quality import evaluate

        return evaluate(args, model, cfg, out)
    if args.tokens < 2 or args.prompt_tokens < 0:
        raise ValueError("need at least two tokens and a nonnegative prompt length")
    if args.cmd == "autotune":
        return optimize(args, model, cfg, out)
    kinds = ["stock", "modchip", "unsloth", "plasma"] if args.all else [args.backend]
    contexts = args.contexts or (
        [2048, 4096, 8192, 16384, 32768] if args.all else [cfg["ctx"]]
    )
    cases = []
    for ctx in contexts:
        for kind in kinds:
            exe = {
                "plasma": LIB / "llama-server",
                "stock": args.stock,
                "unsloth": args.stock,
                "modchip": args.modchip,
            }[kind]
            current = dict(cfg, ctx=ctx)
            if kind != "plasma":
                current.update(
                    rows="stock",
                    dot="stock",
                    experts="stock",
                    verify="stock",
                    draft_vocab=0,
                    trace=False,
                    xe_kernel="stock",
                    cpu_moe=False,
                    expert_cache_mib=0,
                    prefetch="upstream",
                    engine="avx2",
                    gpu_layers=0,
                )
                if args.draft is None:
                    current["draft"] = 0
            if kind in ("modchip", "unsloth") and args.draft is None:
                current["draft"] = 2
            if not exe or not Path(exe).is_file():
                cases.append(
                    dict(
                        backend=kind,
                        config=current,
                        trials=[],
                        error="requested comparator binary unavailable",
                    )
                )
                continue
            cases.append(
                run_case(
                    Path(exe).resolve(),
                    model,
                    current,
                    kind,
                    out / f"{kind}-{ctx}",
                    args.tasks,
                    args.tokens,
                    args.repeats,
                    args.prompt_tokens,
                    args.cold or args.all,
                    args.minimum_seconds,
                )
            )
            report(out, cases)
    report(out, cases)
    print(out / "results.md")
    return int(any(c.get("error") for c in cases))


def foreground(proc):
    try:
        return proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def prepare_comparators(args):
    if args.cmd not in ("benchmark", "quality"):
        return
    kinds = (
        ["stock"]
        if args.cmd == "quality"
        else (
            ["stock", "modchip"]
            if args.all
            else ["stock" if args.backend == "unsloth" else args.backend]
        )
    )
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "plasma/comparators"
    )
    flags = Path("/proc/cpuinfo").read_text().split("\n\n")[0].split()
    wide = "avx512_vnni" in flags and "avx512vbmi" in flags
    variant = "avx512" if wide else "avx2"
    for kind in kinds:
        if kind == "plasma" or getattr(args, kind) is not None:
            continue
        if kind == "stock":
            path = LIB / "stock/llama-server"
            if not path.is_file():
                path = cache / "stock-build/bin/llama-server"
        else:
            path = (
                cache
                / "modchip-4.1.0"
                / ("llama-server-modchip-linux-x86_64-" + variant)
            )
        if not path.is_file():
            subprocess.run([LIB / "build-comparators.sh", cache, kind], check=True)
        setattr(args, kind, path)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.cmd == "compare":
        from comparison import write_report

        return write_report(args)
    if args.cmd == "campaign":
        from campaign import campaign

        return campaign(args)
    if args.cmd == "models":
        for q, files in CATALOG["quants"].items():
            print(q, *(f"{e['bytes'] / 1e9:.2f} GB" for e in files))
        return
    if args.cmd == "inspect":
        from gguf_meta import inspect_file
        from hardware import shards

        print(
            json.dumps([inspect_file(s) for s in shards(resolve(args.model))], indent=2)
        )
        return
    if args.cmd == "download":
        print(download(args.quant))
        return
    if args.cmd == "hardware":
        info = profile_hardware(
            LIB / "plasma-bandwidth", resolve(args.model) if args.model else None
        )
        print(json.dumps(info, indent=2))
        return
    if args.cmd == "kernels":
        print(json.dumps(kernel_sweep(), indent=2))
        return
    if args.cmd == "monitor":
        previous = None
        while Path(f"/proc/{args.pid}").exists():
            current = telemetry(args.pid)
            if previous:
                current["drm_engine_utilization_pct"] = gpu_engine_utilization(
                    previous, current
                )
                if "cpu_ticks" in previous and "cpu_ticks" in current:
                    elapsed = (current["monotonic_ns"] - previous["monotonic_ns"]) / 1e9
                    current["cpu_core_equivalents"] = (
                        (current["cpu_ticks"] - previous["cpu_ticks"])
                        / os.sysconf("SC_CLK_TCK")
                        / elapsed
                    )
            previous = current
            print(json.dumps(current), flush=True)
            time.sleep(1)
        return
    selected_cfg = {}
    if args.model == "qwen4" and (CONFIG / "selection.json").exists():
        from runtime import profile_key

        selected = json.loads((CONFIG / "selection.json").read_text()).get(
            args.profile, {}
        )
        if (
            selected
            and Path(selected["path"]).exists()
            and profile_key(Path(selected["path"])) == selected["machine_model_key"]
        ):
            args.model = selected["path"]
            selected_cfg = selected.get("configuration", {})
    model = resolve(args.model)
    if args.cmd == "autotune" and args.profile == "lossless":
        raise ValueError(
            "the lossless profile has fixed reference numerical settings; select a performance profile for tuning"
        )
    if args.cmd == "autotune" and args.extended:
        from extended import extended_tune

        return extended_tune(
            args,
            model,
            sys.argv[1:] if argv is None else argv,
            args.output or Path("plasma-runs") / time.strftime("%Y%m%d-%H%M%S"),
        )
    prepare_comparators(args)
    cfg = load_profile(args.profile, model)
    if args.cmd != "autotune":
        cfg.update(selected_cfg)
    for key in (
        "ctx",
        "threads",
        "draft",
        "gpu_layers",
        "gpu_budget",
        "cpu_moe",
        "engine",
        "batch",
        "ubatch",
        "kv",
        "affinity",
        "rows",
        "dot",
        "experts",
        "verify",
        "draft_vocab",
        "trace",
        "xe_kernel",
        "flash",
        "prefetch",
        "prefetch_depth",
        "expert_cache_mib",
    ):
        if (v := getattr(args, key, None)) is not None:
            cfg[key] = v
    if args.profile == "lossless":
        required = {
            "draft": 0,
            "kv": "f16",
            "engine": "avx2",
            "gpu_layers": 0,
            "rows": "stock",
            "dot": "stock",
            "experts": "stock",
            "verify": "stock",
            "flash": "auto",
            "expert_cache_mib": 0,
        }
        if any(cfg[k] != v for k, v in required.items()):
            raise ValueError(
                "lossless requires CPU reference kernels, f16 KV and disabled drafting"
            )
    if cfg["draft_vocab"] and (cfg["gpu_layers"] or not cfg["draft"] or cfg["repack"]):
        raise ValueError("--draft-vocab requires CPU MTP without repacking")
    if cfg["xe_kernel"] != "stock" and not cfg["gpu_layers"]:
        raise ValueError("--xe-kernel requires --gpu-layers")
    if cfg["trace"] and cfg["gpu_layers"]:
        raise ValueError("--trace requires CPU placement")
    # Leave headroom for each non-imported Vulkan buffer outside the CPU boundary.
    cpu_budget = args.ram_limit - (cfg["gpu_budget"] if cfg["gpu_layers"] else 0)
    if cpu_budget <= 0:
        raise ValueError("GPU reservation leaves no CPU memory")
    return guarded(cpu_budget, [model], lambda: run(args, model, cfg))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.CalledProcessError,
    ) as e:
        sys.exit(f"plasma: {e}")
