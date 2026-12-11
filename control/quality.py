"""Paired scoring with identical model files, prompts, sampling and context."""

import json
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path

from runtime import LIB, atomic_json, request, server


def chat(port, text, **kwargs):
    body = dict(
        model="qwen4",
        messages=[dict(role="user", content=text)],
        temperature=0,
        seed=42,
        max_tokens=256,
        chat_template_kwargs={"enable_thinking": False},
        **kwargs,
    )
    with request(port, "/v1/chat/completions", body) as resp:
        return json.load(resp)["choices"][0]["message"]


def probes(port, ctx):
    props = {"city": {"type": "string"}}
    tool = dict(
        type="function",
        function=dict(
            name="weather",
            description="Look up the weather",
            parameters=dict(type="object", properties=props, required=["city"]),
        ),
    )
    # Place the needle after 1/3 of a tokenizer-measured filler passage.
    with request(
        port,
        "/tokenize",
        {"content": " Filed reports list the route, date, and departure time.\n"},
    ) as r:
        width = len(json.load(r)["tokens"])
    lines = max(1, (ctx - 512) // max(1, width))
    filler = " Filed reports list the route, date, and departure time.\n"
    needle = (
        filler * (lines // 3)
        + "\nThe passphrase for this file is cedar-39571.\n"
        + filler * (lines - lines // 3)
    )
    items = []
    for key, text, kwargs in [
        (
            "tool",
            "Get the weather for Paris by calling the available tool.",
            {"tools": [tool]},
        ),
        ("math", "Return only the integer. What is 37 squared minus 31 squared?", {}),
        ("retrieval", needle + "\nReturn the passphrase only.", {}),
        (
            "structured",
            "Return a JSON object with integer key n equal to 17.",
            {"response_format": {"type": "json_object"}},
        ),
    ]:
        msg = chat(port, text, **kwargs)
        content = (msg.get("content") or "").strip()
        try:
            if key == "tool":
                call = msg["tool_calls"][0]["function"]
                ok = call["name"] == "weather" and json.loads(call["arguments"]) == {
                    "city": "Paris"
                }
            elif key == "math":
                ok = content == "408"
            elif key == "retrieval":
                ok = content == "cedar-39571"
            else:
                ok = json.loads(content) == {"n": 17}
        except (KeyError, IndexError, ValueError, TypeError):
            ok = False
        items.append(dict(task=key, correct=ok, response=msg))
    return items


def code_suite(port, task, limit):
    from datasets import load_dataset

    runtime = shutil.which("podman") or shutil.which("docker")
    if not runtime:
        raise RuntimeError(
            "code grading requires a local rootless Podman or Docker runtime"
        )
    info = json.loads(
        subprocess.check_output(
            [
                runtime,
                "info",
                "--format",
                "json"
                if Path(runtime).name == "podman"
                else "{{json .SecurityOptions}}",
            ]
        )
    )
    rootless = (
        info.get("host", {}).get("security", {}).get("rootless")
        if isinstance(info, dict)
        else "name=rootless" in info
    )
    if not rootless:
        raise RuntimeError("the code grader requires a rootless container runtime")
    image = os.environ.get("PLASMA_GRADER_IMAGE", "python:3.12-alpine")
    corpus = {
        "humaneval": (
            "openai/openai_humaneval",
            None,
            "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        ),
        "mbpp": (
            "google-research-datasets/mbpp",
            "full",
            "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        ),
    }
    repo, subset, revision = corpus[task]
    data = load_dataset(repo, subset, split="test", revision=revision)
    rows = []
    for item in data.select(range(min(limit or len(data), len(data)))):
        if task == "humaneval":
            prompt = item["prompt"]
            checks = item["test"] + "\ncheck(" + item["entry_point"] + ")"
        else:
            prompt = item["text"] + "\n" + "\n".join(item["test_list"][:1])
            checks = (
                item.get("test_setup_code", "") + "\n" + "\n".join(item["test_list"])
            )
        msg = chat(
            port,
            "Return the complete Python implementation in one code block.\n" + prompt,
        )
        text = msg.get("content") or ""
        match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
        code = match[1] if match else text
        cmd = [
            runtime,
            "run",
            "--rm",
            "--pull=never",
            "-i",
            "--network=none",
            "--read-only",
            "--memory=256m",
            "--pids-limit=32",
            "--cpus=1",
            "--user=65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            image,
            "timeout",
            "-s",
            "KILL",
            "8",
            "python",
            "-I",
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=code + "\n" + checks,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if proc.returncode in (125, 126, 127):
            raise RuntimeError("isolated code grader failed to start")
        rows.append(dict(id=item["task_id"], correct=proc.returncode == 0))
    return rows


def harness(port, out, limit, tasks, ctx):
    cmd = [
        "lm-eval",
        "run",
        "--model",
        "local-completions",
        "--model_args",
        f"model=qwen4,base_url=http://127.0.0.1:{port}/v1/completions,tokenizer_backend=none,tokenized_requests=False,num_concurrent=1,max_length={ctx}",
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        "1",
        "--seed",
        "42",
        "--log_samples",
        "--output_path",
        str(out),
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    existing = set(out.rglob("results_*.json"))
    subprocess.run(cmd, check=True)
    paths = list(set(out.rglob("results_*.json")) - existing)
    if len(paths) != 1:
        raise RuntimeError("expected one new lm-eval results file")
    data = json.loads(paths[0].read_text())
    results = {**data.get("groups", {}), **data["results"]}
    metrics = {
        "mmlu_pro": "exact_match,custom-extract",
        "mmlu_pro_math": "exact_match,custom-extract",
        "gsm8k": "exact_match,strict-match",
        "minerva_math500": "math_verify,none",
        "ifeval": "prompt_level_strict_acc,none",
    }
    scores = {}
    for task in tasks:
        metric = metrics[task]
        values = results[task]
        if task == "minerva_math500" and metric not in values:
            metric = next(
                k
                for k in values
                if k.startswith(("exact_match,", "math_verify,", "math_equiv,"))
            )
        scores[task] = values[metric]
    return scores


def academic(port, out, limit, selected, ctx):
    tasks = selected or [
        "mmlu_pro",
        "gsm8k",
        "minerva_math500",
        "ifeval",
        "humaneval",
        "mbpp",
    ]
    code = [t for t in tasks if t in ("humaneval", "mbpp")]
    others = [t for t in tasks if t not in code]
    scores = harness(port, out, limit, others, ctx) if others else {}
    atomic_json(out / "academic.json", scores)
    for task in code:
        rows = code_suite(port, task, limit)
        atomic_json(out / (task + ".json"), rows)
        scores[task] = statistics.mean(r["correct"] for r in rows)
        atomic_json(out / "academic.json", scores)
    return scores


def evaluate(args, model, cfg, out):
    if not args.stock or not Path(args.stock).is_file():
        raise ValueError(
            "quality requires --stock pointing to the unmodified llama-server"
        )
    scores = {}
    for kind, exe in [
        ("stock", Path(args.stock).resolve()),
        ("plasma", LIB / "llama-server"),
    ]:
        folder = out / kind
        folder.mkdir(parents=True, exist_ok=True)
        settings = (
            cfg
            if kind == "plasma"
            else {
                **cfg,
                "kv": "f16",
                "draft": 0,
                "draft_vocab": 0,
                "gpu_layers": 0,
                "expert_cache_mib": 0,
                "rows": "stock",
                "dot": "stock",
                "experts": "stock",
                "verify": "stock",
                "flash": "auto",
                "xe_kernel": "stock",
                "prefetch": "upstream",
                "engine": "avx2",
            }
        )
        atomic_json(folder / "configuration.json", settings)
        with server(exe, model, settings, kind, folder / "server.log") as (port, _):
            if args.academic_tasks and args.suite != "academic":
                raise ValueError("--academic-tasks requires --suite academic")
            rows = [] if args.academic_tasks else probes(port, cfg["ctx"])
            atomic_json(folder / "probes.json", rows)
            result = {r["task"]: float(r["correct"]) for r in rows}
            if args.suite == "academic":
                result.update(
                    academic(port, folder, args.limit, args.academic_tasks, cfg["ctx"])
                )
            scores[kind] = result
    means = {k: statistics.mean(v.values()) for k, v in scores.items()}
    ratio = means["plasma"] / means["stock"] if means["stock"] else None
    atomic_json(
        out / "quality.json",
        dict(
            suite=args.suite,
            model=model.name,
            ctx=cfg["ctx"],
            limit=args.limit,
            selected_tasks=args.academic_tasks,
            configuration=cfg,
            scores=scores,
            macro_average=means,
            relative_accuracy=ratio,
        ),
    )
    print(out / "quality.json")
