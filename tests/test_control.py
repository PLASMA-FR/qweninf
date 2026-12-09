import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "control"))
import app
import guard
import hardware
import models
import runtime


class ControlTests(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(guard.parse_limit("16G"), 16_000_000_000)
        self.assertEqual(guard.parse_limit("512MB"), 512_000_000)
        for invalid in ("0", "17G", "-1", "16GiB"):
            with self.assertRaises(ValueError):
                guard.parse_limit(invalid)

    def test_shards(self):
        self.assertEqual(
            hardware.shards(Path("a-00001-of-00002.gguf")),
            [Path("a-00001-of-00002.gguf"), Path("a-00002-of-00002.gguf")],
        )

    def test_lossless_profile_is_independent_of_tuning(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runtime, "CONFIG", Path(tmp)),
        ):
            runtime.atomic_json(
                Path(tmp) / "profiles/lossless.json", {"draft": 4, "kv": "q4_0"}
            )
            cfg = runtime.load_profile("lossless", Path("unloaded-model"))
            self.assertEqual(
                (cfg["draft"], cfg["kv"], cfg["experts"]), (0, "f16", "stock")
            )

    def test_engine_utilization(self):
        from bench import gpu_engine_utilization

        a = {
            "monotonic_ns": 10000,
            "drm_clients": {"dev/1": {"drm-engine-render": "200 ns"}},
        }
        b = {
            "monotonic_ns": 11000,
            "drm_clients": {
                "dev/1": {
                    "drm-engine-render": "1200 ns",
                    "drm-engine-capacity-render": "2",
                }
            },
        }
        self.assertEqual(gpu_engine_utilization(a, b), {"dev/1/render": 50.0})

    def test_adaptive(self):
        cfg = runtime.defaults("balanced")
        flags = runtime.options(Path("x"), dict(cfg, draft="auto"))
        self.assertEqual(flags[flags.index("--spec-draft-n-max") + 1], "5")
        self.assertEqual(flags[flags.index("--spec-type") + 1], "draft-mtp")

    def test_expert_cache_budget(self):
        cfg = runtime.defaults("balanced")
        with self.assertRaises(ValueError):
            runtime.options(Path("x"), dict(cfg, expert_cache_mib=64))
        with (
            patch.object(runtime.Path, "glob", return_value=[Path("intel")]),
            patch.object(runtime, "read", return_value="0x8086"),
        ):
            settings = dict(cfg, gpu_layers=4, expert_cache_mib=64)
            self.assertIn("--cpu-moe", runtime.options(Path("x"), settings))
            with self.assertRaises(ValueError):
                runtime.options(Path("x"), dict(settings, gpu_budget=64 * 1024**2))

    def test_localhost(self):
        flags = runtime.server_args(8080)
        self.assertEqual(flags[flags.index("--host") + 1], "127.0.0.1")
        self.assertIn("--no-cache-prompt", flags)

    def test_manifest(self):
        for quant, files in models.CATALOG["quants"].items():
            self.assertEqual(len(files), 2)
            for file in files:
                self.assertRegex(file["sha256"], "^[a-f0-9]{64}$")
                self.assertTrue(file["path"].startswith(quant + "/"))

    def test_atomic_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            runtime.atomic_json(path, {"ctx": 8192})
            runtime.atomic_json(path, {"ctx": 4096})
            self.assertEqual(json.loads(path.read_text()), {"ctx": 4096})

    def test_no_model_substitution(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(models, "ROOT", Path(tmp)),
        ):
            with self.assertRaises(ValueError):
                models.resolve("qwen4")
            bad = Path(tmp) / "bad.gguf"
            bad.write_bytes(b"bad magic")
            with self.assertRaises(ValueError):
                models.resolve(bad)

    def test_residency(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.gguf"
            path.write_bytes(b"x" * 8192)
            self.assertIn(hardware.residency([path]), (0, 4096, 8192))

    def test_extended_tuner_gates_compressed_kv(self):
        import extended
        import subprocess

        args = app.parser().parse_args(
            "autotune --extended --tasks math --repeats 1".split()
        )
        baseline = runtime.defaults("balanced")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def mocked(cmd, **kwargs):
                if cmd[2] == "benchmark":
                    folder = Path(cmd[cmd.index("--output") + 1])
                    kv = cmd[cmd.index("--kv") + 1]
                    row = {
                        "tg_tps": 10 if kv == "f16" else 20,
                        "output_sha256": "x",
                        "package_w": None,
                    }
                    runtime.atomic_json(
                        folder / "results.json", {"cases": [{"trials": [row]}]}
                    )
                if cmd[2] == "quality":
                    folder = Path(cmd[cmd.index("--output") + 1])
                    runtime.atomic_json(
                        folder / "quality.json", {"relative_accuracy": 0.75}
                    )
                return subprocess.CompletedProcess(cmd, 0)

            with (
                patch.object(extended, "load_profile", return_value=baseline),
                patch.object(extended, "inventory", return_value={"gpu": []}),
                patch.object(extended.subprocess, "run", side_effect=mocked),
                patch.object(extended, "CONFIG", root / "cfg"),
            ):
                extended.extended_tune(
                    args, root / "model", ["autotune", "--extended"], root
                )
            trials = json.loads((root / "placements.json").read_text())
            self.assertEqual(sum(t.get("relative_accuracy") == 0.75 for t in trials), 2)
            self.assertFalse((root / "cfg").exists())

    def test_frontier(self):
        from campaign import frontier

        strong = {"tps": 11, "accuracy": 0.8, "peak_pss": 90}
        weak = {"tps": 9, "accuracy": 0.8, "peak_pss": 95}
        small = {"tps": 5, "accuracy": 0.72, "peak_pss": 40}
        self.assertEqual(frontier([strong, weak, small]), [strong, small])

    def test_context_admission(self):
        import bench

        with self.assertRaises(ValueError):
            bench.run_case(None, None, {"ctx": 2048}, "plasma", None, [], 512, 1, 1700)

    def test_installer_cli_examples(self):
        for args in [
            "chat --model qwen4 --profile turbo --ram-limit 16G",
            "serve --model qwen4 --port 8080",
            "autotune --model qwen4",
            "benchmark --all",
        ]:
            app.parser().parse_args(args.split())
