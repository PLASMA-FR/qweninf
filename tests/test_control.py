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

    def test_adaptive(self):
        cfg = runtime.defaults("balanced")
        flags = runtime.options(Path("x"), dict(cfg, draft="auto"))
        self.assertEqual(flags[flags.index("--spec-draft-n-max") + 1], "5")
        self.assertEqual(flags[flags.index("--spec-type") + 1], "draft-mtp")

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
