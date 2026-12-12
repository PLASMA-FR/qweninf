import hashlib
import io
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

    def test_target_sampling_is_real(self):
        cfg = runtime.defaults("balanced")
        with (
            patch.dict(
                runtime.os.environ,
                {
                    "LLAMA_ARG_SPEC_SYNTH_LEN": "5",
                    "LLAMA_ARG_SPEC_SYNTH_RATES": "1,1,1",
                },
            ),
            patch.object(runtime.subprocess, "Popen") as run,
        ):
            runtime.spawn(runtime.LIB / "llama-server", [], cfg)
            env = run.call_args.kwargs["env"]
            self.assertNotIn("LLAMA_ARG_SPEC_SYNTH_LEN", env)
            self.assertNotIn("LLAMA_ARG_SPEC_SYNTH_RATES", env)

    def test_reject_software_vulkan(self):
        runtime.check_vulkan_device("Vulkan0: Intel(R) Xe Graphics (TGL GT2)")
        for name in [
            "",
            "Vulkan0: llvmpipe (LLVM)",
            "Vulkan1: Intel Xe",
            "Vulkan0: Intel software",
        ]:
            with self.assertRaises(RuntimeError):
                runtime.check_vulkan_device(name)

    def test_trace_skips_prefill_and_partial_graphs(self):
        from decode_trace import parse_trace

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            log.write_text(
                "PLASMA_TRACE 3 expert 120 85 70 100\n"
                "PLASMA_TRACE 3 other 100 2 0 0\n"
                "PLASMA_TRACE 3 expert 120 85 70 100\n"
                "PLASMA_TRACE 3 router 40 1 40 121\n"
                "PLASMA_TRACE 3 other 100 2 0 0\n"
                "PLASMA_TRACE 3 head 1 15 1000 3000\n"
                "PLASMA_TRACE 3 expert 120 85 70 100\n"
                "PLASMA_TRACE 3 router 40 1 40 120\n"
            )
            graphs = parse_trace(log)
            self.assertEqual(graphs["target_3"]["graphs"], 1)
            self.assertEqual(
                graphs["target_3"]["mean_per_graph"]["expert"]["matrix_bytes"], 70
            )

    def test_pooled_metrics_exclude_prefill_and_drafts(self):
        from bench import aggregate

        rows = [
            dict(
                generated=n,
                tg_tps=tps,
                repeat=i,
                prompt_tps=5000,
                ttft_s=100,
                rss_peak=201,
                pss_peak=199,
                draft_n=20,
                draft_accepted=10,
                read_bytes=0,
                major_faults=1,
            )
            for i, (n, tps) in enumerate([(21, 10), (81, 20)])
        ]
        metrics = aggregate(rows)
        self.assertEqual(metrics["timed_tokens"], 100)
        self.assertAlmostEqual(metrics["generation_tps"], 100 / 6)
        self.assertEqual(metrics["repeat_tps"], [10, 20])
        self.assertEqual(metrics["acceptance"], 0.5)
        rows[0]["draft_accepted"] = 200
        with self.assertRaises(ValueError):
            aggregate(rows)

    def test_mtp_needs_opt_in_even_on_a_short_hash_match(self):
        import tune

        args = app.parser().parse_args("autotune --tasks math --repeats 1".split())
        cfg = runtime.defaults("balanced")

        def trial(exe, model, config, *args):
            return {
                "config": config,
                "trials": [
                    {"tg_tps": 30 if config["draft"] else 10, "output_sha256": "abc"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(tune, "CONFIG", root),
                patch.object(tune, "profile_key", return_value="id"),
                patch.object(tune, "profile_hardware", return_value={}),
                patch.object(
                    tune, "kernel_sweep", return_value=([{"dot": "vnni"}], {})
                ),
                patch.object(tune, "run_case", side_effect=trial),
                patch.object(tune, "report"),
            ):
                tune.optimize(args, root / "m", cfg, root)
            saved = json.loads((root / "tuning/id/balanced.json").read_text())
            self.assertEqual(saved["draft"], 0)

    def test_comparison_requires_matched_workloads(self):
        import comparison
        from copy import deepcopy

        row = dict(
            task="math",
            repeat=0,
            prompt_sha256="prompt",
            prompt_n=16,
            generated=21,
            requested_tokens=21,
            seed=42,
            tg_tps=10,
            rss_peak=201,
            pss_peak=199,
            draft_n=20,
            draft_accepted=10,
            read_bytes=0,
            major_faults=1,
            output_sha256="x",
        )
        before = dict(
            hardware={"cpu": "test"},
            cases=[
                dict(
                    config={"ctx": 8192, "kv": "f16"},
                    model="qwen4",
                    backend="plasma",
                    binary_sha256="binary",
                    trials=[row],
                    sampler={},
                    cold_advice=False,
                )
            ],
        )
        after = deepcopy(before)
        changed = after["cases"][0]["trials"][0]
        changed.update(tg_tps=15, output_sha256="y")
        pair = comparison.compare(before, after)["pairs"][0]
        self.assertEqual(pair["pooled"]["change_percent"], 50)
        self.assertEqual(len(pair["output_mismatches"]), 1)
        changed["prompt_sha256"] = "different"
        with self.assertRaises(ValueError):
            comparison.compare(before, after)

    def test_installer_cli_examples(self):
        for args in [
            "chat --model qwen4 --profile turbo --ram-limit 16G",
            "serve --model qwen4 --port 8080",
            "autotune --model qwen4",
            "benchmark --all",
        ]:
            app.parser().parse_args(args.split())


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.dest = self.folder / "weights.gguf"
        self.entry = {
            "path": self.dest.name,
            "bytes": 10,
            "sha256": hashlib.sha256(b"0123456789").hexdigest(),
        }
        self.log = io.StringIO()
        for p in (
            patch.object(models, "CHUNK", 4),
            patch.object(sys, "stderr", self.log),
        ):
            p.start()
            self.addCleanup(p.stop)

    @staticmethod
    def reply(data, start, end):
        r = io.BytesIO(data)
        r.headers = {"Content-Range": f"bytes {start}-{end}/10"}
        return r

    def test_resume_noncontiguous_chunks_and_check_stdout(self):
        self.dest.with_suffix(".partial").write_bytes(b"0123....89")
        self.dest.with_suffix(".ranges").write_text("8\n0\n")
        out = io.StringIO()
        with (
            patch.object(sys, "stdout", out),
            patch.object(
                models.urllib.request, "urlopen", return_value=self.reply(b"4567", 4, 7)
            ) as get,
        ):
            self.assertEqual(models.fetch(self.entry, self.folder), self.dest)
            self.assertEqual(get.call_count, 1)
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=4-7")
            models.fetch(self.entry, self.folder)
            self.assertEqual(get.call_count, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.dest.read_bytes(), b"0123456789")
        self.assertFalse(self.dest.with_suffix(".ranges").exists())
        self.assertIn("Resuming with 2/3", self.log.getvalue())
        self.assertIn("60.0%", self.log.getvalue())
        self.assertIn("SHA-256 100.0%", self.log.getvalue())

    def test_bad_response_reports_retries_and_keeps_partial(self):
        self.dest.with_suffix(".partial").write_bytes(b"01234567..")
        self.dest.with_suffix(".ranges").write_text("0\n4\n")

        def wrong_range(*args, **kwargs):
            return self.reply(b"0123", 0, 3)

        with (
            patch.object(
                models.urllib.request, "urlopen", side_effect=wrong_range
            ) as get,
            self.assertRaisesRegex(OSError, "incorrect HTTP byte range"),
        ):
            models.fetch(self.entry, self.folder)
        self.assertEqual(get.call_count, 4)
        self.assertIn("Retry 3/3", self.log.getvalue())
        self.assertIn("resume saved chunks", self.log.getvalue())
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.dest.with_suffix(".ranges").read_text(), "0\n4\n")
        self.assertTrue(self.dest.with_suffix(".partial").exists())

    def test_corrupt_file_is_never_published(self):
        self.dest.with_suffix(".partial").write_bytes(b"012345678X")
        self.dest.with_suffix(".ranges").write_text("0\n4\n8\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            models.fetch(self.entry, self.folder)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.dest.with_suffix(".ranges").exists())

    def test_idle_connection_has_a_heartbeat(self):
        with patch.object(models.time, "monotonic", side_effect=[10, 10, 41, 72]):
            meter = models.Progress("Download", 100)
            meter.update(0)
            meter.update(40)
        self.assertIn("waiting for data 31s", self.log.getvalue())
        self.assertIn("40.0%", self.log.getvalue())
