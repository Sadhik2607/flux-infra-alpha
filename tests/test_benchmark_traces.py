"""Verify synthetic timing, constrained duplicates, and variable-shape evidence."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from benchmarks import report, run, workloads


class BurstyTraceTests(unittest.TestCase):
    def trace(self, repeat: int) -> list[dict]:
        return workloads.bursty(148, 2.0, 8, workloads.DEFAULT_TRACE_SHAPES, 4, 4, repeat, 8)

    def test_repeat_control_keeps_arrivals_geometry_and_image_seeds_matched(self) -> None:
        baseline = self.trace(0)
        for repeat in (0, 25, 75):
            result = self.trace(repeat)
            self.assertEqual(result, self.trace(repeat))
            self.assertEqual(
                [
                    (x["at_seconds"], x["burst"], x["width"], x["height"], x["seed"])
                    for x in baseline
                ],
                [(x["at_seconds"], x["burst"], x["width"], x["height"], x["seed"]) for x in result],
            )
            expected = len(result) * repeat // 100
            seen = set()
            for row in result:
                self.assertIs(row["prompt_seen_earlier_in_trace"], row["prompt"] in seen)
                seen.add(row["prompt"])
            self.assertEqual(len(result) - len(seen), expected)
            self.assertEqual(
                Counter((x["width"], x["height"]) for x in result),
                {(512, 512): 8, (768, 512): 8},
            )
            meta = workloads.describe(result, "bursty", 8)
            self.assertEqual(meta["exact_text_repeat_count"], expected)
            self.assertEqual(meta["exact_text_repeat_fraction"], repeat / 100)
            self.assertEqual(meta["mean_offered_requests_per_second"], 2)
            self.assertEqual(meta["burst_count"], 4)

    def test_exact_75_25_mix_with_unchanged_arrivals_and_seeds(self) -> None:
        args = run.cli().parse_args(
            [
                "--backend",
                "stub",
                "--output",
                "/tmp/not-written",
                "--trace",
                "bursty",
                "--rates",
                "1.25",
                "--seconds",
                "32",
                "--repeats",
                "1",
                "--hot-shape-percent",
                "75",
            ]
        )
        _, weighted, weighted_meta = run.make_plan(args)
        self.assertEqual(
            weighted_meta["r00-load00"]["offered_shape_counts"], {"512x512": 30, "768x512": 10}
        )
        args.hot_shape_percent = None
        _, equal, equal_meta = run.make_plan(args)
        self.assertEqual(
            equal_meta["r00-load00"]["offered_shape_counts"], {"512x512": 20, "768x512": 20}
        )
        self.assertNotEqual(
            weighted_meta["r00-load00"]["trace_id"], equal_meta["r00-load00"]["trace_id"]
        )
        self.assertEqual(
            [(r["at_seconds"], r["prompt"], r["seed"]) for r in weighted["r00-load00"]],
            [(r["at_seconds"], r["prompt"], r["seed"]) for r in equal["r00-load00"]],
        )
        args.hot_shape_percent = 75
        args.seconds = 31
        with self.assertRaisesRegex(ValueError, "divisible by 4"):
            run.make_plan(args)

    def test_arrivals_are_ordered_and_clustered_inside_the_fixed_window(self) -> None:
        rows = self.trace(25)
        self.assertEqual(rows[0]["at_seconds"], 0)
        self.assertLess(rows[-1]["at_seconds"], 8)
        inner, outer = [], []
        for first, second in zip(rows, rows[1:]):
            elapsed = second["at_seconds"] - first["at_seconds"]
            self.assertGreater(elapsed, 0)
            (inner if first["burst"] == second["burst"] else outer).append(elapsed)
        self.assertLess(max(inner), min(outer))

    def test_inexact_repeat_request_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible by 4"):
            workloads.bursty(148, 2.0, 7.5, workloads.DEFAULT_TRACE_SHAPES, 4, 4, 25, 8)

    def test_selected_policy_and_treatment_labels_do_not_change_trace(self) -> None:
        argv = [
            "--backend",
            "stub",
            "--output",
            "/tmp/not-written",
            "--trace",
            "bursty",
            "--rates",
            "2",
            "--seconds",
            "8",
            "--repeats",
            "2",
            "--prompt-repeat-percent",
            "25",
        ]
        control = run.cli().parse_args(argv + ["--policies", "sequential", "--label", "cache-off"])
        treatment = run.cli().parse_args(argv + ["--label", "cache-on"])
        off_plan, off_workloads, off_metadata = run.make_plan(control)
        on_plan, on_workloads, on_metadata = run.make_plan(treatment)
        self.assertEqual(off_workloads, on_workloads)
        self.assertEqual(off_metadata, on_metadata)
        self.assertEqual(len(off_plan), 2)
        self.assertEqual(off_plan, [r for r in on_plan if r["policy"] == "sequential"])

    def test_transport_rejects_mislabeled_alternate_shape(self) -> None:
        argv = [
            "--backend",
            "stub",
            "--output",
            "/tmp/not-written",
            "--trace",
            "bursty",
            "--rates",
            "4",
            "--seconds",
            "1",
            "--repeats",
            "1",
            "--policies",
            "sequential",
            "--prompt-repeat-percent",
            "75",
        ]
        args = run.cli().parse_args(argv)
        plan, by_block, traces = run.make_plan(args)
        case = plan[0]
        rows = by_block[case["block"]]
        observed = [
            {
                "sample": row["sample"],
                "target_s": row["at_seconds"],
                "seed": row["seed"],
                "requested_width": row["width"],
                "requested_height": row["height"],
                "requested_steps": row["steps"],
                "prompt_sha256": workloads.prompt_sha256(row["prompt"]),
                "prompt_seen_earlier_in_trace": row["prompt_seen_earlier_in_trace"],
                "burst": row["burst"],
                "success": True,
                "image_width": row["width"],
                "image_height": row["height"],
                "pixel_sha256": "fixture",
                "status": 200,
            }
            for row in rows
        ]
        manifest = {
            "settings": vars(args),
            "backend": "stub",
            "workloads": by_block,
            "traces": traces,
            "trace_config": {"kind": "bursty"},
        }
        result = {
            **case,
            "offered_requests_planned": len(rows),
            "settled_requests": len(rows),
            "successful_images": len(rows),
            "cold": {
                "service_info": {
                    "backend": "stub",
                    "policy": "sequential",
                    "compile": False,
                    "max_batch": 1,
                    "batch_window_ms": args.batch_window_ms,
                    "queue_capacity": args.queue_capacity,
                    "request_timeout_seconds": args.timeout,
                }
            },
        }
        report.validate_manifest(manifest, case, result, observed)
        target = next(row for row in observed if row["requested_width"] == 768)
        target["image_width"] = 512
        with self.assertRaisesRegex(ValueError, "Successful PNG size"):
            report.validate_manifest(manifest, case, result, observed)


class CompilePlanTests(unittest.TestCase):
    def parse(self, *args: str):
        return run.cli().parse_args(["--backend", "cuda", "--output", "/tmp/not-written", *args])

    def test_default_plan_preserves_eager_and_optional_fixed_compiled_cases(self) -> None:
        self.assertEqual(
            run.selected_modes(self.parse()),
            [("sequential", False), ("fixed", False), ("adaptive", False)],
        )
        self.assertEqual(run.selected_modes(self.parse("--compile"))[-1], ("fixed", True))

    def test_all_compiled_only_strategies_replay_the_same_trace(self) -> None:
        treatment_args = [
            "--policies",
            "sequential",
            "--compiled-policy",
            "sequential",
            "--compile",
            "--compiled-only",
            "--trace",
            "bursty",
            "--rates",
            "4",
            "--seconds",
            "1",
            "--repeats",
            "1",
            "--isolate-compile-cache",
        ]
        full = self.parse(*treatment_args, "--compile-strategy", "full")
        hot = self.parse(*treatment_args, "--compile-strategy", "hotshape")
        plan, _, _ = run.make_plan(full)
        dynamic = self.parse(*treatment_args, "--compile-strategy", "dynamic")
        self.assertEqual(run.make_plan(full), run.make_plan(hot))
        self.assertEqual(run.make_plan(full), run.make_plan(dynamic))
        self.assertEqual([(p["policy"], p["compile"]) for p in plan], [("sequential", True)])
        self.assertEqual(plan[0]["name"], "r00-load00-sequential-compile")
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp) / "control"
            target = Path(tmp) / "target"
            control_env, control_cache = run.service_environment(full, plan[0], control, None)
            target_env, target_cache = run.service_environment(hot, plan[0], target, None)
            self.assertEqual(control_env["FLUX_COMPILE_STRATEGY"], "full")
            self.assertEqual(target_env["FLUX_COMPILE_STRATEGY"], "hotshape")
            self.assertNotEqual(
                control_env["TORCHINDUCTOR_CACHE_DIR"], target_env["TORCHINDUCTOR_CACHE_DIR"]
            )
            self.assertEqual(Path(target_env["TRITON_CACHE_DIR"]).parent, target / "compiler-cache")
            self.assertTrue(Path(target_env["TORCHINDUCTOR_CACHE_DIR"]).is_dir())
            self.assertEqual(control_cache, target_cache)
            self.assertEqual(target_cache["local_inductor_mode"], "isolated_per_case")

    def test_compile_controls_require_compile_opt_in(self) -> None:
        for flags in (
            ("--compiled-policy", "sequential"),
            ("--compile-strategy", "hotshape"),
            ("--compiled-only",),
            ("--isolate-compile-cache",),
        ):
            with self.assertRaisesRegex(ValueError, "require --compile"):
                run.selected_modes(self.parse(*flags))


if __name__ == "__main__":
    unittest.main()
