"""CPU-only verification of benchmark methodology and reporting."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import httpx
from PIL import Image

from benchmarks import report, run


def png(width: int, height: int, uniform: bool = False) -> bytes:
    image = Image.new("RGB", (width, height), "orange")
    if not uniform:
        image.putpixel((0, 0), (0, 0, 0))
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


class WorkloadTest(unittest.TestCase):
    def test_deterministic_open_loop_arrivals(self) -> None:
        one = run.make_workload(17, 2.5, 2, 512, 512, 4)
        self.assertEqual(one, run.make_workload(17, 2.5, 2, 512, 512, 4))
        self.assertEqual([job["at_seconds"] for job in one], [0, 0.4, 0.8, 1.2, 1.6])
        self.assertNotEqual(one[0]["seed"], run.make_workload(18, 2.5, 2, 512, 512, 4)[0]["seed"])

    def test_invalid_png_does_not_count(self) -> None:
        saved = png(32, 48)
        with self.assertRaises(ValueError):
            run.decoded_png(saved, 32, 32)
        with self.assertRaises(ValueError):
            run.decoded_png(png(32, 32, uniform=True), 32, 32)
        self.assertEqual(
            run.decoded_png(saved, 32, 48)["png_sha256"], hashlib.sha256(saved).hexdigest()
        )

    def test_non_success_and_valid_image_timing(self) -> None:
        job = run.make_workload(17, 1, 1, 32, 32, 4)[0]

        async def check(path: Path, status: int) -> dict:
            payload = png(32, 32)
            transport = httpx.MockTransport(
                lambda _: httpx.Response(
                    status,
                    content=payload,
                    headers={"Content-Type": "image/png", "X-Retry-Count": "1", "X-Queue-Ms": "9"},
                )
            )
            async with httpx.AsyncClient(base_url="http://127.0.0.1", transport=transport) as c:
                return await run.request(c, job, run.time.monotonic(), 0, path)

        with tempfile.TemporaryDirectory() as path:
            ok = asyncio.run(check(Path(path), 200))
            rejected = asyncio.run(check(Path(path), 429))
        self.assertTrue(ok["success"])
        self.assertEqual(ok["queue_ms"], 9)
        self.assertFalse(rejected["success"])
        self.assertEqual(rejected["failure"], "http_429")


class ReportTest(unittest.TestCase):
    def make_data(self, workdir: Path, cuda: bool = False) -> Path:
        jobs = run.make_workload(5, 2, 1, 32, 32, 4)
        digest = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
        by_case = []
        backend = "cuda" if cuda else "stub"
        for mode in ("sequential", "adaptive"):
            name = f"test-{mode}"
            config = {
                "name": name,
                "block": "test",
                "rate": 2,
                "policy": mode,
                "compile": False,
                "repetition": 0,
                "workload_sha256": digest,
            }
            by_case.append(config)
            dest = workdir / config["name"]
            dest.mkdir()
            ready = {
                "backend": backend,
                "model_id": "test",
                "model_revision": "pinned",
                "actually_loaded_model": cuda,
                "device": "cuda:0" if cuda else "cpu",
                "dtype": "bfloat16" if cuda else None,
                "policy": mode,
                "compile": False,
                "max_batch": 2,
                "batch_window_ms": 10,
                "queue_capacity": 32,
                "request_timeout_seconds": 60,
            }
            run.dump(
                dest / "run.json",
                {
                    **config,
                    "schema": 1,
                    "cold": {"service_info": ready},
                    "status": "completed",
                    "offered_requests_planned": 2,
                    "settled_requests": 2,
                    "successful_images": 1,
                    "steady_seconds": 2,
                    "allocated_seconds": 4,
                    "estimated_usd": 0.001 if cuda else None,
                },
            )
            rows = [
                {
                    "sample": j["sample"],
                    "target_s": j["at_seconds"],
                    "seed": j["seed"],
                    "success": j["sample"] == 0,
                    "status": 200 if j["sample"] == 0 else 429,
                    "latency_ms": 21,
                    "pixel_sha256": "test" if j["sample"] == 0 else None,
                }
                for j in jobs
            ]
            (dest / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        run.dump(
            workdir / "experiment.json",
            {
                "plan": by_case,
                "backend": backend,
                "schema": 1,
                "gpu": None,
                "software": {},
                "source_sha256": "source",
                "settings": {
                    "max_batch": 2,
                    "batch_window_ms": 10,
                    "queue_capacity": 32,
                    "timeout": 60,
                },
                "workloads": {"test": jobs},
            },
        )
        return workdir

    def test_pooled_denomination_nearest_rank_and_missing_gpu(self) -> None:
        self.assertEqual(report.percentile(list(range(1, 101)), 0.99), 99)
        with tempfile.TemporaryDirectory() as root:
            data = report.assembled(self.make_data(Path(root)))
        row = data["pooled"][0]
        self.assertEqual(row["failure_rate"], 0.5)
        self.assertEqual(row["images_per_second_steady"], 0.5)
        self.assertEqual(row["success_latency_ms"]["p99"], 21)
        self.assertIsNone(row["gpu_util_sample_mean_percent"])
        self.assertIsNone(row["estimated_usd_per_success"])
        self.assertIn("not a FLUX benchmark", report.markdown(data))

    def test_billed_replaces_no_estimate_and_requires_full_attribution(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            workdir = self.make_data(Path(root), cuda=True)
            data = report.assembled(
                workdir,
                {
                    "currency": "USD",
                    "basis": "synthetic test fixture",
                    "charges": {"test-adaptive": 0.003},
                },
            )
        a, b = data["pooled"]
        self.assertEqual(a["actual_billed_usd_per_success"], 0.003)
        self.assertEqual(a["estimated_usd_per_success"], 0.001)
        self.assertIsNone(b["actual_billed_usd_per_success"])

    def test_model_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            workdir = self.make_data(Path(root))
            path = workdir / "test-adaptive/run.json"
            data = json.loads(path.read_text())
            data["cold"]["service_info"]["model_revision"] = "other"
            run.dump(path, data)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                report.assembled(workdir)


if __name__ == "__main__":
    unittest.main()
