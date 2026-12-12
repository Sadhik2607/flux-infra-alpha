"""Replay one open-loop HTTP workload per case, on one local worker at a time."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = (
    "A yellow tugboat passing a lighthouse at dawn, documentary photograph",
    "A red bicycle next to a blue door in a quiet street, natural light",
    "Two ceramic cups on a wooden table, studio photograph, soft side light",
    "A mountain range reflected in an alpine lake, clouds, panoramic landscape",
    "An astronaut reading a map in a fern greenhouse, detailed illustration",
    "A folded paper crane beside three smooth pebbles, minimal still life",
)
SCHEMA = 1


def dump(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def number(raw: str | None) -> float | None:
    try:
        val = float(raw or "")
        return val if math.isfinite(val) and val >= 0 else None
    except ValueError:
        return None


def make_workload(
    seed: int, rate: float, seconds: float, width: int, height: int, steps: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        {
            "sample": i,
            "at_seconds": i / rate,
            "prompt": PROMPTS[i % len(PROMPTS)],
            "seed": rng.randrange(0, 2**31),
            "width": width,
            "height": height,
            "steps": steps,
        }
        for i in range(math.ceil(rate * seconds))
    ]


def software() -> dict[str, Any]:
    packages = {}
    for name in (
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "fastapi",
        "uvicorn",
        "pillow",
        "httpx",
        "safetensors",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "packages": packages,
    }


def source_digest() -> str:
    h = hashlib.sha256()
    for directory in ("src", "benchmarks"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            h.update(str(path.relative_to(ROOT)).encode() + b"\x00")
            h.update(path.read_bytes() + b"\x00")
    return h.hexdigest()


def gpu_sample(gpu: str) -> list[dict[str, Any]]:
    fields = (
        "index",
        "uuid",
        "name",
        "driver_version",
        "memory.total",
        "memory.used",
        "utilization.gpu",
    )
    command = [
        "nvidia-smi",
        "-i",
        gpu,
        "--query-gpu=" + ",".join(fields),
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, check=True, text=True, timeout=5)
    return [
        {
            "index": i,
            "uuid": uid,
            "name": name,
            "driver": driver,
            "memory_total_mib": number(total),
            "memory_used_mib": number(used),
            "gpu_util_percent": number(util),
        }
        for i, uid, name, driver, total, used, util in csv.reader(
            result.stdout.splitlines(), skipinitialspace=True
        )
    ]


async def sample_gpu(
    gpu: str, interval: float, phase: list[str], start: float, dest: Path, stop: asyncio.Event
) -> None:
    with dest.open("w", encoding="utf-8") as stream:
        while not stop.is_set():
            measured_phase = phase[0]
            try:
                rows = await asyncio.to_thread(gpu_sample, gpu)
                for row in rows:
                    row.update(phase=measured_phase, t_seconds=time.monotonic() - start)
                    stream.write(json.dumps(row) + "\n")
            except (ValueError, subprocess.SubprocessError, OSError) as exc:
                stream.write(
                    json.dumps(
                        {
                            "error": type(exc).__name__,
                            "phase": measured_phase,
                            "t_seconds": time.monotonic() - start,
                        }
                    )
                    + "\n"
                )
            stream.flush()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=interval)


def decoded_png(data: bytes, width: int, height: int) -> dict[str, Any]:
    """Treat transport success separately from valid, non-blank image success."""
    max_bytes = 1_048_576 + width * height * 4
    if len(data) > max_bytes:
        raise ValueError("PNG exceeds expected maximum byte length")
    with Image.open(io.BytesIO(data)) as img:
        if img.format != "PNG" or img.size != (width, height):
            raise ValueError("Unexpected image format or dimensions")
        img.load()
        rgb = img.convert("RGB")
        if all(low == high for low, high in rgb.getextrema()):
            raise ValueError("Uniform image")
        return {
            "png_sha256": hashlib.sha256(data).hexdigest(),
            "pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "bytes": len(data),
        }


async def request(
    client: httpx.AsyncClient, job: dict[str, Any], t0: float, sample_count: int, output: Path
) -> dict[str, Any]:
    when = t0 + job["at_seconds"]
    await asyncio.sleep(max(0, when - time.monotonic()))
    sent = time.monotonic()
    point = {
        "sample": job["sample"],
        "target_s": job["at_seconds"],
        "seed": job["seed"],
        "schedule_lag_ms": 1_000 * (sent - when),
        "success": False,
    }
    try:
        body = {k: job[k] for k in ("prompt", "seed", "width", "height", "steps")}
        res = await client.post("/v1/images", json=body)
        end = time.monotonic()
        point.update(
            status=res.status_code,
            queue_ms=number(res.headers.get("X-Queue-Ms")),
            inference_ms=number(res.headers.get("X-Inference-Ms")),
            retries=number(res.headers.get("X-Retry-Count")),
            batch_size=number(res.headers.get("X-Batch-Size")),
            request_id=res.headers.get("X-Request-Id"),
        )
        if res.status_code != 200:
            point["failure"] = f"http_{res.status_code}"
        elif res.headers.get("Content-Type", "").split(";", 1)[0] != "image/png":
            point["failure"] = "unexpected_content_type"
        else:
            try:
                point.update(
                    await asyncio.to_thread(decoded_png, res.content, job["width"], job["height"])
                )
                if 0 <= job["sample"] < sample_count:
                    sample = f"images/{job['sample']:05d}.png"
                    await asyncio.to_thread((output / sample).write_bytes, res.content)
                    point["image_file"] = sample
                point["success"] = True
            except (ValueError, OSError, SyntaxError) as exc:
                point["failure"] = "png_validation_" + type(exc).__name__
    except httpx.HTTPError as exc:
        end = time.monotonic()
        point["failure"] = type(exc).__name__
    point["end_s"] = end - t0
    point["latency_ms"] = (end - sent) * 1_000
    point["arrival_to_finish_ms"] = (end - when) * 1_000
    return point


async def ready(client: httpx.AsyncClient, proc: subprocess.Popen, timeout: float) -> dict:
    stop = time.monotonic() + timeout
    while time.monotonic() < stop:
        if proc.poll() is not None:
            raise RuntimeError(f"worker exited with code {proc.returncode}; inspect service.log")
        try:
            check = await client.get("/readyz", timeout=2)
            if check.status_code == 503 and check.json().get("phase") in {"failed", "stopping"}:
                raise RuntimeError("worker failed startup; inspect service.log")
            if check.status_code == 200:
                info = await client.get("/v1/info", timeout=2)
                info.raise_for_status()
                return info.json()
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.25)
    raise TimeoutError("worker never became ready; inspect service.log")


async def http_run(
    proc: subprocess.Popen,
    url: str,
    args: argparse.Namespace,
    phase: list[str],
    jobs: list[dict],
    output: Path,
    cold: dict[str, Any],
) -> tuple[list[dict], float]:
    limits = httpx.Limits(
        max_connections=args.max_connections,
        max_keepalive_connections=min(64, args.max_connections),
    )
    async with httpx.AsyncClient(
        base_url=url, limits=limits, timeout=args.timeout + 5, trust_env=False
    ) as client:
        info = await ready(client, proc, args.startup_timeout)
        cold["ready_observed_seconds"] = time.monotonic() - cold["start_monotonic"]
        cold["service_info"] = info
        if info.get("backend") != args.backend or info.get("policy") != cold["policy"]:
            raise RuntimeError("worker reported an unexpected backend or policy")
        if args.backend == "cuda" and not info.get("actually_loaded_model"):
            raise RuntimeError("CUDA experiment refused: worker did not report loaded model")
        # Warm-up to eager-equivalent shapes happens in the service. This extra
        # fixed, saturated wave stabilizes compile specializations and clocks;
        # it is excluded from the steady denominators, never from total cost.
        phase[0] = "precondition"
        if args.precondition:
            warm = [
                dict(jobs[i % len(jobs)], sample=-1, at_seconds=0.0)
                for i in range(args.precondition)
            ]
            when = time.monotonic()
            warm_rows = await asyncio.gather(
                *[request(client, job, when, 0, output) for job in warm]
            )
            cold["precondition_seconds"] = time.monotonic() - when
            cold["precondition_requests"] = warm_rows
        phase[0] = "steady"
        t0 = time.monotonic()
        tasks = [
            asyncio.create_task(request(client, job, t0, args.retain_images, output))
            for job in jobs
        ]
        rows = []
        with (output / "requests.jsonl").open("w", encoding="utf-8") as f:
            for task in asyncio.as_completed(tasks):
                row = await task
                rows.append(row)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
        actual_end = max(args.seconds, max(row["end_s"] for row in rows))
        await asyncio.sleep(max(0, t0 + args.seconds - time.monotonic()))
        phase[0] = "cleanup"
        with contextlib.suppress(httpx.HTTPError, ValueError):
            final_info = await client.get("/v1/info", timeout=3)
            if final_info.is_success:
                cold["service_info_after_workload"] = final_info.json()
        with contextlib.suppress(httpx.HTTPError):
            metrics = await client.get("/metrics", timeout=3)
            if metrics.is_success:
                (output / "server-metrics.prom").write_text(metrics.text, encoding="utf-8")
        return rows, actual_end


def local_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def run_case(
    args: argparse.Namespace, out: Path, config: dict, rows: list[dict], gpu: dict | None
) -> dict:
    out.mkdir()
    args.retain_images and (out / "images").mkdir()
    port = local_port()
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH")))),
        FLUX_BACKEND=args.backend,
        FLUX_POLICY=config["policy"],
        FLUX_MAX_BATCH=str(args.max_batch),
        FLUX_BATCH_WINDOW_MS=str(args.batch_window_ms),
        FLUX_QUEUE_CAPACITY=str(args.queue_capacity),
        FLUX_COMPILE=str(int(config["compile"])),
        FLUX_TIMEOUT_SECONDS=str(args.timeout),
        FLUX_WARMUP_WIDTH=str(args.width),
        FLUX_WARMUP_HEIGHT=str(args.height),
    )
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        env["HF_HUB_OFFLINE"] = "0" if args.allow_download else "1"
    start = time.monotonic()
    phase = ["startup"]
    stop = asyncio.Event()
    sampler = (
        asyncio.create_task(
            sample_gpu(gpu["uuid"], args.gpu_sample_seconds, phase, start, out / "gpu.jsonl", stop)
        )
        if gpu
        else None
    )
    cold = {"start_monotonic": start, "policy": config["policy"]}
    fault = None
    records: list[dict] = []
    steady = None
    with (out / "service.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "flux_lab.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--no-access-log",
                "--no-proxy-headers",
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            records, steady = await http_run(
                proc, f"http://127.0.0.1:{port}", args, phase, rows, out, cold
            )
        except (TimeoutError, RuntimeError, OSError, ValueError) as exc:
            fault = str(exc)
        finally:
            phase[0] = "shutdown"
            if proc.poll() is None:
                proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, 35)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    await asyncio.to_thread(proc.wait, 5)
            allocated = time.monotonic() - start
            stop.set()
            if sampler:
                await sampler
    cold.pop("start_monotonic")
    ok = sum(row["success"] for row in records)
    charge = args.usd_per_hour * allocated / 3600 if args.usd_per_hour is not None else None
    summary = {
        **config,
        "schema": SCHEMA,
        "status": "completed" if fault is None else "invalid_run",
        "runtime_issue": fault,
        "cold": cold,
        "allocated_seconds": allocated,
        "steady_seconds": steady,
        "offered_requests_planned": len(rows),
        "settled_requests": len(records),
        "successful_images": ok,
        "estimated_usd": charge,
        "estimated_usd_per_success": charge / ok if charge is not None and ok else None,
        "actual_charge_usd": None,
        "cost_note": "Estimated GPU lease at configured hourly rate × local worker lifecycle "
        "duration; VM boot, cache predownload, between-run idle and billing overhead "
        "are outside this window. No actual invoice read.",
    }
    dump(out / "run.json", summary)
    return summary


def finite_positive(s: str) -> float:
    result = float(s)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and > 0")
    return result


def rates_type(s: str) -> list[float]:
    rates = [finite_positive(x) for x in s.split(",")]
    if len(set(rates)) != len(rates):
        raise argparse.ArgumentTypeError("duplicate offered rate")
    return rates


def cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["cuda", "stub"], required=True)
    p.add_argument("--output", type=Path, required=True, help="new, empty result directory")
    p.add_argument(
        "--rates", type=rates_type, default=[0.5, 2.0], help="requests/s, comma-separated"
    )
    p.add_argument("--seconds", type=finite_positive, default=60)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=61226)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--max-batch", type=int, default=2)
    p.add_argument("--batch-window-ms", type=float, default=40)
    p.add_argument("--queue-capacity", type=int, default=32)
    p.add_argument("--timeout", type=finite_positive, default=60)
    p.add_argument("--startup-timeout", type=finite_positive, default=900)
    p.add_argument("--max-connections", type=int, default=256)
    p.add_argument("--retain-images", type=int, default=4)
    p.add_argument(
        "--precondition", type=int, default=0, help="same number of extra requests before each run"
    )
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID; one physical GPU")
    p.add_argument("--gpu-sample-seconds", type=finite_positive, default=0.25)
    p.add_argument("--usd-per-hour", type=finite_positive)
    p.add_argument("--rate-source", help="URL/provider, hardware and quote date for estimated USD")
    p.add_argument(
        "--p95-limit-ms",
        type=finite_positive,
        default=5000,
        help="candidate latency acceptance threshold, recorded before collecting data",
    )
    p.add_argument(
        "--max-failure-fraction",
        type=float,
        default=0.01,
        help="candidate maximum failure fraction, recorded before collecting data",
    )
    p.add_argument("--compile", action="store_true", help="also compare fixed+compile")
    p.add_argument(
        "--allow-download",
        action="store_true",
        help="allow model download; cache the pinned revision before fair cold comparisons",
    )
    return p


async def main(args: argparse.Namespace) -> int:
    if args.repeats < 1 or not 2 <= args.max_batch <= 16 or args.queue_capacity < 1:
        raise SystemExit("Invalid repeats, max batch (2..16), or queue capacity.")
    if (
        args.retain_images < 0
        or args.precondition < 0
        or args.max_connections < 1
        or not math.isfinite(args.batch_window_ms)
        or args.batch_window_ms < 0
        or any(d not in range(256, 1025, 16) for d in (args.width, args.height))
        or not 1 <= args.steps <= 8
    ):
        raise SystemExit(
            "Invalid workload geometry, windows, sample count, or connection settings."
        )
    if any(math.ceil(rate * args.seconds) > 20_000 for rate in args.rates):
        raise SystemExit("Keep each offered run to ≤ 20,000 requests.")
    if not 0 <= args.max_failure_fraction <= 1:
        raise SystemExit("Failure fraction must be 0..1.")
    if bool(args.usd_per_hour) != bool(args.rate_source):
        raise SystemExit("Pass both --usd-per-hour and --rate-source, or neither.")
    if args.backend == "stub" and (args.usd_per_hour or args.compile):
        raise SystemExit("Stub measurements cannot be priced or compiled.")
    gpu = None
    if args.backend == "cuda":
        if not shutil.which("nvidia-smi"):
            raise SystemExit("nvidia-smi unavailable: no CUDA benchmark was started.")
        devices = gpu_sample(args.gpu)
        if len(devices) != 1:
            raise SystemExit("Specify one GPU with --gpu.")
        gpu = devices[0]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("Output directory is not empty; preserve previous raw evidence.")
    modes = [("sequential", False), ("fixed", False), ("adaptive", False)]
    if args.compile:
        modes += [("fixed", True)]
    plan = []
    workloads = {}
    # Repeat index defines an independent block. Every policy within a block
    # sees exactly the same arrivals and images; reordering reduces drift bias.
    order = random.Random(args.seed ^ 0xF102)
    for rep in range(args.repeats):
        block = []
        for rate_index, rate in enumerate(args.rates):
            label = f"r{rep:02d}-load{rate_index:02d}"
            workloads[label] = make_workload(
                args.seed + rep, rate, args.seconds, args.width, args.height, args.steps
            )
            for policy, compiled in modes:
                name = f"{label}-{policy}" + ("-compile" if compiled else "")
                block.append(
                    {
                        "name": name,
                        "block": label,
                        "repetition": rep,
                        "policy": policy,
                        "compile": compiled,
                        "rate": rate,
                        "workload_sha256": hashlib.sha256(
                            json.dumps(workloads[label], sort_keys=True).encode()
                        ).hexdigest(),
                    }
                )
        order.shuffle(block)
        plan.extend(block)
    manifest = {
        "schema": SCHEMA,
        "backend": args.backend,
        "software": software(),
        "gpu": {k: v for k, v in gpu.items() if k not in ("memory_used_mib", "gpu_util_percent")}
        if gpu
        else None,
        "source_sha256": source_digest(),
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
        "plan": plan,
        "workloads": workloads,
        "experiment_note": "CUDA run on a single GPU; client and API share one host."
        if gpu
        else "CPU stub service smoke only. No FLUX or GPU evidence.",
    }
    dump(out / "experiment.json", manifest)
    for cfg in plan:
        print(f"running {cfg['name']} ({args.backend})", flush=True)
        summary = await run_case(args, out / cfg["name"], cfg, workloads[cfg["block"]], gpu)
        print(
            f"  {summary['status']}: {summary['successful_images']}/{summary['settled_requests']} valid images",
            flush=True,
        )
        if summary["status"] != "completed":
            print(f"  {summary['runtime_issue']}", file=sys.stderr, flush=True)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(cli().parse_args())))
