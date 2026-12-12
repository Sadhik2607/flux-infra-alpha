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

from benchmarks.workloads import (
    DEFAULT_TRACE_SHAPES,
    bursty,
    describe,
    hot_shape_count,
    offered_count,
    prompt_sha256,
    repeat_count,
    workload_sha256,
)
from benchmarks.workloads import legacy_uniform as make_workload

ROOT = Path(__file__).resolve().parents[1]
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
            "image_width": img.width,
            "image_height": img.height,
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
        "requested_width": job["width"],
        "requested_height": job["height"],
        "requested_steps": job["steps"],
        "prompt_sha256": prompt_sha256(job["prompt"]),
        "schedule_lag_ms": 1_000 * (sent - when),
        "success": False,
    }
    if "burst" in job:
        point["burst"] = job["burst"]
        point["prompt_seen_earlier_in_trace"] = job["prompt_seen_earlier_in_trace"]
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
        if (route := res.headers.get("X-Compile-Route")) in {"compiled", "eager_fallback", "eager"}:
            point["compile_route"] = route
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


def service_environment(
    args: argparse.Namespace, config: dict, out: Path, gpu: dict | None
) -> tuple[dict[str, str], dict | None]:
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
    cache = None
    if config["compile"]:
        env["FLUX_COMPILE_STRATEGY"] = args.compile_strategy or "full"
        cache = {
            "local_inductor_mode": "inherited_or_default",
            "explicit_inductor_dir_inherited": "TORCHINDUCTOR_CACHE_DIR" in env,
        }
        if args.isolate_compile_cache:
            isolated = out / "compiler-cache"
            for tool in ("inductor", "triton"):
                (isolated / tool).mkdir(parents=True, exist_ok=False)
            env["TORCHINDUCTOR_CACHE_DIR"] = str((isolated / "inductor").resolve())
            env["TRITON_CACHE_DIR"] = str((isolated / "triton").resolve())
            cache["local_inductor_mode"] = "isolated_per_case"
            cache["relative_subdirectory"] = "compiler-cache"
    if args.prompt_cache_entries is not None:
        env["FLUX_PROMPT_CACHE_ENTRIES"] = str(args.prompt_cache_entries)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        env["HF_HUB_OFFLINE"] = "0" if args.allow_download else "1"
    return env, cache


async def run_case(
    args: argparse.Namespace, out: Path, config: dict, rows: list[dict], gpu: dict | None
) -> dict:
    out.mkdir()
    args.retain_images and (out / "images").mkdir()
    port = local_port()
    env, compiler_cache = service_environment(args, config, out, gpu)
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
        "compiler_cache": compiler_cache,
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


def policies_type(value: str) -> list[str]:
    policies = value.split(",")
    if len(set(policies)) != len(policies) or not set(policies) <= {
        "sequential",
        "fixed",
        "adaptive",
    }:
        raise argparse.ArgumentTypeError("use distinct sequential, fixed, adaptive policies")
    return policies


def shapes_type(value: str) -> list[tuple[int, int]]:
    try:
        shapes = [
            tuple(int(dimension) for dimension in item.split("x")) for item in value.split(",")
        ]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("quote shapes as WIDTHxHEIGHT,WIDTHxHEIGHT") from exc
    if len(set(shapes)) != len(shapes) or any(
        len(shape) != 2 or any(d not in range(256, 1025, 16) for d in shape) for shape in shapes
    ):
        raise argparse.ArgumentTypeError(
            "use distinct WIDTHxHEIGHT shapes, dimensions 256..1024 divisible by 16"
        )
    return shapes


def cache_entries_from_environment(explicit: int | None) -> int | None:
    if explicit is not None:
        result = explicit
    else:
        raw = os.environ.get("FLUX_PROMPT_CACHE_ENTRIES")
        if raw is None:
            return None
        try:
            result = int(raw)
        except ValueError as exc:
            raise ValueError("FLUX_PROMPT_CACHE_ENTRIES must be numeric") from exc
    if not 0 <= result <= 128:
        raise ValueError("requested prompt cache entries must be 0..128")
    return result


def trace_arguments(args: argparse.Namespace) -> tuple[list[tuple[int, int]], int, int, int]:
    if args.trace == "uniform":
        if any(
            value is not None
            for value in (
                args.trace_shapes,
                args.hot_shape_percent,
                args.prompt_repeat_percent,
                args.burst_size,
                args.repeat_pool,
            )
        ):
            raise ValueError("trace shapes and repeat/burst controls require --trace bursty")
        return [], 0, 0, 0
    shapes = args.trace_shapes or list(DEFAULT_TRACE_SHAPES)
    repeat_percent = 0 if args.prompt_repeat_percent is None else args.prompt_repeat_percent
    burst_size = 4 if args.burst_size is None else args.burst_size
    repeat_pool = 16 if args.repeat_pool is None else args.repeat_pool
    if not 2 <= burst_size <= 256 or not 1 <= repeat_pool <= 512:
        raise ValueError("burst size must be 2..256 and repeat pool 1..512")
    for rate in args.rates:
        count = offered_count(rate, args.seconds)
        repeat_count(count, repeat_percent)
        if args.hot_shape_percent is not None:
            hot_shape_count(count, len(shapes), args.hot_shape_percent)
    return shapes, repeat_percent, burst_size, repeat_pool


def selected_modes(args: argparse.Namespace) -> list[tuple[str, bool]]:
    if not args.compile and (
        args.compiled_only
        or args.compile_strategy is not None
        or args.isolate_compile_cache
        or args.compiled_policy != "fixed"
    ):
        raise ValueError(
            "Compile strategy, policy, compiled-only, and cache isolation require --compile."
        )
    if args.compile and not args.compiled_only and args.compiled_policy not in args.policies:
        raise ValueError("Include the compiled policy in --policies to obtain its eager baseline.")
    modes = [] if args.compiled_only else [(policy, False) for policy in args.policies]
    if args.compile:
        modes.append((args.compiled_policy, True))
    return modes


def make_plan(args: argparse.Namespace) -> tuple[list[dict], dict, dict]:
    shapes, repeat_percent, burst_size, repeat_pool = trace_arguments(args)
    modes = selected_modes(args)
    plan = []
    workloads = {}
    traces = {}
    # Every policy within a block sees identical arrivals and images. Reordering
    # reduces systematic drift bias without randomizing the trace itself.
    order = random.Random(args.seed ^ 0xF102)
    for rep in range(args.repeats):
        block = []
        for rate_index, rate in enumerate(args.rates):
            label = f"r{rep:02d}-load{rate_index:02d}"
            if args.trace == "bursty":
                jobs = bursty(
                    args.seed + rep,
                    rate,
                    args.seconds,
                    shapes,
                    args.steps,
                    burst_size,
                    repeat_percent,
                    repeat_pool,
                    args.hot_shape_percent,
                )
            else:
                jobs = make_workload(
                    args.seed + rep, rate, args.seconds, args.width, args.height, args.steps
                )
            workloads[label] = jobs
            digest = workload_sha256(jobs)
            traces[label] = describe(jobs, args.trace, args.seconds)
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
                        "workload_sha256": digest,
                        "trace_id": traces[label]["trace_id"],
                    }
                )
        order.shuffle(block)
        plan.extend(block)
    return plan, workloads, traces


def cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["cuda", "stub"], required=True)
    p.add_argument(
        "--trace",
        choices=["uniform", "bursty"],
        default="uniform",
        help="legacy uniform arrivals, or deterministic synthetic variable-shape bursts",
    )
    p.add_argument(
        "--policies",
        type=policies_type,
        default=["sequential", "fixed", "adaptive"],
        help="comma-separated list of policies to run",
    )
    p.add_argument(
        "--trace-shapes",
        type=shapes_type,
        help="bursty only; balanced, shuffled WIDTHxHEIGHT mix, default 512x512,768x512",
    )
    p.add_argument(
        "--hot-shape-percent",
        type=int,
        choices=[75],
        help="bursty with two shapes only; exactly 75% first shape, 25% second",
    )
    p.add_argument("--burst-size", type=int, help="bursty only; images per burst, default 4")
    p.add_argument(
        "--prompt-repeat-percent",
        type=int,
        choices=[0, 25, 75],
        help="bursty only; exact textual repeats among offered requests, default 0",
    )
    p.add_argument(
        "--repeat-pool",
        type=int,
        help="bursty only; draw repeats from this many recent distinct prompts, default 16",
    )
    p.add_argument(
        "--label", help="friendly experimental treatment label, not evidence of activation"
    )
    p.add_argument(
        "--prompt-cache-entries",
        type=int,
        help="requested service env setting (recorded; inspect service telemetry for activation)",
    )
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
    p.add_argument("--compile", action="store_true", help="add a torch.compile case")
    p.add_argument(
        "--compiled-policy",
        choices=["sequential", "fixed", "adaptive"],
        default="fixed",
        help="scheduler policy used by the compiled case (default: fixed)",
    )
    p.add_argument(
        "--compile-strategy",
        choices=["full", "dynamic", "hotshape"],
        help="requested runtime strategy for the compiled case (default: full)",
    )
    p.add_argument(
        "--compiled-only",
        action="store_true",
        help="run just the selected compiled case per block (no eager controls)",
    )
    p.add_argument(
        "--isolate-compile-cache",
        action="store_true",
        help="fresh local Inductor and Triton cache directories for each compiled case",
    )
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
    if args.label is not None and (not args.label.isprintable() or len(args.label) > 64):
        raise SystemExit("--label must contain 1..64 printable characters.")
    try:
        shapes, repeat_percent, burst_size, repeat_pool = trace_arguments(args)
        selected_modes(args)
        args.prompt_cache_entries = cache_entries_from_environment(args.prompt_cache_entries)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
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
    plan, workloads, traces = make_plan(args)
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
        "traces": traces,
        "trace_config": {
            "kind": args.trace,
            "synthetic": True,
            "shape_mix": shapes,
            "first_shape_offered_percent": args.hot_shape_percent,
            "target_exact_text_repeat_percent": repeat_percent if args.trace == "bursty" else None,
            "burst_size": burst_size if args.trace == "bursty" else None,
            "recent_distinct_prompt_pool": repeat_pool if args.trace == "bursty" else None,
        },
        "treatment": {
            "label": args.label,
            "requested_prompt_cache_entries": args.prompt_cache_entries,
            "requested_compile_strategy": (args.compile_strategy or "full")
            if args.compile
            else None,
        },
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
