"""Fail closed on bad settings; a missing GPU does not select the stub."""

import math
import os
from dataclasses import dataclass
from re import fullmatch

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
MODEL_REVISION = "c341e7bd1c7f2ce5e87d1dcf47a6330dfae79b92"
MIB = 1024**2
BASE_PIXELS = 512**2


def dimension(value: int) -> int:
    if not 256 <= value <= 1024 or value % 16:
        raise ValueError("dimensions must be multiples of 16 in [256, 1024]")
    return value


def flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def integer(name: str, default: int, low: int, high: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def number(name: str, default: float, low: float, high: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


@dataclass(frozen=True)
class Settings:
    backend: str = "cuda"
    policy: str = "sequential"
    max_batch: int = 4
    batch_window_ms: float = 10.0
    queue_capacity: int = 32
    request_timeout_seconds: float = 60.0
    shutdown_grace_seconds: float = 30.0
    compile: bool = False
    compile_strategy: str = "full"
    model_revision: str = MODEL_REVISION
    warmup_width: int = 512
    warmup_height: int = 512
    warmup_batch_size: int = 1
    min_free_mib: int = 1024
    per_image_mib: int = 700
    max_oom_retries: int = 1
    retry_cooldown_ms: float = 250.0
    max_worker_restarts: int = 1
    stub_delay_ms: float = 15.0
    stub_oom_above: int = 0
    stub_fail_first_batch: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        backend = os.getenv("FLUX_BACKEND", "cuda")
        policy = os.getenv("FLUX_POLICY", "sequential")
        if backend not in {"cuda", "stub"}:
            raise ValueError("FLUX_BACKEND must be cuda or stub")
        if policy not in {"sequential", "fixed", "adaptive"}:
            raise ValueError("FLUX_POLICY must be sequential, fixed or adaptive")
        compile_model = flag("FLUX_COMPILE")
        compile_strategy = os.getenv("FLUX_COMPILE_STRATEGY", "full")
        if compile_strategy not in {"full", "dynamic", "hotshape"}:
            raise ValueError("FLUX_COMPILE_STRATEGY must be full, dynamic, or hotshape")
        if compile_strategy != "full" and not compile_model:
            raise ValueError(f"FLUX_COMPILE_STRATEGY={compile_strategy} requires FLUX_COMPILE=1")
        if backend == "stub" and compile_model:
            raise ValueError("FLUX_COMPILE requires the CUDA backend")
        revision = os.getenv("FLUX_MODEL_REVISION", MODEL_REVISION)
        if not fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("FLUX_MODEL_REVISION must be an immutable 40-hex commit")
        max_batch = integer("FLUX_MAX_BATCH", 4, 1, 16)
        return cls(
            backend=backend,
            policy=policy,
            max_batch=max_batch,
            batch_window_ms=number("FLUX_BATCH_WINDOW_MS", 10, 0, 1000),
            queue_capacity=integer("FLUX_QUEUE_CAPACITY", 32, 1, 512),
            request_timeout_seconds=number("FLUX_TIMEOUT_SECONDS", 60, 0.01, 1800),
            shutdown_grace_seconds=number("FLUX_SHUTDOWN_GRACE_SECONDS", 30, 0.01, 600),
            compile=compile_model,
            compile_strategy=compile_strategy,
            model_revision=revision,
            warmup_width=dimension(integer("FLUX_WARMUP_WIDTH", 512, 256, 1024)),
            warmup_height=dimension(integer("FLUX_WARMUP_HEIGHT", 512, 256, 1024)),
            warmup_batch_size=integer(
                "FLUX_WARMUP_BATCH_SIZE", 1, 1, 1 if policy == "sequential" else max_batch
            ),
            min_free_mib=integer("FLUX_MIN_FREE_MIB", 1024, 0, 131072),
            per_image_mib=integer("FLUX_PER_IMAGE_MIB", 700, 1, 65536),
            max_oom_retries=integer("FLUX_MAX_OOM_RETRIES", 1, 0, 1),
            retry_cooldown_ms=number("FLUX_RETRY_COOLDOWN_MS", 250, 0, 60000),
            max_worker_restarts=integer("FLUX_MAX_WORKER_RESTARTS", 1, 0, 4),
            stub_delay_ms=number("FLUX_STUB_DELAY_MS", 15, 0, 3000),
            stub_oom_above=integer("FLUX_STUB_OOM_ABOVE", 0, 0, 16),
            stub_fail_first_batch=flag("FLUX_STUB_FAIL_FIRST_BATCH"),
        )
