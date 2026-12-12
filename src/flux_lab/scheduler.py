"""One model-owner thread, bounded FIFO admission, and two batching policies."""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from flux_lab.config import BASE_PIXELS, MIB, MODEL_ID, Settings
from flux_lab.metrics import Metrics
from flux_lab.model import (
    COMPILE_ROUTES,
    WARMUP_STEPS,
    Backend,
    BackendInfo,
    BatchOOM,
    GpuSnapshot,
    ImageRequest,
    Shape,
)

logger = logging.getLogger("flux_lab.events")
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False


def event(name: str, **fields) -> None:
    logger.info(
        "%s",
        json.dumps(
            {"event": name, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}
        ),
    )


@dataclass(frozen=True)
class Failure:
    code: int
    outcome: str
    message: str


TIMEOUT = Failure(504, "timeout", "Inference request timed out")
UNREADY = Failure(503, "unready", "Inference worker is not ready")
OVERLOAD = Failure(429, "overloaded", "Inference queue is full")
OUT_OF_MEMORY = Failure(503, "backend_error", "GPU capacity exhausted")
BACKEND_ERROR = Failure(503, "backend_error", "Inference worker failed")
CANCELLED = Failure(499, "cancelled", "Client disconnected")


@dataclass(frozen=True)
class Output:
    png: bytes
    queue_ms: float
    inference_ms: float
    retries: int
    batch_size: int
    compile_route: str | None = None


@dataclass
class Job:
    req: ImageRequest
    id: str
    arrival: float
    deadline: float
    future: asyncio.Future[Output | Failure]
    retries: int = 0


class AdaptiveController:
    """Conservative estimates adjusted only by observed dispatches.

    GPU free+reusable allocator bytes and timings are best-effort hints. The
    controller cannot reserve device memory or preempt a running operation.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.oom_limits: dict[Shape, int] = {}
        self.memory_per_image: dict[Shape, float] = {}
        self.seconds_per_image: dict[Shape, float] = {}

    def cap(self, shape: Shape, gpu: GpuSnapshot | None, remaining: float) -> int:
        cap = min(self.settings.max_batch, self.oom_limits.get(shape, self.settings.max_batch))
        default_bytes = self.settings.per_image_mib * MIB * (shape[0] * shape[1] / BASE_PIXELS)
        estimate_bytes = max(default_bytes, self.memory_per_image.get(shape, 0.0))
        if gpu is not None:
            budget = max(0, gpu.headroom_bytes - self.settings.min_free_mib * MIB)
            cap = min(cap, int(budget / estimate_bytes))
        duration = self.seconds_per_image.get(shape)
        if duration and remaining > 0:
            # Safety margin covers measurement noise; using a per-image linear
            # estimate errs toward smaller batches until enough data is available.
            cap = min(cap, int(remaining / (duration * 1.25)))
        return max(1, cap)

    def wait_budget(self, shape: Shape, remaining: float, selected: int) -> float:
        duration = self.seconds_per_image.get(shape, 0.0)
        return max(0.0, remaining - duration * 1.25 * selected)

    @staticmethod
    def _mean(history: dict[Shape, float], shape: Shape, sample: float) -> None:
        # Bound state across heterogeneous user input without labeling metrics by shape.
        if shape not in history and len(history) >= 64:
            history.pop(next(iter(history)))
        history[shape] = history.get(shape, sample) * 0.75 + sample * 0.25

    def success(self, shape: Shape, count: int, seconds: float, gpu: GpuSnapshot | None) -> None:
        self._mean(self.seconds_per_image, shape, max(0.00001, seconds) / count)
        if gpu is not None:
            self._mean(self.memory_per_image, shape, gpu.incremental_allocated_bytes / count)

    def oom(self, shape: Shape, count: int) -> None:
        if shape not in self.oom_limits and len(self.oom_limits) >= 64:
            self.oom_limits.pop(next(iter(self.oom_limits)))
        self.oom_limits[shape] = min(self.oom_limits.get(shape, count), max(1, count // 2))


class Worker:
    def __init__(self, settings: Settings, backend: Backend, metrics: Metrics):
        self.settings = settings
        self.backend = backend
        self.metrics = metrics
        self.pending: collections.deque[Job] = collections.deque()
        self.changed = asyncio.Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flux-model-owner")
        self.task: asyncio.Task | None = None
        self.phase = "starting"
        self.stopping = False
        self.controller = AdaptiveController(settings)
        self.boot = time.perf_counter()
        self.startup_seconds: float | None = None
        self.backend_info: BackendInfo | None = None
        self.last_gpu: GpuSnapshot | None = None
        self.peak_ever_bytes: int | None = None
        self.restart_count = 0
        self.compile_routes = dict.fromkeys(COMPILE_ROUTES, 0)
        self.compile_graphs_current: int | None = None
        self.last_retry_split = float("-inf")

    @property
    def ready(self) -> bool:
        return self.phase == "ready" and not self.stopping

    def start(self) -> None:
        self.task = asyncio.create_task(self._run(), name="flux-model-scheduler")

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self.metrics.ready.set(1 if self.ready else 0)

    def info(self) -> dict:
        result = {
            "phase": self.phase,
            "backend": self.settings.backend,
            "policy": self.settings.policy,
            "compile": self.settings.compile,
            "compile_strategy": self.settings.compile_strategy,
            "compile_hot_shape": (
                {
                    "width": self.settings.warmup_width,
                    "height": self.settings.warmup_height,
                    "steps": WARMUP_STEPS,
                    "batch_size": self.settings.warmup_batch_size,
                }
                if self.settings.compile and self.settings.compile_strategy == "hotshape"
                else None
            ),
            "compile_route_batches": dict(self.compile_routes),
            "compile_graphs_after_warmup": None,
            "compile_graphs_current": self.compile_graphs_current,
            "model_id": MODEL_ID,
            "model_revision": self.settings.model_revision,
            "actually_loaded_model": False,
            "device": None,
            "dtype": None,
            "load_seconds": None,
            "warmup_seconds": None,
            "compile_setup_seconds": None,
            "compile_first_run_seconds": None,
            "startup_seconds": self.startup_seconds,
            "max_batch": self.settings.max_batch if self.settings.policy != "sequential" else 1,
            "batch_window_ms": self.settings.batch_window_ms,
            "queue_capacity": self.settings.queue_capacity,
            "request_timeout_seconds": self.settings.request_timeout_seconds,
            "warmup_width": self.settings.warmup_width,
            "warmup_height": self.settings.warmup_height,
            "warmup_batch_size": self.settings.warmup_batch_size,
            "min_free_mib": self.settings.min_free_mib,
            "per_image_mib": self.settings.per_image_mib,
            "max_oom_retries": self.settings.max_oom_retries,
            "retry_cooldown_ms": self.settings.retry_cooldown_ms,
            "max_worker_restarts": self.settings.max_worker_restarts,
            "restart_count": self.restart_count,
            "stub_delay_ms": self.settings.stub_delay_ms
            if self.settings.backend == "stub"
            else None,
            "stub_oom_above": self.settings.stub_oom_above
            if self.settings.backend == "stub"
            else None,
            "stub_fail_first_batch": (
                self.settings.stub_fail_first_batch if self.settings.backend == "stub" else None
            ),
            "peak_torch_allocated_mib": (
                self.peak_ever_bytes / MIB if self.peak_ever_bytes is not None else None
            ),
        }
        if self.backend_info:
            result.update(self.backend_info.public())
        if self.last_gpu:
            result["last_gpu_free_mib"] = self.last_gpu.free_bytes / MIB
            result["gpu_total_mib"] = self.last_gpu.total_bytes / MIB
            result["last_attempt_peak_torch_allocated_mib"] = (
                self.last_gpu.peak_allocated_bytes / MIB
            )
            result["last_attempt_peak_torch_reserved_mib"] = self.last_gpu.peak_reserved_bytes / MIB
        return result

    def _track_compile(self, route: str | None, graphs: int | None) -> None:
        if route in self.compile_routes:
            self.compile_routes[route] += 1
            self.metrics.compile_routes.labels(route).inc()
        self.compile_graphs_current = graphs

    def _track_gpu(self, snap: GpuSnapshot | None) -> None:
        self.last_gpu = snap
        if snap is not None:
            self.peak_ever_bytes = max(self.peak_ever_bytes or 0, snap.peak_allocated_bytes)
            self.metrics.free.set(snap.free_bytes)
            self.metrics.total.set(snap.total_bytes)
            self.metrics.peak.set(snap.peak_allocated_bytes)

    def admit(self, req: ImageRequest, now: float) -> Job | Failure:
        if not self.ready:
            return UNREADY
        self._prune(now)
        if len(self.pending) >= self.settings.queue_capacity:
            return OVERLOAD
        job = Job(
            req,
            uuid.uuid4().hex,
            now,
            now + self.settings.request_timeout_seconds,
            asyncio.get_running_loop().create_future(),
        )
        self.pending.append(job)
        self.metrics.queue_depth.set(len(self.pending))
        self.changed.set()
        return job

    @staticmethod
    def _resolve(job: Job, outcome: Output | Failure) -> None:
        if not job.future.done():
            job.future.set_result(outcome)

    def _prune(self, now: float) -> None:
        retained = collections.deque()
        while self.pending:
            job = self.pending.popleft()
            if job.future.done():
                continue
            if job.deadline <= now:
                self._resolve(job, TIMEOUT)
            else:
                retained.append(job)
        self.pending = retained
        self.metrics.queue_depth.set(len(self.pending))

    def _drop_pending(self) -> None:
        while self.pending:
            self._resolve(self.pending.popleft(), UNREADY)
        self.metrics.queue_depth.set(0)

    async def _wait_change(self, delay: float | None = None) -> None:
        self.changed.clear()
        if delay is None:
            await self.changed.wait()
            return
        try:
            await asyncio.wait_for(self.changed.wait(), timeout=delay)
        except TimeoutError:
            pass

    async def _pick(self) -> list[Job]:
        while not self.stopping:
            now = time.perf_counter()
            self._prune(now)
            if not self.pending:
                await self._wait_change()
                continue
            first = self.pending[0]
            age = now - first.arrival
            remaining = first.deadline - now
            policy = self.settings.policy
            cap = 1 if policy == "sequential" else self.settings.max_batch
            if policy == "adaptive":
                cap = self.controller.cap(first.req.shape, self.last_gpu, remaining)
            compatible = 0
            incompatible = False
            for candidate in self.pending:
                if candidate.req.shape != first.req.shape:
                    incompatible = True
                    break
                compatible += 1
                if compatible >= cap:
                    break
            if compatible >= cap or incompatible:
                break
            delay = min(self.settings.batch_window_ms / 1000.0 - age, remaining)
            if policy == "adaptive":
                delay = min(
                    delay, self.controller.wait_budget(first.req.shape, remaining, compatible)
                )
            if delay <= 0:
                break
            await self._wait_change(delay)
        else:
            return []
        jobs = [self.pending.popleft() for _ in range(compatible)]
        self.metrics.queue_depth.set(len(self.pending))
        return jobs

    async def _load(self) -> None:
        loop = asyncio.get_running_loop()
        loaded = await loop.run_in_executor(self.executor, self.backend.load)
        if self.stopping:
            return
        self.backend_info = loaded
        self._track_gpu(loaded.gpu)
        self.compile_graphs_current = loaded.compile_graphs_after_warmup
        self.controller = AdaptiveController(self.settings)
        warmup_shape = (self.settings.warmup_width, self.settings.warmup_height, WARMUP_STEPS)
        self.controller.success(
            warmup_shape, self.settings.warmup_batch_size, loaded.warmup_seconds, loaded.gpu
        )
        if self.startup_seconds is None:
            self.startup_seconds = time.perf_counter() - self.boot
        self._set_phase("ready")
        event(
            "worker_ready",
            backend=self.settings.backend,
            policy=self.settings.policy,
            load_seconds=round(loaded.load_seconds, 4),
            warmup_seconds=round(loaded.warmup_seconds, 4),
            restart_count=self.restart_count,
        )

    async def _run(self) -> None:
        try:
            await self._load()
            while not self.stopping:
                jobs = await self._pick()
                if not jobs:
                    continue
                started = time.perf_counter()
                live = []
                for job in jobs:
                    if job.future.done():
                        continue
                    if job.deadline <= started:
                        self._resolve(job, TIMEOUT)
                    else:
                        self.metrics.queue_wait.observe(started - job.arrival)
                        live.append(job)
                if not live:
                    continue
                self.metrics.active.set(len(live))
                self.metrics.batch_size.observe(len(live))
                try:
                    await self._execute(live, len(live), started)
                except asyncio.CancelledError:
                    for job in live:
                        self._resolve(job, UNREADY)
                    raise
                except Exception as exc:
                    for job in live:
                        self._resolve(job, BACKEND_ERROR)
                    if self.stopping:
                        return
                    await self._recover(exc)
                finally:
                    self.metrics.active.set(0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._set_phase("failed")
            self._drop_pending()
            # Do not log exceptions' contents: SDK paths and upstream strings can
            # contain credentials. The class plus phase is sufficient telemetry.
            event("worker_failed", backend=self.settings.backend, error=type(exc).__name__)

    async def _recover(self, exc: Exception) -> None:
        self._set_phase("recovering")
        self.backend_info = None
        self._drop_pending()
        if self.restart_count >= self.settings.max_worker_restarts:
            raise RuntimeError("worker restart budget exhausted") from exc
        self.restart_count += 1
        self.metrics.recoveries.inc()
        event("worker_recovering", error=type(exc).__name__, restart_count=self.restart_count)
        await asyncio.sleep(0.25)
        if self.stopping:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self.executor, self.backend.close)
        await self._load()

    async def _execute(
        self,
        jobs: list[Job],
        initial_size: int,
        dispatch_started: float,
        is_retry: bool = False,
    ) -> None:
        now = time.perf_counter()
        active = []
        for job in jobs:
            if job.future.done():
                continue
            if job.deadline <= now:
                self._resolve(job, TIMEOUT)
            else:
                active.append(job)
        if not active:
            return
        if is_retry:
            for job in active:
                job.retries += 1
                self.metrics.retries.labels("oom").inc()
        shape = active[0].req.shape
        loop = asyncio.get_running_loop()
        try:
            batch = await loop.run_in_executor(
                self.executor, self.backend.generate, [j.req for j in active]
            )
        except BatchOOM as exc:
            self.metrics.batch_duration.labels("oom").observe(time.perf_counter() - now)
            self._track_gpu(exc.gpu)
            self._track_compile(exc.compile_route, exc.compile_graphs)
            self.controller.oom(shape, len(active))
            split_eligible = (
                not is_retry
                and self.settings.max_oom_retries == 1
                and len(active) > 1
                and not self.stopping
            )
            since_previous = time.perf_counter() - self.last_retry_split
            cooldown_ok = since_previous >= self.settings.retry_cooldown_ms / 1000.0
            do_split = split_eligible and cooldown_ok
            if split_eligible and not cooldown_ok:
                self.metrics.suppressed_splits.inc()
            event("batch_oom", batch_size=len(active), split=do_split)
            if do_split:
                self.last_retry_split = time.perf_counter()
                midpoint = len(active) // 2
                for subset in (active[:midpoint], active[midpoint:]):
                    if self.stopping:
                        for job in subset:
                            self._resolve(job, UNREADY)
                        continue
                    await self._execute(subset, initial_size, dispatch_started, is_retry=True)
            else:
                for job in active:
                    self._resolve(job, OUT_OF_MEMORY)
            return
        except Exception:
            self.metrics.batch_duration.labels("backend_error").observe(time.perf_counter() - now)
            raise
        finished = time.perf_counter()
        self.metrics.batch_duration.labels("success").observe(finished - now)
        self._track_gpu(batch.gpu)
        self._track_compile(batch.compile_route, batch.compile_graphs)
        self.controller.success(shape, len(active), finished - now, batch.gpu)
        for job, png in zip(active, batch.pngs, strict=True):
            if job.deadline <= finished:
                self._resolve(job, TIMEOUT)
            else:
                self._resolve(
                    job,
                    Output(
                        png,
                        (dispatch_started - job.arrival) * 1000.0,
                        (finished - dispatch_started) * 1000.0,
                        job.retries,
                        initial_size,
                        batch.compile_route,
                    ),
                )

    async def stop(self) -> None:
        self.stopping = True
        self._set_phase("stopping")
        self._drop_pending()
        self.changed.set()
        try:
            async with asyncio.timeout(self.settings.shutdown_grace_seconds):
                if self.task:
                    await self.task
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(self.executor, self.backend.close)
        except TimeoutError:
            # Native CUDA is not preemptible from asyncio. The supervisor must
            # enforce a hard process exit if this graceful window expires.
            event("worker_shutdown_timeout")
        except Exception as exc:
            event("worker_shutdown_error", error=type(exc).__name__)
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)
