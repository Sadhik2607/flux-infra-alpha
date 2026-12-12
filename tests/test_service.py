from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from flux_lab.app import create_app
from flux_lab.config import MIB, Settings
from flux_lab.model import GpuSnapshot, StubBackend
from flux_lab.scheduler import AdaptiveController

PROMPT = {
    "prompt": "A red bicycle on a wet street, evening",
    "seed": 42,
    "width": 256,
    "height": 256,
}


def settings(**kwargs):
    return replace(Settings(backend="stub", stub_delay_ms=5), **kwargs)


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    raise AssertionError("condition not met before timeout")


def ready(client):
    return wait_for(lambda: client.get("/readyz").status_code == 200)


def make_client(opts=None, *, backend=None):
    return TestClient(create_app(opts or settings(), backend=backend))


def png_check(res, width=256, height=256):
    assert res.status_code == 200, res.text[:250] if res.status_code != 200 else ""
    assert res.headers["content-type"] == "image/png"
    assert res.headers["cache-control"] == "no-store"
    with Image.open(io.BytesIO(res.content)) as image:
        image.load()
        assert image.mode == "RGB" and image.size == (width, height)
    assert float(res.headers["x-inference-ms"]) > 0
    assert float(res.headers["x-queue-ms"]) >= 0
    assert len(res.headers["x-request-id"]) == 32


class BlockingBackend(StubBackend):
    def __init__(self, opts):
        super().__init__(opts)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def generate(self, requests):
        self.calls += 1
        self.entered.set()
        if not self.release.wait(2):
            raise AssertionError("test backend was not released")
        return super().generate(requests)


def test_stub_png_is_seeded_and_reports_non_model_config():
    with make_client() as client:
        ready(client)
        first = client.post("/v1/images", json=PROMPT)
        second = client.post("/v1/images", json=PROMPT)
        third = client.post("/v1/images", json={**PROMPT, "seed": 43})
        png_check(first)
        assert first.content == second.content != third.content
        assert first.headers["x-batch-size"] == "1"
        assert first.headers["x-retry-count"] == "0"
        info = client.get("/v1/info").json()
        assert info["backend"] == "stub"
        assert info["device"] == "cpu"
        assert info["actually_loaded_model"] is False
        assert info["peak_torch_allocated_mib"] is None
        assert info["startup_seconds"] is not None
        assert info["policy"] == "sequential"
        metrics = client.get("/metrics").text
        assert 'flux_requests_total{outcome="success"} 3.0' in metrics
        assert "flux_queue_wait_seconds_bucket" in metrics
        assert "flux_worker_ready 1.0" in metrics


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "   "},
        {"prompt": "x" * 1025},
        {"seed": "42"},
        {"seed": -1},
        {"width": 257},
        {"width": 2048},
        {"steps": 9},
        {"unexpected_field": "secret-tag"},
    ],
)
def test_bad_input_is_rejected_without_echo(change):
    with make_client() as client:
        res = client.post("/v1/images", json={**PROMPT, **change})
        assert res.status_code == 422
        assert "secret-tag" not in res.text
        assert PROMPT["prompt"] not in res.text


def test_request_body_limit_on_streamed_upload():
    with make_client() as client:
        res = client.post(
            "/v1/images",
            content=(b"x" * 3000 for _ in range(4)),
            headers={"Content-Type": "application/json"},
        )
        assert res.status_code == 413


def test_backpressure_when_waiting_queue_is_full():
    opts = settings(queue_capacity=1)
    backend = BlockingBackend(opts)
    with make_client(opts, backend=backend) as client, ThreadPoolExecutor(max_workers=2) as pool:
        ready(client)
        first = pool.submit(client.post, "/v1/images", json=PROMPT)
        try:
            assert backend.entered.wait(1)
            second = pool.submit(client.post, "/v1/images", json={**PROMPT, "seed": 43})
            wait_for(lambda: "flux_queue_depth 1.0" in client.get("/metrics").text)
            overflow = client.post("/v1/images", json=PROMPT)
            assert overflow.status_code == 429
            assert overflow.headers["Retry-After"] == "1"
        finally:
            backend.release.set()
        png_check(first.result(timeout=2))
        png_check(second.result(timeout=2))


def test_request_timeout_does_not_start_another_gpu_call_while_current_call_lives():
    opts = settings(request_timeout_seconds=0.07)
    backend = BlockingBackend(opts)
    with make_client(opts, backend=backend) as client:
        try:
            ready(client)
            res = client.post("/v1/images", json=PROMPT)
            assert res.status_code == 504
            assert backend.entered.is_set()
            another = client.post("/v1/images", json=PROMPT)
            assert another.status_code == 504
            assert backend.calls == 1
        finally:
            backend.release.set()
        wait_for(lambda: "flux_active_batch_images 0.0" in client.get("/metrics").text)
        png_check(client.post("/v1/images", json=PROMPT))


@pytest.mark.parametrize("policy", ["fixed", "adaptive"])
def test_only_compatible_requests_share_a_batch(policy):
    opts = settings(policy=policy, max_batch=2, batch_window_ms=120)
    with make_client(opts) as client, ThreadPoolExecutor(max_workers=2) as pool:
        ready(client)
        first = pool.submit(client.post, "/v1/images", json=PROMPT)
        second = pool.submit(client.post, "/v1/images", json={**PROMPT, "seed": 44})
        outputs = [first.result(timeout=2), second.result(timeout=2)]
        assert [r.headers["x-batch-size"] for r in outputs] == ["2", "2"]
        first = pool.submit(client.post, "/v1/images", json=PROMPT)
        second = pool.submit(client.post, "/v1/images", json={**PROMPT, "width": 272})
        outputs = [first.result(timeout=2), second.result(timeout=2)]
        assert [r.headers["x-batch-size"] for r in outputs] == ["1", "1"]
        png_check(outputs[1], width=272)


def test_oom_splits_once_then_adaptive_policy_quarantines_the_larger_batch():
    opts = settings(policy="adaptive", max_batch=2, batch_window_ms=100, stub_oom_above=1)
    with make_client(opts) as client, ThreadPoolExecutor(max_workers=2) as pool:
        ready(client)
        a, b = [
            pool.submit(client.post, "/v1/images", json={**PROMPT, "seed": 80 + i})
            for i in range(2)
        ]
        for res in [a.result(timeout=2), b.result(timeout=2)]:
            png_check(res)
            assert res.headers["x-retry-count"] == "1"
            assert res.headers["x-batch-size"] == "2"
        res = client.post("/v1/images", json=PROMPT)
        png_check(res)
        assert res.headers["x-batch-size"] == "1"
        assert res.headers["x-retry-count"] == "0"
        metrics = client.get("/metrics").text
        assert 'flux_retries_total{reason="oom"} 2.0' in metrics
        assert 'flux_batch_duration_seconds_count{status="oom"} 1.0' in metrics


def test_oom_does_not_recursively_retry_failed_children():
    opts = settings(policy="fixed", max_batch=4, batch_window_ms=180, stub_oom_above=1)
    with make_client(opts) as client, ThreadPoolExecutor(max_workers=4) as pool:
        ready(client)
        outputs = [pool.submit(client.post, "/v1/images", json=PROMPT) for _ in range(4)]
        for future in outputs:
            assert future.result(timeout=2).status_code == 503
        metrics = client.get("/metrics").text
        assert 'flux_retries_total{reason="oom"} 4.0' in metrics
        assert 'flux_batch_duration_seconds_count{status="oom"} 3.0' in metrics
        assert client.get("/readyz").status_code == 200


def test_worker_recovery_readiness_and_recovery_budget():
    with make_client(settings(stub_fail_first_batch=True)) as client:
        ready(client)
        assert client.post("/v1/images", json=PROMPT).status_code == 503
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200
        assert client.post("/v1/images", json=PROMPT).status_code == 503
        ready(client)
        png_check(client.post("/v1/images", json=PROMPT))
        assert client.get("/v1/info").json()["restart_count"] == 1
    with make_client(settings(stub_fail_first_batch=True, max_worker_restarts=0)) as client:
        ready(client)
        assert client.post("/v1/images", json=PROMPT).status_code == 503
        wait_for(lambda: client.get("/healthz").status_code == 503)
        assert client.get("/readyz").status_code == 503


def test_worker_initialization_failure_never_serves_stub():
    class FailingBackend(StubBackend):
        def load(self):
            raise RuntimeError("mock missing CUDA")

    cuda = Settings(backend="cuda")
    with make_client(cuda, backend=FailingBackend(cuda)) as client:
        wait_for(lambda: client.get("/healthz").status_code == 503)
        assert client.get("/readyz").status_code == 503
        assert client.post("/v1/images", json=PROMPT).status_code == 503
        result = client.get("/v1/info").json()
        assert result["backend"] == "cuda"
        assert result["actually_loaded_model"] is False


def test_adaptive_policy_uses_headroom_deadline_and_oom_feedback():
    ctl = AdaptiveController(settings(max_batch=8, per_image_mib=500, min_free_mib=1000))
    shape = (512, 512, 4)
    mem = GpuSnapshot(1650 * MIB, 24576 * MIB, 400 * MIB, 14000 * MIB, 15000 * MIB, 15500 * MIB)
    assert ctl.cap(shape, mem, remaining=60) == 2
    ctl.success(shape, 2, 4.0, mem)
    assert ctl.cap(shape, mem, remaining=2.0) == 1
    assert ctl.wait_budget(shape, remaining=2.0, selected=1) == 0
    ctl.oom(shape, 2)
    assert ctl.cap(shape, None, remaining=60) == 1


def test_env_defaults_to_cuda_and_rejects_moving_revision(monkeypatch):
    monkeypatch.delenv("FLUX_BACKEND", raising=False)
    monkeypatch.delenv("FLUX_MODEL_REVISION", raising=False)
    assert Settings.from_env().backend == "cuda"
    monkeypatch.setenv("FLUX_MODEL_REVISION", "main")
    with pytest.raises(ValueError, match="40-hex"):
        Settings.from_env()


def test_oom_cooldown_prevents_a_second_retry_storm():
    opts = settings(
        policy="fixed",
        max_batch=2,
        batch_window_ms=120,
        stub_oom_above=1,
        retry_cooldown_ms=2000,
    )
    with make_client(opts) as client, ThreadPoolExecutor(max_workers=2) as pool:
        ready(client)

        def send_pair():
            fs = [pool.submit(client.post, "/v1/images", json=PROMPT) for _ in range(2)]
            return [f.result(timeout=2).status_code for f in fs]

        assert send_pair() == [200, 200]
        assert send_pair() == [503, 503]
        metrics = client.get("/metrics").text
        assert "flux_oom_split_suppressed_total 1.0" in metrics
        assert 'flux_retries_total{reason="oom"} 2.0' in metrics


def test_shutdown_flushes_queue_and_drains_current_model_call():
    import asyncio

    from flux_lab.metrics import Metrics
    from flux_lab.model import ImageRequest
    from flux_lab.scheduler import UNREADY, Job, Output, Worker

    async def scenario():
        opts = settings()
        backend = BlockingBackend(opts)
        worker = Worker(opts, backend, Metrics())
        worker.start()
        async with asyncio.timeout(2):
            try:
                while not worker.ready:
                    await asyncio.sleep(0.001)
                active = worker.admit(ImageRequest(**PROMPT), time.perf_counter())
                assert isinstance(active, Job)
                while not backend.entered.is_set():
                    await asyncio.sleep(0.001)
                queued = worker.admit(ImageRequest(**PROMPT), time.perf_counter())
                assert isinstance(queued, Job)
                stop = asyncio.create_task(worker.stop())
                assert await queued.future == UNREADY
                assert not worker.ready
                assert not stop.done()
                assert worker.admit(ImageRequest(**PROMPT), time.perf_counter()) == UNREADY
            finally:
                backend.release.set()
            assert isinstance(await active.future, Output)
            await stop
            assert backend.calls == 1

    asyncio.run(scenario())


def test_headroom_controller_avoids_synthetic_oom_under_same_request_burst():
    snapshot = GpuSnapshot(1100 * MIB, 24576 * MIB, 0, 13000 * MIB, 13256 * MIB, 13300 * MIB)

    class MemoryFixture(StubBackend):
        """Synthetic memory only; the service never reports it as real evidence."""

        def load(self):
            return replace(super().load(), gpu=snapshot)

        def generate(self, requests):
            return replace(super().generate(requests), gpu=snapshot)

    common = dict(
        max_batch=4,
        batch_window_ms=200,
        stub_oom_above=2,
        per_image_mib=1024,
        min_free_mib=512,
        warmup_width=256,
        warmup_height=256,
    )

    def burst(policy):
        opts = settings(policy=policy, **common)
        with (
            make_client(opts, backend=MemoryFixture(opts)) as client,
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            ready(client)
            pending = [
                pool.submit(client.post, "/v1/images", json={**PROMPT, "seed": i}) for i in range(4)
            ]
            results = [f.result(timeout=3) for f in pending]
            for res in results:
                png_check(res)
            return (
                [res.content for res in results],
                sum(int(res.headers["x-retry-count"]) for res in results),
                {int(res.headers["x-batch-size"]) for res in results},
            )

    fixed_pngs, fixed_retries, fixed_batches = burst("fixed")
    adaptive_pngs, adaptive_retries, adaptive_batches = burst("adaptive")
    assert fixed_pngs == adaptive_pngs
    assert (fixed_retries, fixed_batches) == (4, {4})
    assert (adaptive_retries, adaptive_batches) == (0, {2})
