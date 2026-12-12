"""Behavioral route checks without PyTorch weights or a GPU."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from test_service import make_client, png_check, ready

from flux_lab.config import Settings
from flux_lab.model import ImageRequest


class FakeOOM(Exception):
    pass


class FakeModel:
    def eval(self):
        pass


class FakeCuda:
    OutOfMemoryError = FakeOOM

    def __getattr__(self, name):
        if name in ("is_available", "is_bf16_supported"):
            return lambda *args, **kwargs: True
        if name.startswith(("memory_", "max_memory_")):
            return lambda *_: 100
        if name == "mem_get_info":
            return lambda *_: (1024**3, 2 * 1024**3)
        if name == "get_device_name":
            return lambda *_: "Fake test device"
        return lambda *_: None


@pytest.fixture
def rig(monkeypatch):
    import sys
    import threading

    from PIL import Image

    from flux_lab import model

    state = SimpleNamespace(
        trace=[],
        stance="default",
        faults=0,
        compiles=[],
        compile_options=[],
        pipes=[],
        lock=threading.Lock(),
        counters={"stats": {"unique_graphs": 0}},
        threads=set(),
    )

    @contextmanager
    def stance(name):
        old = state.stance
        state.stance = name
        try:
            yield
        finally:
            state.stance = old

    class Pipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            pipe = cls()
            state.pipes.append(pipe)
            return pipe

        def __init__(self):
            self.transformer = self.initial_transformer = FakeModel()
            self.vae = self.text_encoder = FakeModel()

        def to(self, _device):
            return self

        def set_progress_bar_config(self, **kwargs):
            pass

        def __call__(self, *, prompt, width, height, num_inference_steps, **kwargs):
            assert state.lock.acquire(blocking=False), "shared pipeline must not be concurrent"
            try:
                state.threads.add(threading.get_ident())
                compiled = self.transformer is not self.initial_transformer
                if compiled:
                    assert self.transformer.original is self.initial_transformer
                state.trace.append(
                    (compiled, state.stance, width, height, num_inference_steps, len(prompt))
                )
                if state.faults:
                    state.faults -= 1
                    raise RuntimeError("synthetic model failure")
                if compiled and state.stance == "default":
                    state.counters["stats"]["unique_graphs"] += 1
                return SimpleNamespace(images=[Image.new("RGB", (width, height)) for _ in prompt])
            finally:
                state.lock.release()

    def compile_model(original, **kwargs):
        state.compiles.append(original)
        state.compile_options.append(kwargs)
        return SimpleNamespace(original=original)

    torch = SimpleNamespace(
        cuda=FakeCuda(),
        bfloat16="bfloat16",
        __version__="fake",
        version=SimpleNamespace(cuda=None),
        compiler=SimpleNamespace(set_stance=stance),
        compile=compile_model,
        inference_mode=nullcontext,
        Generator=lambda **_: SimpleNamespace(manual_seed=lambda n: n),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "torch._dynamo.utils", SimpleNamespace(counters=state.counters)
    )
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(Flux2KleinPipeline=Pipeline))
    monkeypatch.setattr(model, "version", lambda _: "fake")
    return state


def test_settings_require_real_compile_and_default_to_full(monkeypatch):
    monkeypatch.setenv("FLUX_BACKEND", "cuda")
    monkeypatch.delenv("FLUX_COMPILE_STRATEGY", raising=False)
    monkeypatch.setenv("FLUX_COMPILE", "1")
    assert Settings.from_env().compile_strategy == "full"
    monkeypatch.setenv("FLUX_COMPILE_STRATEGY", "hotshape")
    assert Settings.from_env().compile_strategy == "hotshape"
    monkeypatch.setenv("FLUX_COMPILE", "0")
    with pytest.raises(ValueError, match="requires FLUX_COMPILE=1"):
        Settings.from_env()
    monkeypatch.setenv("FLUX_COMPILE_STRATEGY", "bad")
    with pytest.raises(ValueError, match="must be full, dynamic, or hotshape"):
        Settings.from_env()


def test_hotshape_routes_mixed_http_requests_without_on_request_compilation(rig):
    options = Settings(compile=True, compile_strategy="hotshape")
    with make_client(options) as client, ThreadPoolExecutor(max_workers=3) as pool:
        ready(client)
        warm = client.get("/v1/info").json()
        assert warm["compile_hot_shape"] == {
            "width": 512,
            "height": 512,
            "steps": 4,
            "batch_size": 1,
        }
        assert warm["compile_route_batches"] == {"compiled": 0, "eager_fallback": 0, "eager": 0}
        base = {"prompt": "two different shapes", "seed": 2}
        variants = [(512, 4, "compiled"), (768, 4, "eager_fallback"), (512, 3, "eager_fallback")]
        pending = [
            pool.submit(client.post, "/v1/images", json={**base, "width": w, "steps": s})
            for w, s, _ in variants
        ]
        for future, (width, _, expected) in zip(pending, variants, strict=True):
            res = future.result(timeout=2)
            png_check(res, width=width, height=512)
            assert res.headers["X-Compile-Route"] == expected
        final = client.get("/v1/info").json()
        assert final["compile_route_batches"] == {"compiled": 1, "eager_fallback": 2, "eager": 0}
        assert final["compile_graphs_current"] == final["compile_graphs_after_warmup"] == 1
        assert (
            'flux_compile_route_batches_total{route="eager_fallback"} 2.0'
            in client.get("/metrics").text
        )
    assert len(rig.threads) == 1 and len(rig.compiles) == 1
    assert rig.trace[0] == (True, "default", 512, 512, 4, 1)
    assert (True, "eager_on_recompile", 512, 512, 4, 1) in rig.trace
    assert (False, "default", 768, 512, 4, 1) in rig.trace
    assert (False, "default", 512, 512, 3, 1) in rig.trace
    assert rig.pipes[0].transformer is rig.pipes[0].initial_transformer


def test_hotshape_also_requires_matching_batch_and_recovers_original_module(rig):
    from flux_lab.model import CudaBackend

    svc = CudaBackend(Settings(compile=True, compile_strategy="hotshape"))
    svc.load()
    req = ImageRequest(prompt="seeded output", seed=1)
    assert svc.generate([req, req]).compile_route == "eager_fallback"
    assert svc.generate([req]).compile_route == "compiled"
    rig.faults = 1
    with pytest.raises(RuntimeError, match="synthetic model failure"):
        svc.generate([req])
    assert rig.pipes[0].transformer is rig.pipes[0].initial_transformer
    assert rig.stance == "default"
    svc.close()


def test_worker_rewarms_hotshape_after_failure(rig):
    options = Settings(compile=True, compile_strategy="hotshape")
    with make_client(options) as client:
        ready(client)
        rig.faults = 1
        assert client.post("/v1/images", json={"prompt": "fail", "seed": 10}).status_code == 503
        assert client.get("/readyz").status_code == 503
        ready(client)
        out = client.post("/v1/images", json={"prompt": "recover", "seed": 11})
        assert out.status_code == 200 and out.headers["X-Compile-Route"] == "compiled"
        info = client.get("/v1/info").json()
        assert info["restart_count"] == 1
        assert info["compile_route_batches"]["compiled"] == 1
        assert info["compile_graphs_after_warmup"] == info["compile_graphs_current"] == 2
    assert len(rig.compiles) == 2 and len(rig.threads) == 1
    assert rig.trace[-2] == (True, "default", 512, 512, 4, 1)
    assert rig.trace[-1] == (True, "eager_on_recompile", 512, 512, 4, 1)


def test_full_mode_routes_unwarmed_shape_to_compile_as_preserved_baseline(rig):
    with make_client(Settings(compile=True)) as client:
        ready(client)
        out = client.post("/v1/images", json={"prompt": "wide", "seed": 1, "width": 768})
        assert out.status_code == 200 and out.headers["X-Compile-Route"] == "compiled"
        info = client.get("/v1/info").json()
        assert info["compile_hot_shape"] is None
        assert info["compile_graphs_current"] > info["compile_graphs_after_warmup"]
    assert rig.trace[-1] == (True, "default", 768, 512, 4, 1)
    assert rig.compile_options == [{"dynamic": False, "mode": "default"}]


def test_dynamic_mode_passes_true_to_torch_compile_and_uses_both_shapes(rig, monkeypatch):
    monkeypatch.setenv("FLUX_BACKEND", "cuda")
    monkeypatch.setenv("FLUX_COMPILE", "0")
    monkeypatch.setenv("FLUX_COMPILE_STRATEGY", "dynamic")
    with pytest.raises(ValueError, match="dynamic requires FLUX_COMPILE=1"):
        Settings.from_env()
    monkeypatch.setenv("FLUX_COMPILE", "1")
    with make_client(Settings.from_env()) as client:
        ready(client)
        warm = client.get("/v1/info").json()
        assert warm["compile_strategy"] == "dynamic"
        assert warm["compile_hot_shape"] is None
        assert warm["compile_graphs_after_warmup"] == 1
        assert sum(warm["compile_route_batches"].values()) == 0
        for width in (512, 768):
            res = client.post("/v1/images", json={"prompt": "test", "seed": 2, "width": width})
            png_check(res, width=width, height=512)
            assert res.headers["X-Compile-Route"] == "compiled"
        info = client.get("/v1/info").json()
        assert info["compile_route_batches"] == {"compiled": 2, "eager_fallback": 0, "eager": 0}
        assert info["compile_graphs_current"] > warm["compile_graphs_after_warmup"]
    assert rig.compile_options == [{"dynamic": True, "mode": "default"}]
    # An unwarmed shape uses the wrapper at the normal compiler stance.
    assert rig.trace[-1] == (True, "default", 768, 512, 4, 1)
