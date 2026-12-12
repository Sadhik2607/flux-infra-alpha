"""Backends. Every method is called from the one model-owner executor thread."""

from __future__ import annotations

import gc
import hashlib
import io
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from typing import Annotated, Protocol

from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from flux_lab.config import MODEL_ID, Settings, dimension

Shape = tuple[int, int, int]
COMPILE_ROUTES = ("compiled", "eager_fallback", "eager")
WARMUP_STEPS = 4


class ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1024)]
    seed: int = Field(ge=0, le=2**63 - 1)
    width: int = 512
    height: int = 512
    steps: int = Field(default=4, ge=1, le=8)

    @field_validator("width", "height")
    @classmethod
    def valid_dimension(cls, value: int) -> int:
        return dimension(value)

    @property
    def shape(self) -> Shape:
        return self.width, self.height, self.steps


@dataclass(frozen=True)
class GpuSnapshot:
    free_bytes: int
    total_bytes: int
    reusable_bytes: int
    start_allocated_bytes: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int

    @property
    def headroom_bytes(self) -> int:
        # Some inactive PyTorch-reserved memory is reusable. This is only a hint:
        # fragmentation and allocations outside this process can invalidate it.
        return min(self.total_bytes, self.free_bytes + self.reusable_bytes)

    @property
    def incremental_allocated_bytes(self) -> int:
        return max(0, self.peak_allocated_bytes - self.start_allocated_bytes)


@dataclass(frozen=True)
class BatchResult:
    pngs: list[bytes]
    gpu: GpuSnapshot | None = None
    compile_route: str | None = None
    compile_graphs: int | None = None


@dataclass(frozen=True)
class BackendInfo:
    actually_loaded_model: bool
    device: str
    dtype: str | None
    load_seconds: float
    warmup_seconds: float
    compile_setup_seconds: float | None = None
    compile_first_run_seconds: float | None = None
    versions: dict[str, str] = field(default_factory=dict)
    gpu: GpuSnapshot | None = None
    gpu_name: str | None = None
    compile_graphs_after_warmup: int | None = None

    def public(self) -> dict:
        info = asdict(self)
        # Latest memory is also exposed separately by the model owner.
        info.pop("gpu")
        return info


class BatchOOM(Exception):
    def __init__(
        self,
        gpu: GpuSnapshot | None = None,
        compile_route: str | None = None,
        compile_graphs: int | None = None,
    ):
        super().__init__("model exhausted GPU memory")
        self.gpu = gpu
        self.compile_route = compile_route
        self.compile_graphs = compile_graphs


class Backend(Protocol):
    def load(self) -> BackendInfo: ...

    def generate(self, requests: list[ImageRequest]) -> BatchResult: ...

    def close(self) -> None: ...


def encode_png(image: Image.Image, req: ImageRequest) -> bytes:
    if image.size != (req.width, req.height):
        raise RuntimeError("backend returned unexpected image size")
    if image.mode != "RGB":
        image = image.convert("RGB")
    with io.BytesIO() as buf:
        image.save(buf, format="PNG", compress_level=3)
        return buf.getvalue()


def warmup_requests(settings: Settings) -> list[ImageRequest]:
    return [
        ImageRequest(
            prompt="A blue ceramic mug on a plain oak table.",
            seed=i,
            width=settings.warmup_width,
            height=settings.warmup_height,
            steps=WARMUP_STEPS,
        )
        for i in range(settings.warmup_batch_size)
    ]


class StubBackend:
    """Deterministic CPU test double; cannot run FLUX or represent GPU timings."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.failed_once = False

    def load(self) -> BackendInfo:
        started = time.perf_counter()
        self._draw(warmup_requests(self.settings)[0])
        return BackendInfo(False, "cpu", None, 0.0, time.perf_counter() - started)

    @staticmethod
    def _draw(req: ImageRequest) -> bytes:
        digest = hashlib.sha256(f"{req.seed}:{req.steps}:{req.prompt}".encode()).digest()
        image = Image.new("RGB", (req.width, req.height), tuple(digest[:3]))
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (req.width // 8, req.height // 4, req.width * 7 // 8, req.height * 3 // 4),
            fill=tuple(digest[3:6]),
        )
        return encode_png(image, req)

    def generate(self, requests: list[ImageRequest]) -> BatchResult:
        if self.settings.stub_delay_ms:
            time.sleep(self.settings.stub_delay_ms / 1000.0)
        if self.settings.stub_fail_first_batch and not self.failed_once:
            self.failed_once = True
            raise RuntimeError("synthetic worker failure")
        if self.settings.stub_oom_above and len(requests) > self.settings.stub_oom_above:
            raise BatchOOM()
        return BatchResult([self._draw(req) for req in requests])

    def close(self) -> None:
        pass


class CudaBackend:
    """One process, one CUDA device, one non-reentrant Diffusers pipeline."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self.torch = None
        self._compiled_transformer = None
        self._compile_counters = None

    def load(self) -> BackendInfo:
        started = time.perf_counter()
        import torch
        from diffusers import Flux2KleinPipeline

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; FLUX requires an NVIDIA GPU")
        torch.cuda.set_device(0)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("native BF16 support is required (e.g. NVIDIA Ampere or newer)")
        self.pipe = Flux2KleinPipeline.from_pretrained(
            MODEL_ID,
            revision=self.settings.model_revision,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
        ).to("cuda:0")
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.transformer.eval()
        self.pipe.vae.eval()
        self.pipe.text_encoder.eval()
        torch.cuda.synchronize(0)
        load_seconds = time.perf_counter() - started
        compile_setup_seconds = None
        if self.settings.compile:
            compile_start = time.perf_counter()
            self._compiled_transformer = torch.compile(
                self.pipe.transformer,
                dynamic=self.settings.compile_strategy == "dynamic",
                mode="default",
            )
            if self.settings.compile_strategy != "hotshape":
                # Both all-shape variants leave guard and recompilation handling
                # to the selected PyTorch compiler mode.
                self.pipe.transformer = self._compiled_transformer
            # Optional debug evidence for the pinned PyTorch version; do not
            # require this private diagnostic to serve a request.
            try:
                from torch._dynamo.utils import counters

                self._compile_counters = counters
            except ImportError:
                pass
            compile_setup_seconds = time.perf_counter() - compile_start
        warmup_start = time.perf_counter()
        warmup = self._generate(warmup_requests(self.settings), warmup=True)
        warmup_seconds = time.perf_counter() - warmup_start
        return BackendInfo(
            actually_loaded_model=True,
            device="cuda:0",
            dtype="bfloat16",
            load_seconds=load_seconds,
            warmup_seconds=warmup_seconds,
            compile_setup_seconds=compile_setup_seconds,
            # Compilation is lazy; this includes first execution, not compiler-only time.
            compile_first_run_seconds=warmup_seconds if self.settings.compile else None,
            versions={
                "torch": str(torch.__version__),
                "torch_cuda": str(torch.version.cuda),
                "diffusers": version("diffusers"),
                "transformers": version("transformers"),
                "accelerate": version("accelerate"),
            },
            gpu=warmup.gpu,
            gpu_name=torch.cuda.get_device_name(0),
            compile_graphs_after_warmup=warmup.compile_graphs,
        )

    def _snapshot(self, start_allocated: int) -> GpuSnapshot:
        cuda = self.torch.cuda
        free, total = cuda.mem_get_info(0)
        return GpuSnapshot(
            free,
            total,
            max(0, cuda.memory_reserved(0) - cuda.memory_allocated(0)),
            start_allocated,
            cuda.max_memory_allocated(0),
            cuda.max_memory_reserved(0),
        )

    def _generate_pngs(self, requests: list[ImageRequest]) -> list[bytes]:
        torch = self.torch
        first = requests[0]
        # A new generator for every image and attempt: batching/retries do not
        # change a request's initial random stream. GPU kernels may still differ.
        generators = [torch.Generator(device="cuda:0").manual_seed(req.seed) for req in requests]
        with torch.inference_mode():
            images = self.pipe(
                prompt=[req.prompt for req in requests],
                generator=generators,
                width=first.width,
                height=first.height,
                num_inference_steps=first.steps,
                guidance_scale=1.0,
                num_images_per_prompt=1,
                max_sequence_length=512,
                output_type="pil",
            ).images
            torch.cuda.synchronize(0)
        if len(images) != len(requests):
            raise RuntimeError("backend returned unexpected output count")
        return [encode_png(image, req) for image, req in zip(images, requests, strict=True)]

    def _compile_route(self, requests: list[ImageRequest]) -> str:
        if self._compiled_transformer is None:
            return "eager"
        if self.settings.compile_strategy != "hotshape":
            return "compiled"
        warmup_shape = self.settings.warmup_width, self.settings.warmup_height, WARMUP_STEPS
        if len(requests) == self.settings.warmup_batch_size and all(
            req.shape == warmup_shape for req in requests
        ):
            return "compiled"
        return "eager_fallback"

    def _graphs(self) -> int | None:
        if self._compile_counters is None:
            return None
        return self._compile_counters.get("stats", {}).get("unique_graphs", 0)

    def generate(self, requests: list[ImageRequest]) -> BatchResult:
        return self._generate(requests, warmup=False)

    def _generate(self, requests: list[ImageRequest], *, warmup: bool) -> BatchResult:
        if self.pipe is None or self.torch is None:
            raise RuntimeError("model not loaded")
        cuda = self.torch.cuda
        cuda.reset_peak_memory_stats(0)
        start_allocated = cuda.memory_allocated(0)
        route = self._compile_route(requests)
        temporary_swap = route == "compiled" and self.settings.compile_strategy == "hotshape"
        eager = self.pipe.transformer
        oom = False
        try:
            if temporary_swap:
                # This is the same model component and the wrapper references its
                # original weights. Avoid rewriting Diffusers config for a
                # process-local, temporary view. The model owner serializes calls.
                object.__setattr__(self.pipe, "transformer", self._compiled_transformer)
            stance = (
                self.torch.compiler.set_stance("eager_on_recompile")
                if temporary_swap and not warmup
                else nullcontext()
            )
            with stance:
                pngs = self._generate_pngs(requests)
        except self.torch.cuda.OutOfMemoryError:
            oom = True
        finally:
            if temporary_swap:
                object.__setattr__(self.pipe, "transformer", eager)
        if oom:
            # Outside the exception handler so its traceback cannot retain tensors.
            gc.collect()
            cuda.empty_cache()
            raise BatchOOM(self._snapshot(start_allocated), route, self._graphs())
        return BatchResult(pngs, self._snapshot(start_allocated), route, self._graphs())

    def close(self) -> None:
        self.pipe = None
        self._compiled_transformer = None
        self._compile_counters = None
        if self.torch is not None and self.torch.cuda.is_available():
            gc.collect()
            self.torch.cuda.empty_cache()
