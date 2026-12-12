"""HTTP contract for the bounded FLUX worker."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from flux_lab.config import Settings
from flux_lab.metrics import Metrics
from flux_lab.model import Backend, CudaBackend, ImageRequest, StubBackend
from flux_lab.scheduler import CANCELLED, TIMEOUT, Failure, Worker, event

MAX_BODY_BYTES = 8192
BODY_READ_TIMEOUT_SECONDS = 5.0


class BodyLimit:
    """Bound allocation even when clients omit Content-Length."""

    def __init__(self, app: ASGIApp, metrics: Metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/v1/images":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        parts = []
        size = 0
        try:
            async with asyncio.timeout(BODY_READ_TIMEOUT_SECONDS):
                while True:
                    chunk = await receive()
                    if chunk["type"] == "http.disconnect":
                        return
                    data = chunk.get("body", b"")
                    size += len(data)
                    if size > MAX_BODY_BYTES:
                        self.metrics.done("invalid", time.perf_counter() - started)
                        await JSONResponse({"detail": "Request body too large"}, status_code=413)(
                            scope, receive, send
                        )
                        return
                    if data:
                        parts.append(data)
                    if not chunk.get("more_body", False):
                        break
        except TimeoutError:
            self.metrics.done("invalid", time.perf_counter() - started)
            await JSONResponse({"detail": "Request body timed out"}, status_code=408)(
                scope, receive, send
            )
            return
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": b"".join(parts), "more_body": False}

        await self.app(scope, replay, send)


async def disconnected(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


def create_app(settings: Settings | None = None, *, backend: Backend | None = None) -> FastAPI:
    options = settings or Settings.from_env()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        model = backend or (
            StubBackend(options) if options.backend == "stub" else CudaBackend(options)
        )
        worker = Worker(options, model, metrics)
        application.state.worker = worker
        worker.start()
        try:
            yield
        finally:
            await worker.stop()

    app = FastAPI(
        title="FLUX Inference Efficiency Lab",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.add_middleware(BodyLimit, metrics=metrics)

    @app.get("/healthz")
    async def health(request: Request):
        worker: Worker = request.app.state.worker
        return JSONResponse(
            {"phase": worker.phase},
            status_code=503 if worker.phase in {"failed", "stopping"} else 200,
        )

    @app.get("/readyz")
    async def ready(request: Request):
        worker: Worker = request.app.state.worker
        return JSONResponse(
            {"ready": worker.ready, "phase": worker.phase},
            status_code=200 if worker.ready else 503,
        )

    @app.get("/v1/info")
    async def info(request: Request):
        worker: Worker = request.app.state.worker
        return worker.info()

    @app.get("/metrics")
    async def prometheus():
        return Response(
            generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, _error: RequestValidationError):
        # FastAPI's default validation response echoes user-provided inputs.
        if request.url.path == "/v1/images":
            metrics.requests.labels("invalid").inc()
        return JSONResponse(
            {"detail": "Invalid image request: check prompt, seed, dimensions, and steps"},
            status_code=422,
        )

    @app.post(
        "/v1/images",
        response_class=Response,
        responses={200: {"content": {"image/png": {}}}},
    )
    async def images(spec: ImageRequest, request: Request):
        worker: Worker = request.app.state.worker
        started = time.perf_counter()
        admission = worker.admit(spec, started)
        if isinstance(admission, Failure):
            metrics.done(admission.outcome, time.perf_counter() - started)
            headers = {"Retry-After": "1"} if admission.code in {429, 503} else None
            return JSONResponse(
                {"detail": admission.message}, status_code=admission.code, headers=headers
            )
        job = admission
        disconnect = asyncio.create_task(disconnected(request))
        try:
            done, _ = await asyncio.wait(
                (job.future, disconnect),
                timeout=max(0.0, job.deadline - time.perf_counter()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if job.future in done:
                outcome = job.future.result()
            else:
                outcome = CANCELLED if disconnect in done else TIMEOUT
                job.future.cancel()
                worker.changed.set()
        except asyncio.CancelledError:
            job.future.cancel()
            worker.changed.set()
            metrics.done("cancelled", time.perf_counter() - started)
            raise
        finally:
            disconnect.cancel()
            with suppress(asyncio.CancelledError):
                await disconnect

        elapsed = time.perf_counter() - started
        headers = {"X-Request-Id": job.id, "Cache-Control": "no-store"}
        if isinstance(outcome, Failure):
            metrics.done(outcome.outcome, elapsed)
            event(
                "request_finished",
                request_id=job.id,
                outcome=outcome.outcome,
                elapsed_ms=round(elapsed * 1000, 3),
                retries=job.retries,
            )
            return JSONResponse(
                {"detail": outcome.message}, status_code=outcome.code, headers=headers
            )
        metrics.done("success", elapsed)
        event(
            "request_finished",
            request_id=job.id,
            outcome="success",
            elapsed_ms=round(elapsed * 1000, 3),
            initial_batch_size=outcome.batch_size,
            retries=outcome.retries,
            compile_route=outcome.compile_route,
        )
        if outcome.compile_route is not None:
            headers["X-Compile-Route"] = outcome.compile_route
        return Response(
            outcome.png,
            media_type="image/png",
            headers={
                **headers,
                "X-Queue-Ms": f"{outcome.queue_ms:.3f}",
                "X-Inference-Ms": f"{outcome.inference_ms:.3f}",
                "X-Retry-Count": str(outcome.retries),
                "X-Batch-Size": str(outcome.batch_size),
            },
        )

    return app


app = create_app()
