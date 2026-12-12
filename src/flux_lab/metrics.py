"""Bounded-cardinality local Prometheus telemetry."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.10, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 60, 120, 300)


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry(auto_describe=True)
        k = {"registry": self.registry}
        self.requests = Counter("flux_requests_total", "Finished API requests", ["outcome"], **k)
        self.request_duration = Histogram(
            "flux_request_duration_seconds",
            "Server-side request duration from admission attempt to response",
            ["outcome"],
            buckets=LATENCY_BUCKETS,
            **k,
        )
        self.queue_wait = Histogram(
            "flux_queue_wait_seconds",
            "Queue time of dispatched requests in seconds",
            buckets=LATENCY_BUCKETS,
            **k,
        )
        self.batch_duration = Histogram(
            "flux_batch_duration_seconds",
            "One backend attempt including synchronization and output encoding",
            ["status"],
            buckets=LATENCY_BUCKETS,
            **k,
        )
        self.batch_size = Histogram(
            "flux_batch_size",
            "Images in each scheduled batch before any OOM split",
            buckets=(1, 2, 3, 4, 6, 8, 12, 16),
            **k,
        )
        self.queue_depth = Gauge("flux_queue_depth", "Waiting requests, excluding active work", **k)
        self.active = Gauge("flux_active_batch_images", "Active initial batch size", **k)
        self.retries = Counter(
            "flux_retries_total", "Model retry attempts per image", ["reason"], **k
        )
        self.suppressed_splits = Counter(
            "flux_oom_split_suppressed_total",
            "OOM split batches suppressed by the global retry cooldown",
            **k,
        )
        self.compile_routes = Counter(
            "flux_compile_route_batches_total",
            "CUDA dispatches ending in success or OOM by selected transformer route; excludes warmup",
            ["route"],
            **k,
        )
        self.recoveries = Counter("flux_worker_restarts_total", "Worker recovery attempts", **k)
        self.ready = Gauge("flux_worker_ready", "Whether the model can admit requests", **k)
        self.free = Gauge(
            "flux_cuda_free_bytes", "CUDA global free bytes after the latest batch", **k
        )
        self.total = Gauge("flux_cuda_total_bytes", "CUDA device memory bytes", **k)
        self.peak = Gauge(
            "flux_cuda_peak_allocated_bytes",
            "Peak PyTorch allocated bytes for the latest backend attempt",
            **k,
        )

    def done(self, outcome: str, seconds: float) -> None:
        self.requests.labels(outcome).inc()
        self.request_duration.labels(outcome).observe(max(0.0, seconds))
