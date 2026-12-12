# Architecture and failure boundaries

```mermaid
flowchart LR
    B[Seeded open-loop benchmark] -->|prompt, seed, shape, steps| A[FastAPI: validate and admit]
    A -->|Queue full: 429/503; deadline: timeout| Q[Bounded in-memory FIFO]
    Q --> C[One scheduler: sequential, fixed or adaptive]
    C -->|Compatible requests only| W[One process owns one CUDA device]
    W -->|PNG and timing headers| B
    W -->|Counters and histograms| P[Prometheus]
    Q --> P
    D[NVIDIA DCGM exporter] --> P
    P --> G[Grafana]
    B --> J[JSONL + metadata + review samples]
```

The single worker serializes calls to the pipeline. Threads giving HTTP handlers concurrency are not multiple parallel CUDA workers. A bounded queue sheds overload instead of letting live objects and deadlines accumulate indefinitely. The service needs to validate JSON and dimensions before scheduling. Cluster deployments are internal by default: admission/authentication, policy/moderation, abuse limits and quota control must be reviewed separately before opening an endpoint publicly.

An adaptive cap must use free memory conservatively. Total free bytes are not allocator guarantees. Model resident weights, runtime workspace, PyTorch-reserved memory, shape specialization, and concurrent GPU processes matter. A conservative scheduler compares compatible work under a time/size limit; it can land at batch size one. A CUDA OOM is retried only by splitting an eligible batch with a bound, not by feeding a failing job into the same queue. Unknown device faults should fail readiness rather than treating CUDA state as healthy. No exactly-once or multi-replica idempotency claim: an HTTP disconnect after work starts can still consume GPU time.

Kubernetes requests one device using the NVIDIA device plugin. Multiple replicas are a separate experiment and need independent warm-up, traffic distribution and mixed-load evaluation. Terraform describes reference infrastructure, not the measured benchmark environment.
