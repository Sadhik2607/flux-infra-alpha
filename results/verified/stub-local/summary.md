# Benchmark summary: CPU stub; not a FLUX benchmark

Variants are pooled only within the same offered rate. The JSON report includes each matched block.

| Offered req/s | Variant | Runs | OK / total | OK img/s | p50 ms | p95 ms | p99 ms | Mean sampled GPU % | Peak sampled GPU MiB | Est. USD/1000 OK | Billed USD/1000 OK | Meets test limits |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 12.0 | adaptive | 1 | 12/12 | 12.0000 | 60.99 | 62.66 | 62.66 | — | — | — | — | — |
| 12.0 | fixed | 1 | 12/12 | 12.0000 | 60.88 | 61.72 | 61.72 | — | — | — | — | — |
| 12.0 | sequential | 1 | 12/12 | 12.0000 | 20.65 | 26.81 | 26.81 | — | — | — | — | — |

**Small sample:** fewer than three repeats or 100 successful requests in at least one cell. Treat p99 as exploratory.

Percentiles use nearest rank and refer to successful client HTTP requests. All-status latency, queue time, inference time, retry counts and failures are in JSON.
The client validates every PNG. Matched hashes/deltas are diagnostic only; review retained matched images for prompt fidelity and artifacts. Pixel changes do not establish a quality loss.
Host launch lag and queue admission failures can distort throughput. Review raw JSONL.
Device samples are not allocator peaks, can miss transients, and may include external allocations.
Estimated cost covers the measured worker lifetime at the quoted GPU rate. Billed cost is only shown if an independently attributed invoice amount was supplied. Cold startup, extra warm-up and shutdown are excluded from steady throughput but counted in the estimate.

The first compiled execution includes execution itself. A clean process is not a clean compiler disk cache; note reuse vs a new cache before calling a compilation result cold.
