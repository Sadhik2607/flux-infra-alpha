# FLUX Inference Efficiency Lab

A reproducible single-GPU experiment: under an identical arrival trace, which scheduler delivers the most valid images within the latency target per dollar of GPU time?

**Evidence status:** see [results](results/README.md). A CPU stub checks application and harness behavior; it does not generate FLUX images or establish GPU performance. Do not use stub output as a speed, quality, reliability-at-scale, or savings claim.

## The constrained experiment

- **Model:** BFL [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), pinned weight revision, four denoising steps, guidance 1.0. Apache-2.0 weights are downloaded separately. No weights or prompts from actual users are included.
- **Control:** one warmed process, one GPU, eager execution, request batches of one. Compare fixed-window compatible batches and adaptive dispatch. Treat compilation as a separate factor and report the startup penalty.
- **Decision rule:** choose a policy only if it increases valid images per GPU-hour without degrading the latency SLO, failure rate or paired quality review. A tie or negative result is a valid outcome.
- **Scope:** one process owns each GPU. This is an independent lab, not affiliated with BFL and not a claim about its internal infrastructure.

## Run it

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
make test
make lint
make smoke
```

Then see the [GPU quick-start](docs/quickstart.md) for pinned dependencies, the benchmark matrix, and raw evidence. [Architecture](docs/architecture.md) explains queue policy and failure boundaries. [Case study](docs/case-study.md) distinguishes measured observations from hypotheses. [Interview notes](docs/interview.md) explain the implementation and the validation still required.

## What is where

| Path | Purpose |
| --- | --- |
| `src/flux_lab/` | HTTP lifecycle, single-worker scheduling, CUDA/stub backends, metrics |
| `benchmarks/` | Open-loop requests, raw evidence, PNG checks, latency and cost summaries |
| `infra/aws/`, `infra/azure/` | Terraform reference configurations; no cloud deployment implied |
| `kubernetes/`, `observability/` | Cluster manifests, Prometheus/Grafana and optional GPU telemetry |
| `tests/`, `.github/workflows/` | Local and CI validation; no infrastructure apply or GPU rental |
