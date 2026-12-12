# FLUX Inference Efficiency Lab

A single-GPU FLUX serving lab: when does a faster inference path pay for the time it takes to start?

**Start here:** [Four-way mixed-size compiler study](results/compiler-study.md) · [One-page technical brief](docs/technical-brief.pdf) · [Reproduction guide](docs/quickstart.md). The study used a real NVIDIA RTX A6000. CPU stub data is labeled separately.

## The constrained experiment

- **Model:** BFL [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), pinned weight revision, four denoising steps, guidance 1.0. Apache-2.0 weights are downloaded separately. No weights or prompts from actual users are included.
- **Control:** one model owner processes one image at a time. The main study replays identical mixed-resolution traces through eager, always static, always dynamic, and selective compilation. An earlier experiment compared fixed-window and adaptive batching.
- **Decision rule:** report valid images per GPU-hour, startup-inclusive cost, latency, and output checks separately. A latency win is not necessarily a lifecycle savings claim.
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
