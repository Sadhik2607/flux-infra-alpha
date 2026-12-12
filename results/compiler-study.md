# FLUX mixed-size inference: selective vs always compile

Single NVIDIA RTX A6000, four strategies, paired seeds and arrival traces. This
is a serving and lifecycle-cost experiment, not a report about BFL's own stack.

## Exact setup

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A6000 (Ampere, 48 GB advertised; 46,068 MiB reported by `nvidia-smi`) |
| Provider rate | Runpod Secure Cloud, US$0.69 per GPU-hour; modeled US$0.701111/h including prorated 80 GB ephemeral disk |
| Driver and framework | NVIDIA 595.112.07; PyTorch 2.9.1+cu128; CUDA 12.8; Diffusers 0.37.1; Python 3.12.3 |
| Model | [FLUX.2 [klein] 4B, official Apache-2.0 checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/c341e7bd1c7f2ce5e87d1dcf47a6330dfae79b92), revision `c341e7bd1c7f2ce5e87d1dcf47a6330dfae79b92` |
| Inference | BF16, four denoising steps, guidance 1.0, tokenizer max length 512; one image/request, one model owner, no batching and no prompt cache |
| Design | Four paired blocks (seeds 431700–431703). Each of four arms sees the same 40 distinct prompts and seeds, same open-loop normalized burst schedule, 30 × 512² + 10 × 768×512, 1.25 offered req/s for 32 s, four requests per burst |
| Startup | New process and compiler cache per compiled arm, shared local model snapshot. One built-in 512² warm-up generation then 12 same-prefix concurrent preconditioning requests (nine 512², three 768×512) before timing the steady window |
| Source | [The exact execution commit](https://github.com/Sadhik2607/flux-infra-alpha/tree/096d21fc343e6daf4282eaf2a6cd4134b641d359); [analysis code](../benchmarks/study_report.py); [test driver](../benchmarks/study.sh) |

Always-static wraps the denoising transformer with `torch.compile(dynamic=False)`;
always-dynamic uses `dynamic=True`. Selective compiles only the warmed tuple
`(1, 512, 512, 4)`, routes other inputs to the original eager transformer with
the same weights, and uses [`eager_on_recompile`](https://docs.pytorch.org/docs/stable/generated/torch.compiler.set_stance.html)
to avoid compiling a guard miss on the request path. Text encoding and VAE
remain eager. The case study explains the [CUDA-event profiling evidence and
why this policy was chosen](../docs/case-study.md).

## What was measured

Latency is client round trip for valid responses, pooled over matched blocks
with nearest-rank percentiles. P99 is descriptive at this sample size. Warm
throughput is valid images per offered window plus any drain. A valid response
is HTTP 200 and a decoded, non-uniform PNG at the requested dimensions.

The **steady** cost is the rate times that warm wall time per valid timed image.
The **worker lifecycle** cost also counts process startup, cache-local model load,
warm-up, 12 precondition requests, and worker shutdown, with the same denominator.
Both are estimates. They exclude provider boot, initial model download,
between-trial idle, and provider billing rounding. The provider bill for the
whole project is not an invoice for any one strategy.

### Result

**Hot-shape routing lowered pooled P95 from 7.073 s to 4.530 s (36.0%) and
improved steady valid-image throughput by 6.7% versus eager**, with 160/160
valid results and no observed retries. It cost **24.2% less than always-static**
and **33.4% less than always-dynamic** when startup was included. Eager still
had the lowest lifecycle cost: selective was **45.3% more expensive than eager**
over these short trials. Neither the earlier single-size 83.9% P95 result nor this
study establishes fleet-wide savings.

![P95 and modeled cost by arm](compiler-study.svg)

| Arm | Valid | P50 (s) | P95 (s) | P99 (s) | Images/s | Valid/GPU-hour | Est. USD/image steady | Est. USD/image lifecycle | Steady / all-phase VRAM peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Eager | 160/160 | 2.924 | 7.073 | 8.379 | 1.133 | 4077.3 | 0.00017195 | 0.00027827 | 17447 / 17447 |
| Always static | 157/160 | 1.910 | 3.591 | 4.136 | 1.199 | 4315.4 | 0.00016247 | 0.00053349 | 17678 / 17678 |
| Always dynamic | 158/160 | 1.941 | 3.688 | 4.238 | 1.205 | 4339.4 | 0.00016157 | 0.00060711 | 17411 / 17678 |
| Hot-shape only | 160/160 | 2.215 | 4.530 | 5.582 | 1.208 | 4348.5 | 0.00016123 | 0.00040430 | 17411 / 17411 |

Estimated steady / lifecycle USD per 1,000 successes: eager **0.172 / 0.278**;
always static **0.162 / 0.533**; always dynamic **0.162 / 0.607**;
hot-shape only **0.161 / 0.404**. Sampled steady device peaks are lower bounds
between samples; all four recorded essentially the same 16,218 MiB maximum
PyTorch allocation. The device-memory differences do not establish a large
memory win.

**Repetition check:** hot-shape P95 improved in all four paired blocks. Per-block
ranges were 4.51–7.80 s (eager), 2.95–4.14 s (static), 2.95–4.24 s (dynamic)
and 3.40–5.32 s (hot-shape). At the harness's pooled 5 s P95 / ≤1% failure gate,
only hot-shape passed both, but it missed 5 s in one repeat. On the 157 input pairs
where every arm succeeded, P95 was 7.144 / 3.591 / 3.688 / 4.643 s (eager /
static / dynamic / hot-shape). The rank order is unchanged when failures cannot
change the sample mix.

## Cold startup, recompilation, and break-even

| Arm | Cold to ready (median s) | Precondition (median s) | First warmup execution (median s) | Startup delta vs eager (median paired s) | Measured trace break-even (images) | Projected saturated break-even (images) |
|---|---:|---:|---:|---:|---:|---:|
| Eager | 11.36 | 9.48 | n/a | 0.00 | control | control |
| Always static | 39.74 | 33.41 | 28.15 | 52.36 | 1075 | not estimated |
| Always dynamic | 81.01 | 7.76 | 69.39 | 67.90 | 1274 | not estimated |
| Hot-shape only | 39.72 | 8.21 | 28.19 | 27.08 | 492 | 274 |

Warm-up execution time includes the first inference, not just compiler work.
Relative to paired eager warm-up, median incremental first execution was
**27.0 s** for static, **68.2 s** for dynamic and **27.1 s** for hot-shape. Model
loading was about 10 seconds and creating the compile wrapper about 1.2 seconds.
The extra static cost arrived when the 768×512 requests ran during preconditioning.
The graph counter went **1→2 in all four static repeats**; both dynamic and
hot-shape stayed **1→1 in all four repeats**. Dynamic reused a single observed
graph across the two sizes but paid a larger initial capture/codegen bill.
Hot-shape handled 120 requests on the warm wrapper and 40 on eager fallback.
A route indicates wrapper selection, not that every operation ran in a compiled
kernel.

At a common hourly rate, break-even is
`ceil(median paired extra ready-and-precondition seconds / steady seconds saved per valid image)`.
Selective's denominator was **0.05506 s/success**, yielding **492 valid images**
as an extrapolation from the measured short trace. This was not observed at 492
requests. Small drain-time differences on a 32-second test can materially affect
the threshold. The second denominator uses mean observed single-image server
execution, **0.7853 s eager vs 0.6861 s selective**: **274** requests under a
hypothetical continuously busy GPU and the same shape mix. It is not a measured
saturated load test. We did not estimate that saturation threshold for the two
arms with failed responses. Cold starts more frequent than these thresholds or
substantial fixed idle periods favor keeping eager unless tail latency matters
more than cost.

## Output quality and reliability

All 635 successful timed responses were decoded and dimension-checked.
Selective's 40 uncommon-size generations were pixel-identical to eager. The
120 hot-shape pairs were not bit-identical. In 24 retained full-resolution
pairs per compiled variant, selective's median / worst RGB mean absolute
difference was **0.95 / 8.93 on a 0–255 scale**. A visual check of
[eight matched scenes across both resolutions](verified/paired-contact-sheet.jpg)
found the same subjects, counts, layout and color in the thumbnails, with small
texture/detail differences. This is limited output validation, not a human
preference benchmark or proof of parity across all prompts.

- Eager **160/160**; hot-shape **160/160**; static **157/160**; dynamic **158/160**.
  The five failures were HTTP client read errors with no response and no matching
  completed server events reflected in the run counts. They were counted as
  failures and were not retried. The cause was not isolated; this does not
  establish a compiler crash or a CUDA OOM.
- All **192/192** precondition requests completed, separately from the
  640 timed attempts. No worker restarts or server-reported retries were observed.

| Arm | Exact RGB vs eager | Retained paired originals | RGB MAE median / max (0–255) | Failures | Reported retries |
|---|---:|---:|---:|---:|---:|
| Eager | control | control | n/a | 0 | 0 |
| Always static | 0/157 | 24 | 1.491 / 8.934 | 3 | 0 |
| Always dynamic | 0/158 | 24 | 1.381 / 8.831 | 2 | 0 |
| Hot-shape only | 40/160 | 24 | 0.952 / 8.934 | 0 | 0 |

| Arm | Total steady / allocated (s) | GPU util mean sample (%) | Torch peak (MiB) | Queue P95 / inference P95 (ms) | Routes | graphs ready → final by block |
|---|---:|---:|---:|---:|---|---|
| Eager | 141.27 / 228.61 | 79.2 | 16218 | 6341 / 997 | eager: 160 | n/a |
| Always static | 130.97 / 430.07 | 68.9 | 16218 | 2900 / 819 | compiled: 157, unreported: 3 | 1→2, 1→2, 1→2, 1→2 |
| Always dynamic | 131.08 / 492.54 | 68.4 | 16218 | 2920 / 819 | compiled: 158, unreported: 2 | 1→1, 1→1, 1→1, 1→1 |
| Hot-shape only | 132.46 / 332.15 | 74.3 | 16218 | 3828 / 990 | compiled: 120, eager_fallback: 40 | 1→1, 1→1, 1→1, 1→1 |

## Actual usage and teardown

Runpod showed **US$0.76 in consumed account credit at closeout** (US$10.00
funded, US$9.24 remaining; display rounded to cents). This includes setup,
all A6000 investigations, storage and the brief L40 setup; the current-day
itemized resource charges were not independently available in Billing Explorer.
It is not attributed per benchmark arm. No L40 comparative measurements were
made. Both paid pods were terminated, Runpod showed **$0.000/h** active
spend, and the temporary scoped project key was revoked.

## What is implemented, tested, and not tested

| State | Evidence |
|---|---|
| Implemented and real-GPU tested | Eager, always-static, always-dynamic and selective routing; pinned FLUX HTTP inference, warm-up, mixed-size reproducible workload, PNG checks, raw logs and graph counts, timings and sampled device telemetry. |
| Implemented and CPU/synthetic-tested | Queue limits, overload, timeouts, bounded OOM split and cooldown, worker restart/readiness, shutdown/drain, routing fallback, trace/accounting validation. 47 local tests passed. |
| CI verified | [GitHub Actions #48931772240](https://github.com/Sadhik2607/flux-infra-alpha/actions/runs/48931772240): Python lint/tests/stub and dependency advisory audit, AWS/Azure Terraform configuration validation, CPU container build and smoke plus Trivy scan. Optional GPU image build was skipped. |
| Configuration only | EKS/AKS and GPU infrastructure reference files, Kubernetes and dashboard configuration; no AWS/Azure deployments, no GPU exporter validation on this run. |
| Not measured | GPU faults in this real run, a second architecture, long-lived saturation or autoscaling, true traffic distribution, full image-quality equivalence, production SLO. Nsight hardware counters were unavailable; no bandwidth attribution. |

## Independently verify

- [Exact raw archive](https://github.com/Sadhik2607/flux-infra-alpha/blob/7c92dbbcc03fb6de816a8b0429af9048fc195e7d/results/verified/a6000-compiler-study.tar.xz.b64), [machine-readable aggregation](compiler-study.json),
  [paired output contact sheet](verified/paired-contact-sheet.jpg) and
  [technical brief](../docs/technical-brief.pdf).
- The archive contains all 16 manifests, raw requests, sampled GPU metrics,
  service logs, per-run Prometheus snapshots and retained-image differences.
  Credentials and identifiers are excluded; raw PNGs and transient caches
  are not bundled. The paired JPEG is derived from retained original PNGs.

```sh
curl -fsSL https://raw.githubusercontent.com/Sadhik2607/flux-infra-alpha/7c92dbbcc03fb6de816a8b0429af9048fc195e7d/results/verified/a6000-compiler-study.tar.xz.b64 \
  | base64 -d > compiler-study.tar.xz
echo '477fe19162bd4fa0e38950a4ce6e8ec8a47eeb34c2a4f10e6d5d3aa706ba7644  compiler-study.tar.xz' | sha256sum -c -
tar -xJf compiler-study.tar.xz
python -m benchmarks.study_report targeted-evidence --out rebuilt.json
```

See the [GPU quick-start](../docs/quickstart.md) to repeat the experiment.
