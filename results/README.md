# Results policy

- **Main evidence:** [Four-way compiler report](compiler-study.md), [machine-readable summary](compiler-study.json), and [raw mixed-size evidence bundle](verified/a6000-compiler-study.tar.xz.b64).
- **Earlier exploration:** [A6000 scheduler and fixed-size compile archive](verified/a6000-verified-evidence.tar.xz.b64), including per-stage CUDA-event and Torch-profiler data. This is a different experiment, not another mixed-size repeat.
- **CPU-only baseline:** [Stub logs](verified/stub-local/), 36/36 deterministic non-model PNGs. CI and stub results do not establish GPU performance.

## Repeat the same test

1. Clone the repository on an **exclusive NVIDIA GPU worker** (24 GB Ampere or newer suggested
   for the BF16 4B test at 512 × 512; verify what actually fits). Use the project runtime
   dependencies, run `nvidia-smi`, and download the pinned model snapshot to a writable
   Hugging Face cache outside the repo. The benchmark defaults to offline weights to avoid
   attributing a network download to an optimization. See the project quick start for setup.
2. Run a short one-at-a-time sample before a longer allocation. The benchmark launches one local
   API worker per case, captures its logs, and stops it before running the next. It does not
   start or stop a cloud VM.
3. Compare the same hardware, versions, rates, dimensions, steps, seeds, and prompts. Baseline
   `sequential` is capped at one image. Then test `fixed` and `adaptive`. Repeats randomize case
   order within blocks; seeds differ across repeats, not across cases within a repeat.

```sh
# CPU checks only. This uses deterministic non-model PNGs.
PYTHONPATH=src python -m benchmarks.run --backend stub \
  --rates 12 --seconds 1 --repeats 1 --output results/stub-smoke
python -m benchmarks.report results/stub-smoke

# Real model, paired comparison. Adjust rates after a pilot if this doesn't bracket saturation.
PYTHONPATH=src python -m benchmarks.run --backend cuda \
  --rates 0.5,2 --seconds 90 --repeats 3 --width 512 --height 512 \
  --steps 4 --max-batch 2 --output results/l4
python -m benchmarks.report results/l4
```

Start with a light workload and a near-saturated one. To investigate overload, add a higher rate
to a new run. Do not quietly discard HTTP rejections or retries. If the client is saturated,
its connection pool and scheduling lag may obscure server effects. On an exclusive host with
a saturated baseline, compare absolute success throughput and failure rate first, then check
tail latency at the same offered rate. At low load, batching may delay responses without creating
additional throughput. Choose a latency/failure target before using one of these modes operationally.

To test compilation, add `--compile` and use another result directory. The comparison adds a
fixed-batch compile case. Cold-to-ready includes worker start, model loading and service warm-up.
Compile-first execution includes its first execution, not just compilation. A new process does not
clear the disk cache: note the cache state explicitly. If needed, run isolated processes with a
fresh `TORCHINDUCTOR_CACHE_DIR` before making any cold-compile claim. A fair cold/steady study
can use the same fixed `--precondition N` warm-up workload across all cases.

## Read the evidence

Each experiment keeps the planned prompt/seed/fixed-arrival workload, environment and source
fingerprint in `experiment.json`. Each case retains `run.json` (process timing and settings),
`requests.jsonl`, `service.log`, a final Prometheus scrape and, on CUDA, sampled `gpu.jsonl`.
Only decoded, non-uniform PNGs with the requested dimensions contribute to success throughput.
Image comparisons pair input/seed per repeated block. Review the retained pairs for subject,
color, objects, count, layout and artifacts, recording any delayed/failed cases as well. Pixel
hashes can differ from CUDA rounding differences; they are not a substitute for this review,
and neither exact hashes nor a handful of samples establish broad quality equivalence.

The reporting step generates `summary.json`, `summary.md`, and `comparison.svg`, displays
failed/incomplete cases, and retains paired as well as pooled measurements. Successful-image
latency is separate from all-status latency. Sampled device memory is a lower bound on peaks
between samples and includes other allocations on the GPU. Retry counts are incomplete where
the client did not receive retry headers; inference time includes rework instead of claiming
an isolated retry-time estimate. Treat p99 as exploratory at fewer than 100 valid images per cell.
Repeat data is paired descriptive evidence, not an assumption of independent samples or a
population-level confidence interval.

### Cost policy

- For estimated cost, add **both** `--usd-per-hour` and `--rate-source` to the CUDA run (USD
  rate and source/date). Estimated charge = quoted GPU lease rate × measured worker lifetime.
  The denominator is valid delivered images, not attempts or internal model invocations.
  A zero-success run has an undefined per-success cost, not zero.
- Estimated lifecycle cost includes local cold start, warm-up and shutdown. It does not include
  host boot, between-case idle, cache download before the experiment, storage not included in the configured rate, egress or provider
  rounding. Retain those separately when quoting an **actual** cost.
- Report actual billed cost only with independent attribution evidence. Supply
  `python -m benchmarks.report results/l4 --billed-charges path/to/reviewed-amounts.json`
  with currency USD, non-empty `basis` describing the independent attribution window, and
  `charges` mapping matching run IDs (from `experiment.json`) to nonnegative charges in USD.
  Leave cases unpriced if invoice data cannot be allocated fairly; never duplicate the full
  charge across competing cases. Do not commit invoices, machine/account identifiers or private
  pricing quotes in a public repository. GPU UUIDs are retained raw for provenance; redact
  machine identifiers only in a separately labeled public copy after reviewing the retained logs.

The example latency/failure acceptance limits (5,000 ms p95 and ≤1% failed requests) are
recorded before execution and are configurable with `--p95-limit-ms` and
`--max-failure-fraction`. They are not a production SLA. On CUDA, the JSON report also includes
the process maximum PyTorch allocation (including warmup) when the API exposes it, separate
from sampled device memory. A GPU utilization sample at zero is not evidence that dialing down
the lease would be safe or that the same proportion of the bill is avoidable.
