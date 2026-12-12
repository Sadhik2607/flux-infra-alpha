# Case study: does batching reduce cost per successful image?

## Question and hypothesis

Low arrival rates can make a batching window pure waiting. Bursts can make compatible batches amortize some fixed per-invocation overhead. Unbounded batching can instead overload memory, create retries, and make valid images arrive too late. The conjecture is that one memory- and deadline-aware controller improves the throughput/tail trade-off at mixed pressure. It is not yet a GPU result.

## Alternatives and chosen split

- Eager singleton is the control because it removes queue collection and compile as confounders.
- Fixed-window batching is the usual comparison; same maximum batch and compatible shapes. Treat a partly filled batch as normal.
- Adaptive batching keeps the same model, precision, denoising steps and seeds, and changes only dispatch decisions within a hard memory envelope. Measure OOM attempts and their wasted work rather than treating a successful retry as free.
- Compilation is isolated as a second factor. Quantization, attention-kernel changes and model swaps are deliberately excluded from the core comparison. They can affect numerical output or require a separate memory/quality baseline.
- Multi-worker, EKS/AKS and autoscaling are design/configuration work, not a single-GPU benchmark result.

## Evidence and limits

See [the evidence status](../results/README.md). Stub tests verify mechanics such as valid PNG transport, rejection under overload, timeout behavior and report generation. A successful stub run establishes neither useful FLUX output nor CUDA throughput. Leave before/after numbers blank until the raw comparison exists.

For each arm, report successes/attempts, images/sec, successes/GPU-hour, p50/p95/p99 and queue versus compute time, GPU utilization and observed memory, cold startup, compile warm-up, retries and loaned idle GPU time. `cost/success = attributable cost / valid output count`. When zero images succeeded, it is undefined. Report the same metric for outputs also meeting the latency objective. Separate rate-derived estimates from invoices; idle setup and teardown count toward a job-cost denominator.

## How to diagnose a result

If GPU utilization climbs but P95 worsens, separate queue from execution and compare useful goodput. If `nvidia-smi` shows free VRAM but OOM splits occur, account for sampled framebuffer versus per-process peaks and allocator fragmentation, then test a single shape/batch sweep. If cold starts dominate, a stable model cache or ready capacity might outperform a scheduler change. If compile only wins on static shapes, calculate how many images the process must serve before the saving repays compilation time. If neither batching mode wins, keep the simpler scheduler and describe where the experiment rules out meaningful gains.

At fleet scale, calibrate per device/model/shape bucket, confirm admission and fairness, then scale from queue age and goodput. Preserve shutdown semantics when a pod is removed and include cache warm-up and idle GPU hours in the capacity model.
