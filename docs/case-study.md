# Case study: deciding when to compile FLUX inference

The initial scheduler experiment asked whether batches improved valid-image throughput
enough to justify queueing. The main study asked a narrower question: can we retain
the warm latency benefit without paying to compile a rare shape?

## How we chose what to change

- **Scheduling:** 18 eager CUDA runs at two offered rates returned 999/999 valid
  images. At the high rate, fixed and adaptive dispatch moved steady throughput from
  1.381 to 1.414 and 1.409 images/s; all three missed the predeclared 5 s p95 limit.
  In the first high-rate block, batch-two inference took roughly twice as long as
  batch-one inference. Larger batches did not create enough headroom on this card.
- **Profiling:** five warmed 512² samples per batch size, timed with CUDA events, put
  538 ms of 702 ms median singleton wall time in denoising (about 77%). The text
  encoder and VAE took 63 and 55 ms respectively. Torch profiling identified
  matmul, copy and launch-related activity. Nsight Compute was denied access to
  hardware counters; the data do not establish a memory-bandwidth bottleneck.
- **First compile trial:** in the separate 512², 25-second fixed-batch comparison
  (two repetitions per arm), static compilation dropped p95 from 5.659 to 0.906 s.
  Estimated worker-lifecycle cost per 1,000 successes rose from $0.1941 to $0.2591.
  That 83.9% latency result does not transfer to mixed-size traffic.

See the [original A6000 evidence archive](../results/verified/a6000-verified-evidence.tar.xz.b64)
for raw requests, GPU samples, component profiles and the Nsight failure.

## What changed for the mixed-size experiment

We kept the weights, precision, steps, seeds, inputs and arrival schedules fixed.
The worker selects the already-warmed compiled transformer only for the exact
`(batch, width, height, steps)` tuple. Uncommon tuples take the original eager
module with the same weights. On eligible calls, PyTorch's supported
[`eager_on_recompile` stance](https://docs.pytorch.org/docs/stable/generated/torch.compiler.set_stance.html)
retains a valid warm graph but runs eager on a guard miss. Only the model owner
changes the component reference, so HTTP tasks cannot race over the wrapper.
We compared this against eager, forced-static `dynamic=False`, and supported
symbolic `dynamic=True`, without changing the queue policy or adding replicas.

## Decision

See the [measured results, payback calculation and larger-fleet caveats](../results/compiler-study.md).
Keep estimates separate from the provider bill. Treat the payback projection as a
workload-specific planning tool. Before deployment, replay a longer held-out shape
distribution, verify each latency class and guard-miss rate, and budget the measured
startup on worker replacement. Ahead-of-time artifacts, cross-process compiler cache
reuse and pool-level scaling were outside this study.
