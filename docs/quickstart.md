# Reproduce on one NVIDIA GPU

Start on a personal or approved lab machine, never an employer account. Use Linux x86-64, Python 3.12, one dedicated NVIDIA Ampere or newer GPU, a working driver and at least 40 GB free disk for dependencies and model files. Prefer 48 GB VRAM for a first sweep; a 24 GB card may require a lower batch cap. Verify the model fits as a singleton first.

```sh
nvidia-smi
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128
python -m pip install -r requirements-gpu.txt httpx==0.28.1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)'
# Download once, outside the timed service runs. Exclude the redundant single-file weights.
hf download black-forest-labs/FLUX.2-klein-4B \
  --revision c341e7bd1c7f2ce5e87d1dcf47a6330dfae79b92 \
  --exclude 'flux-2-klein-4b.safetensors' '*.jpg'
```

For a rented host, write evidence to its temporary disk and transfer it off securely while it is still running. Don't expose the inference API to the public internet. Never pass a payment token, SSH key or cloud credential into a displayed command, build context, log bundle or README.

Run the CPU smoke first if the checkout is new. Then run the same harness in **CUDA mode**:

```sh
PYTHONPATH=src python -m benchmarks.run --backend cuda \
  --output results/a6000 --rates 0.5,2 --seconds 60 --repeats 3 \
  --width 512 --height 512 --max-batch 2
python -m benchmarks.report results/a6000
```

For published hourly-rate estimates, add `--usd-per-hour` and `--rate-source` at collection time. This is not billed spend. Preserve the GPU model, exact software versions, GPU samples, cold timings, byte/source identity, reports, request JSONL, and generated sample images. Keep policy, rate, input trace, and repetition visible. Never compare stub and CUDA or different hardware as matched arms.

## Interpreting a first run

1. Inspect eager singleton first. Use it to choose one underloaded rate and a second rate near the point where its queue grows. Do not pick a rate purely because one variant wins. Record the selection.
2. Repeat fixed-window and adaptive at those exact rates, seeds and settings. Validate failures, cancellations, refusal responses and valid output count. Inspect paired images before concluding quality is acceptable.
3. For compile as a separate experimental arm, run with `--compile`; inspect the warm-up and first uncached runs, recompiles per shape, and steady-state speed. Do not blend the result with uncompiled runs.
4. A minute per arm is screening, not a tail-latency decision. Collect at least hundreds of completions per arm (ideally at least 1,000 for p99), report raw counts and run-to-run spread, and document instability or an inconclusive result.
5. Export raw evidence before teardown. If rented, confirm that the job is terminated, no attached storage remains billable, and invoice totals match the intended project. Compare cost over the same billing window; don't add estimated and billed charges together.
