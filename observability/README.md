# FLUX lab dashboard

Prometheus scrapes the service's `/metrics` plus the optional NVIDIA DCGM exporter. Grafana provisions a single-GPU dashboard without Kubernetes API access. It separates queue and batch latency, successful throughput, failures including overload/deadlines, OOM retries, GPU utilization and frame-buffer memory, readiness and optional estimated GPU cost.

## Local Linux (Docker Compose v2)

Launch one service process as in the top-level quick start (port 8000 on loopback). To see device telemetry, run an approved, driver-compatible NVIDIA DCGM exporter on **loopback port 9400** on the same standalone GPU host. The monitoring stack does not start the exporter or acquire a GPU.

```sh
read -rs -p 'Grafana admin password: ' FLUX_GRAFANA_PASSWORD; echo
export FLUX_GRAFANA_PASSWORD
docker compose -f observability/compose.yaml up -d
unset FLUX_GRAFANA_PASSWORD
```

Open Grafana at `http://127.0.0.1:3000` and Prometheus at `http://127.0.0.1:9090/targets`. Use the password you entered and username `admin`. Generate enough requests (at least two scrape intervals) for rates to have samples. Run Compose commands from a trustworthy host only; Docker access is privileged. Stop with `docker compose -f observability/compose.yaml down`; explicitly add `--volumes` only if you intend to delete local measurement history and the Grafana database.

## Kubernetes

Apply only to an approved, disposable cluster after checking its context. Do not expose UI or Prometheus as public services. The chart installer in the [workload runbook](../kubernetes/README.md) is optional and requires separate review of the exporter’s hardware privileges.

```sh
kubectl apply -f observability/namespace.yaml
# Create the password without checking a Secret into Git or passing it on the command line.
(
  set -eu
  umask 077
  p=$(mktemp)
  trap 'rm -f "$p"' EXIT
  openssl rand -base64 24 | tr -d '\n' > "$p"
  kubectl -n flux-observability create secret generic flux-grafana-admin --from-file="password=$p"
)
kubectl apply -k observability
kubectl -n flux-observability port-forward --address 127.0.0.1 svc/flux-grafana 3000:3000
```

Retrieve the administrator password from the private Kubernetes Secret as a verified operator (not a shared terminal). Prometheus can be port-forwarded separately to port 9090 to inspect scrape targets. If a managed exporter uses a different address, change the DCGM target in `prometheus-k8s.yml` and review the regenerated manifest. The configured DCGM Service targets a single GPU node; for more than one GPU host, switch to per-endpoint discovery rather than relying on a load-balanced ClusterIP. Cluster monitoring data uses ephemeral volumes; export evidence separately before deleting them.

## Reading the dashboard

- GPU utilization is the sampled activity reported by DCGM. FB metrics are MiB for device frame-buffer memory, not PyTorch allocator values. A missing exporter leaves those panels empty; check target reachability rather than reporting a zero utilization.
- Latency percentile panels use histogram quantiles across the last five minutes. They are estimates from buckets, not substitutes for client-observed benchmark percentiles. Missing samples show as **No data**, including empty test runs. When exercising the explicit stub locally, every service series is synthetic test traffic; do not use it in a GPU/published result. Keep stub and GPU time series separate.
- The cost panel requires a **positive**, manually entered hourly GPU rate and a reachable DCGM exporter. It computes GPU-only USD/1,000 from the visible five-minute success rate; it omits unobserved setup, idle, and other line items. It is not a cloud bill. The raw benchmark evidence is where actual attributable charges and full wall time are reconciled.
- If queue rises and utilization is high, test batch policy/offer rate under a fixed latency budget. If queue rises with low GPU utilization, check host CPU, file/PNG encoding, warm-up and recovery. Investigate OOM split retries before increasing batch size. Do not infer causality from GPU utilization alone.

Config checks: `promtool check config observability/prometheus-local.yml observability/prometheus-k8s.yml` and `kubectl kustomize observability` from the repository root. The checked-in `flux-lab.json` is generated from `python3 observability/dashboard.py`.
