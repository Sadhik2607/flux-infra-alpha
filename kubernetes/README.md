# Single-GPU private deployment

The configuration has not been applied to AWS, Azure or a real Kubernetes cluster. Use a leased or existing standalone GPU for primary benchmarks. Kubernetes adds platform cost, scheduling, managed-driver and egress variables without improving rigor.

## Scope and constraints

- One CUDA process, one GPU, one deployment replica. Recreate permits rollout on one GPU and incurs downtime. No autoscaling, internet routability, TLS termination, application auth, checkpoint persistence, or cloud API permissions are claimed. The application is an isolated benchmark service; don't reuse it as a production gateway.
- Node requirement: Linux with an Ampere-or-later NVIDIA device, working driver/container runtime and sufficiently large host RAM, VRAM and disk. The node label must be `flux-lab/gpu=true`; the taint is `nvidia.com/gpu=true:NoSchedule`. The app runs non-root, no service account token, read-only root filesystem. Artifacts are not written to the root.
- The model and compile caches are on an `emptyDir` retained across container restart but not Pod replacement. A first fetch is large; the application only becomes ready after startup and warm-up. The manifest reserves ephemeral capacity so full-cache writes don't eat system disk. Consider a measured pre-staged volume only after validating benchmark behavior.
- Namespace-restricted policy permits labeled benchmark pods and the Prometheus scraper. Requires a CNI that actually enforces `NetworkPolicy` (these Terraform definitions request AWS VPC CNI network policy and Azure Cilium). DNS rules assume CoreDNS's typical labels; verify for other clusters. HTTPS for official weights is permitted excluding IPv4 link-local; that is not domain-based firewall isolation. For an offline run with a pre-staged cache remove the HTTPS rule and set `HF_HUB_OFFLINE=1`.

## Render without connecting to a cluster

```sh
kubectl kustomize kubernetes >/tmp/flux-kubernetes.yaml
kubectl kustomize observability >/tmp/flux-observability.yaml
```

## Enable device plugin and optional exporter (already approved cluster only)

Verify `kubectl config current-context` and the node labels and drivers first. Check `kubectl get nodes -o custom-columns='NODE:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'`. If the provider already reports `nvidia.com/gpu`, skip the device plugin installation. For provider-supplied GPU telemetry, use its documented scrape/collector address rather than deploying a second exporter. The standalone charts need cluster privileges and NVIDIA host access; review rendered manifests before applying, never to a shared cluster.

```sh
helm template nvidia-device-plugin nvidia-device-plugin \
  --repo https://nvidia.github.io/k8s-device-plugin --version 0.20.2 \
  --namespace flux-gpu-system -f kubernetes/nvidia-device-plugin-values.yaml
helm template dcgm-exporter dcgm-exporter \
  --repo https://nvidia.github.io/dcgm-exporter/helm-charts --version 4.8.4 \
  --namespace flux-gpu-system -f kubernetes/dcgm-values.yaml
```

With explicit authorization, replace each `helm template` by `helm upgrade --install` and add `--create-namespace` as needed. Confirm one GPU is allocatable and the exporter Service is `dcgm-exporter` on port 9400. Verify DCGM/host driver compatibility first; inventory/driver setup is a platform task. Never install duplicate GPU management components.

## Deploy the reviewed image and run

```sh
# Set IMAGE explicitly to the freshly scanned, registry-authorized digest.
test -n "$IMAGE" && printf '%s\n' "$IMAGE" | grep -Eq '@sha256:[0-9a-f]{64}$' || exit 1
kubectl apply -k kubernetes
kubectl -n flux-lab set image deployment/flux-lab "api=$IMAGE"
kubectl -n flux-lab scale deployment/flux-lab --replicas=1
kubectl -n flux-lab rollout status deployment/flux-lab --timeout=35m
kubectl -n flux-lab port-forward --address 127.0.0.1 svc/flux-lab 8000:8000
```

In another local terminal call `curl -f http://127.0.0.1:8000/readyz` and `curl -fsS http://127.0.0.1:8000/v1/info`. Re-run the same workload after a single configuration change, not concurrently with a previous policy. To change policy or batch size use `kubectl -n flux-lab set env deployment/flux-lab FLUX_POLICY=fixed FLUX_MAX_BATCH=2`, wait for rollout, then reopen the port-forward if needed. For cold *process* start on warm cache, benchmark the standalone suite; a new K8s Pod's cold cache is a different measurement.

To stop: `kubectl -n flux-lab scale deployment/flux-lab --replicas=0` then remove cloud GPU nodes using the approved Terraform teardown. Pod scale-down alone doesn't stop underlying instance cost.
