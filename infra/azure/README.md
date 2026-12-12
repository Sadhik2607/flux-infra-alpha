# Azure: private AKS reference lab

**Configuration only.** Terraform is disabled by default. No subscription, cluster, ACR push, log ingestion, quota check or cost result is implied. Prefer the one-host GPU benchmark before incurring AKS costs.

- Private Kubernetes API with local accounts and management-plane Run Command disabled. The operator must reach the private VNet and DNS. Entra-authorized group scopes administration to this lab cluster. The control plane is a user-assigned identity with Network Contributor scoped to the nodes subnet; kubelet gets only AcrPull on this registry. There are no shared keys or cloud tokens in the inference workload.
- Single CPU system node, Azure CNI overlay with Cilium, standard load-balancer egress. No public inference endpoint. The optional Ubuntu GPU node pool defaults off, and starting the full lab alone does not create it. The configured `Standard_NC24ads_A100_v4` is a full 80 GB A100-class node, not a cost or performance match for the AWS L4. Use the same host for each policy comparison, never the two vendors as a controlled performance comparison. Confirm regional availability, full GPU allocation, SKU price, quota and AKS-managed image compatibility.
- ACR Basic uses authenticated public registry endpoints (private endpoints require different cost/architecture), no admin token and no anonymous pull. AKS platform diagnostics route to Azure Monitor Logs with 30-day retention; Container Insights collection is opt-in. Quotas are monitoring inputs, not billing caps. Optional evidence Storage uses private Blob endpoint/DNS, OAuth instead of shared keys, and no public anonymous access. No workload storage access is granted. Only add a scoped Blob Data role to a confirmed evidence uploader if needed.

## Offline validation

From the repository root, no Azure login required:

```sh
terraform -chdir=infra/azure fmt -check
terraform -chdir=infra/azure init -backend=false -input=false
terraform -chdir=infra/azure validate
```

## Opt-in deployment checklist

1. Before any apply, get explicit budget/duration/teardown approval and verify a **personal** subscription with `az account show`. Check exact region patch availability (`az aks get-versions`), SKU availability and quotas, private DNS and reachability, and costs for GPU, CPU, disks, LB IP, ACR, optional Private Link and Azure Monitor Logs. Confirm Azure resource providers are already registered; Terraform doesn't register providers automatically.
2. Prefer locked private Azure Blob state for longer-lived use; local state is for offline review. Set `enabled=true`, `subscription_id`, `operator_group_object_ids`, optional evidence/monitor flags, and leave `gpu_nodes=0` in an untracked local variables file. Review the saved plan before applying it. Use Entra login to retrieve user kubeconfig, never admin credentials; this config assumes an approved route and DNS to the private API. Push to the output ACR login server from a verified ACR push role. Deploy image digest, not a mutable tag.
3. Apply a separately reviewed `gpu_nodes=1` plan before the benchmark. The selected Ubuntu pool presumes AKS supplies its supported NVIDIA driver. If the platform does not already advertise `nvidia.com/gpu`, install the pinned device plugin after checking driver and host runtime. Avoid installing a second exporter/device plugin on AKS-managed GPU pools. See [Kubernetes runbook](../../kubernetes/README.md).

## Teardown

Scale inference to zero, restore `gpu_nodes=0` in the reviewed config, then review and apply removal of the user GPU node pool. This leaves CPU, egress, logs and registries running. Export intended artifacts, vet offboarding with the original state/variables, then review a saved `terraform plan -destroy` and destroy only this lab. Remove diagnostic collection, and verify the AKS managed node resource group, VM scale sets, disks, public IPs, optional private endpoint, ACR, storage and log resources are gone. Never remove unrelated resources to force-delete a nonempty group.

References: [AKS GPU setup](https://learn.microsoft.com/azure/aks/use-nvidia-gpu), [AKS Entra roles](https://learn.microsoft.com/azure/aks/entra-id-authorization), [supported Kubernetes versions](https://learn.microsoft.com/azure/aks/supported-kubernetes-versions), [AKS pricing](https://azure.microsoft.com/pricing/details/kubernetes-service/).
