# AWS: private EKS reference lab

**Configuration only.** Terraform is disabled by default and no AWS account, cluster, instances, or scan results are claimed. First-run benchmark work should use one GPU host without EKS.

- Two private node subnets; one NAT for simplicity. The shared NAT is a single-AZ dependency and adds hourly and transfer costs. Kubernetes API defaults to private; only a supplied, narrow IPv4 allowlist enables the public control-plane endpoint. Inference never gets a public endpoint.
- One CPU node, zero GPU nodes by default; maximum one on-demand GPU node. The default `g6.xlarge` has a single 24 GB-class L4. Confirm quota, placement and CUDA driver version before spend. System and GPU nodes use EKS AL2023 images, encrypted gp3 roots, IMDSv2 and instance/volume tags.
- Separate cluster and EC2 roles. Only `kube-system/aws-node` can assume the VPC CNI role through OIDC (the role validates issuer, audience and service account). Pull-only ECR access is on the node role, no AWS identity is attached to inference pods. The explicitly named operator principal can administer this lab; do not use that role for the app.
- Private, immutable ECR with scan on push; inspect scan results before using a new image. Separate encrypted S3 evidence bucket, public access blocked, TLS enforced. Workloads get no evidence permissions by default. No S3 endpoint; optional evidence access is an authenticated operator action. CloudWatch audit/API and control-plane logs retain 14 days.

## Offline validation

From the repository root, no AWS credentials required:

```sh
terraform -chdir=infra/aws fmt -check
terraform -chdir=infra/aws init -backend=false -input=false
terraform -chdir=infra/aws validate
```

## Opt-in deployment checklist

1. Get explicit spend, duration and teardown approval. Confirm personal account identity with `aws sts get-caller-identity`, supported Kubernetes 1.35 in the chosen region, L4 quota/availability in both chosen AZs, current prices (control plane, CPU node, GPU, EBS, NAT, ECR, S3 and logs), and reachability from an operator host inside the VPC. Private connectivity is a prerequisite, not provisioned here.
2. Use a private encrypted state backend with locking before long-lived use. The checked-in example defaults to local state for offline validation; never commit state, plans, identity-specific variables or kubeconfig.
3. In an approved personal account, set `enabled=true`, `expected_account_id`, `operator_arn` and `region` in a local variables file, leave `gpu_nodes=0`, generate and review a saved Terraform plan. Apply only the reviewed plan. Update kubeconfig as the named operator from a reachable private network. Push a privately tagged image to the output ECR URL with an authorized push role; deploy by digest.
4. A later reviewed plan with `gpu_nodes=1` starts L4 compute. This is fixed manual capacity, not automatic scale-to-zero or a managed GPU autoscaler. Complete plugin/monitor setup in [Kubernetes runbook](../../kubernetes/README.md). If a new VPC CNI build or endpoint policy changes, verify CNI schema and `aws-node` credentials before inference.

## Teardown

Scale inference to zero and re-plan with `gpu_nodes=0`; verify autoscaling group instances terminated. GPU-off is not free: CPU/control plane, NAT/EIP, storage and logs remain. Export intended evidence. Review artifact inventory and explicitly remove only this lab's ECR images and S3 objects after retention approval; Terraform won't force-delete populated stores. Review `terraform plan -destroy` against the original state/input variables, apply the reviewed destroy plan, then verify no tagged EC2/EBS, NAT/EIP, cluster, ECR, S3 or log resources remain. Do not disable the full lab as a shortcut for pausing GPU spend.

References: [EKS GPU AMIs](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-optimized-ami.html), [device plugin](https://docs.aws.amazon.com/eks/latest/userguide/device-management-nvidia-dra-device-plugin.html), [G6 family](https://aws.amazon.com/ec2/instance-types/g6/), [EKS pricing](https://aws.amazon.com/eks/pricing/).
