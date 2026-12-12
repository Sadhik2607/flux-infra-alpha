data "aws_partition" "current" {}

data "aws_caller_identity" "current" {
  count = var.enabled ? 1 : 0
}

locals {
  enabled = var.enabled ? { lab = true } : {}
  mode    = length(var.operator_cidrs) == 0 ? "private" : "restricted-public"
}

resource "aws_iam_role" "cluster" {
  count = var.enabled ? 1 : 0
  name  = "${var.name}-eks"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "eks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "cluster" {
  count      = var.enabled ? 1 : 0
  role       = aws_iam_role.cluster[0].name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonEKSClusterPolicy"
}

resource "aws_iam_role" "nodes" {
  count = var.enabled ? 1 : 0
  name  = "${var.name}-nodes"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "nodes" {
  for_each = var.enabled ? toset([
    "AmazonEKSWorkerNodePolicy",
    "AmazonEC2ContainerRegistryPullOnly",
  ]) : toset([])
  role       = aws_iam_role.nodes[0].name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/${each.key}"
}

resource "aws_cloudwatch_log_group" "eks" {
  count             = var.enabled ? 1 : 0
  name              = "/aws/eks/${var.name}/cluster"
  retention_in_days = 14
}

resource "aws_eks_cluster" "lab" {
  count    = var.enabled ? 1 : 0
  name     = var.name
  role_arn = aws_iam_role.cluster[0].arn
  version  = var.kubernetes_version

  enabled_cluster_log_types = ["api", "audit", "authenticator", "controllerManager", "scheduler"]

  access_config {
    authentication_mode                         = "API"
    bootstrap_cluster_creator_admin_permissions = false
  }
  upgrade_policy {
    support_type = "STANDARD"
  }
  vpc_config {
    subnet_ids              = [for key in sort(keys(aws_subnet.private)) : aws_subnet.private[key].id]
    endpoint_private_access = true
    endpoint_public_access  = length(var.operator_cidrs) > 0
    public_access_cidrs     = length(var.operator_cidrs) > 0 ? var.operator_cidrs : null
  }

  depends_on = [aws_iam_role_policy_attachment.cluster, aws_cloudwatch_log_group.eks]
  lifecycle {
    precondition {
      condition     = var.expected_account_id != null && data.aws_caller_identity.current[0].account_id == var.expected_account_id
      error_message = "AWS identity must match the explicitly approved personal account ID."
    }
    precondition {
      condition     = can(regex("^arn:[^:]+:iam::[0-9]{12}:role/.+$", coalesce(var.operator_arn, "-")))
      error_message = "An approved IAM operator role ARN is required to avoid an inaccessible cluster."
    }
  }
}

resource "aws_eks_access_entry" "operator" {
  count         = var.enabled ? 1 : 0
  cluster_name  = aws_eks_cluster.lab[0].name
  principal_arn = var.operator_arn
  type          = "STANDARD"
}

resource "aws_eks_access_policy_association" "operator" {
  count         = var.enabled ? 1 : 0
  cluster_name  = aws_eks_cluster.lab[0].name
  principal_arn = aws_eks_access_entry.operator[0].principal_arn
  policy_arn    = "arn:${data.aws_partition.current.partition}:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy"
  access_scope {
    type = "cluster"
  }
}

# IRSA gives CNI permissions to aws-node, not every node or workload.
resource "aws_iam_openid_connect_provider" "lab" {
  count          = var.enabled ? 1 : 0
  client_id_list = ["sts.amazonaws.com"]
  url            = aws_eks_cluster.lab[0].identity[0].oidc[0].issuer
}

resource "aws_iam_role" "vpc_cni" {
  count = var.enabled ? 1 : 0
  name  = "${var.name}-vpc-cni"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = aws_iam_openid_connect_provider.lab[0].arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${trimprefix(aws_iam_openid_connect_provider.lab[0].url, "https://")}:sub" = "system:serviceaccount:kube-system:aws-node"
          "${trimprefix(aws_iam_openid_connect_provider.lab[0].url, "https://")}:aud" = "sts.amazonaws.com"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "vpc_cni" {
  count      = var.enabled ? 1 : 0
  role       = aws_iam_role.vpc_cni[0].name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonEKS_CNI_Policy"
}

resource "aws_eks_addon" "vpc_cni" {
  count                       = var.enabled ? 1 : 0
  cluster_name                = aws_eks_cluster.lab[0].name
  addon_name                  = "vpc-cni"
  service_account_role_arn    = aws_iam_role.vpc_cni[0].arn
  resolve_conflicts_on_create = "OVERWRITE"
  resolve_conflicts_on_update = "OVERWRITE"
  configuration_values        = jsonencode({ enableNetworkPolicy = "true" })
  depends_on                  = [aws_iam_role_policy_attachment.vpc_cni]
}

resource "aws_launch_template" "nodes" {
  for_each    = local.enabled
  name_prefix = "${var.name}-"
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }
  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      encrypted             = true
      delete_on_termination = true
      volume_type           = "gp3"
      volume_size           = 80
    }
  }
  tag_specifications {
    resource_type = "instance"
    tags          = local.tags
  }
  tag_specifications {
    resource_type = "volume"
    tags          = local.tags
  }
}

resource "aws_eks_node_group" "system" {
  count           = var.enabled ? 1 : 0
  cluster_name    = aws_eks_cluster.lab[0].name
  node_group_name = "system"
  node_role_arn   = aws_iam_role.nodes[0].arn
  subnet_ids      = [for key in sort(keys(aws_subnet.private)) : aws_subnet.private[key].id]
  instance_types  = ["m6i.large"]
  ami_type        = "AL2023_x86_64_STANDARD"
  launch_template {
    id      = aws_launch_template.nodes["lab"].id
    version = aws_launch_template.nodes["lab"].latest_version
  }
  scaling_config {
    min_size     = 1
    max_size     = 1
    desired_size = 1
  }
  depends_on = [aws_iam_role_policy_attachment.nodes, aws_eks_addon.vpc_cni, aws_route_table_association.private]
}

resource "aws_eks_node_group" "gpu" {
  count           = var.enabled ? 1 : 0
  cluster_name    = aws_eks_cluster.lab[0].name
  node_group_name = "gpu"
  node_role_arn   = aws_iam_role.nodes[0].arn
  subnet_ids      = [for key in sort(keys(aws_subnet.private)) : aws_subnet.private[key].id]
  instance_types  = [var.gpu_instance_type]
  ami_type        = "AL2023_x86_64_NVIDIA"
  launch_template {
    id      = aws_launch_template.nodes["lab"].id
    version = aws_launch_template.nodes["lab"].latest_version
  }
  scaling_config {
    min_size     = 0
    max_size     = 1
    desired_size = var.gpu_nodes
  }
  labels = { "flux-lab/gpu" = "true" }
  taint {
    key    = "nvidia.com/gpu"
    value  = "true"
    effect = "NO_SCHEDULE"
  }
  depends_on = [aws_eks_node_group.system]
}
