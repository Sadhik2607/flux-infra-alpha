resource "aws_ecr_repository" "lab" {
  count                = var.enabled ? 1 : 0
  name                 = var.name
  image_tag_mutability = "IMMUTABLE"
  force_delete         = false
  encryption_configuration {
    encryption_type = "AES256"
  }
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_s3_bucket" "evidence" {
  count         = var.enabled ? 1 : 0
  bucket        = "${var.name}-evidence-${data.aws_caller_identity.current[0].account_id}-${var.region}"
  force_destroy = false
}

resource "aws_s3_bucket_public_access_block" "evidence" {
  count                   = var.enabled ? 1 : 0
  bucket                  = aws_s3_bucket.evidence[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "evidence" {
  count  = var.enabled ? 1 : 0
  bucket = aws_s3_bucket.evidence[0].id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "evidence" {
  count  = var.enabled ? 1 : 0
  bucket = aws_s3_bucket.evidence[0].id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_policy" "evidence" {
  count  = var.enabled ? 1 : 0
  bucket = aws_s3_bucket.evidence[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.evidence[0].arn, "${aws_s3_bucket.evidence[0].arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
}

output "lab" {
  value = var.enabled ? {
    cluster_name = aws_eks_cluster.lab[0].name
    api_mode     = local.mode
    ecr_url      = aws_ecr_repository.lab[0].repository_url
    bucket       = aws_s3_bucket.evidence[0].id
    gpu_nodes    = var.gpu_nodes
  } : null
}
