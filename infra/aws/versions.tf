terraform {
  required_version = ">= 1.10, < 2.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "6.25.0"
    }
  }
}
provider "aws" {
  region              = var.region
  allowed_account_ids = var.expected_account_id == null ? null : [var.expected_account_id]
  default_tags {
    tags = local.tags
  }
}
