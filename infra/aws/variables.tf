variable "enabled" {
  type        = bool
  default     = false
  description = "Set true only for an explicitly approved, billable EKS lab deployment."
}

variable "region" {
  type    = string
  default = "us-west-2"
}

variable "name" {
  type    = string
  default = "flux-lab"
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,20}$", var.name))
    error_message = "Use 3–21 lowercase letters, digits, or hyphens, starting with a letter."
  }
}

variable "expected_account_id" {
  type        = string
  default     = null
  description = "Explicit 12-digit personal AWS account for lab resources. Required when enabled."
  validation {
    condition     = var.expected_account_id == null || can(regex("^[0-9]{12}$", coalesce(var.expected_account_id, "-")))
    error_message = "Must be a 12-digit account ID."
  }
}

variable "operator_arn" {
  type        = string
  default     = null
  description = "An explicitly approved IAM principal granted cluster admin. Use a role ARN, not an STS session ARN."
}

variable "operator_cidrs" {
  type        = list(string)
  default     = []
  description = "Optional operator IPv4 CIDRs for the public Kubernetes API. Empty means private-only."
  validation {
    condition     = alltrue([for value in var.operator_cidrs : can(cidrnetmask(value)) && !endswith(value, "/0")])
    error_message = "Use scoped IPv4 CIDRs. Never use a /0 route."
  }
}

variable "kubernetes_version" {
  type    = string
  default = "1.35"
}

variable "gpu_instance_type" {
  type        = string
  default     = "g6.xlarge"
  description = "One L4 (24 GiB class); verify availability, host driver compatibility, and quota in both chosen AZs."
}

variable "gpu_nodes" {
  type        = number
  default     = 0
  description = "0 or 1 desired GPU nodes. Use 0 between approved tests."
  validation {
    condition     = contains([0, 1], var.gpu_nodes)
    error_message = "The lab is capped at one GPU node."
  }
}
