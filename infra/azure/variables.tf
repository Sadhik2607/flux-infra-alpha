variable "enabled" {
  type        = bool
  default     = false
  description = "Set true only for an explicitly approved, billable AKS lab deployment."
}

variable "subscription_id" {
  type        = string
  default     = null
  description = "An approved personal subscription. Never use an employer subscription."
}

variable "region" {
  type    = string
  default = "westus3"
}

variable "name" {
  type    = string
  default = "flux-lab"
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,12}$", var.name))
    error_message = "Use 3–13 lowercase letters, digits, or hyphens, starting with a letter."
  }
}

variable "operator_group_object_ids" {
  type        = set(string)
  default     = []
  description = "Entra group IDs explicitly approved for cluster admin in this lab."
}

variable "kubernetes_version" {
  type    = string
  default = "1.35"
}

variable "gpu_vm_size" {
  type        = string
  default     = "Standard_NC24ads_A100_v4"
  description = "One documented AKS-supported A100 (80 GiB class). Check availability, quota, and rates; not a match for an L4 comparison."
}

variable "gpu_nodes" {
  type        = number
  default     = 0
  description = "0 or 1. No GPU pool is created until set to 1."
  validation {
    condition     = contains([0, 1], var.gpu_nodes)
    error_message = "The lab is capped at one GPU node."
  }
}

variable "enable_evidence_storage" {
  type        = bool
  default     = false
  description = "Provision a private Blob endpoint and storage account; adds fixed and usage charges."
}

variable "enable_container_insights" {
  type        = bool
  default     = false
  description = "Enable Azure Monitor container log agent in addition to AKS platform diagnostics; adds ingestion charges."
}
