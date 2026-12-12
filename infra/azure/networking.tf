data "azurerm_client_config" "current" {
  count = var.enabled ? 1 : 0
}

locals {
  suffix = var.enabled ? substr(sha256(join("/", [
    data.azurerm_client_config.current[0].subscription_id, var.name, var.region
  ])), 0, 9) : ""
  resource_suffix = replace(var.name, "-", "")
  tags = {
    Project   = var.name
    Purpose   = "inference-benchmark"
    Lifecycle = "disposable-lab"
    ManagedBy = "terraform"
  }
}

resource "azurerm_resource_group" "lab" {
  count    = var.enabled ? 1 : 0
  name     = "${var.name}-rg"
  location = var.region
  tags     = local.tags
  lifecycle {
    precondition {
      condition     = can(regex("^[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$", coalesce(var.subscription_id, "-")))
      error_message = "An explicit approved Azure subscription ID is required."
    }
  }
}

resource "azurerm_virtual_network" "lab" {
  count               = var.enabled ? 1 : 0
  name                = "${var.name}-vnet"
  location            = azurerm_resource_group.lab[0].location
  resource_group_name = azurerm_resource_group.lab[0].name
  address_space       = ["10.90.0.0/16"]
  tags                = local.tags
}

resource "azurerm_subnet" "nodes" {
  count                = var.enabled ? 1 : 0
  name                 = "nodes"
  resource_group_name  = azurerm_resource_group.lab[0].name
  virtual_network_name = azurerm_virtual_network.lab[0].name
  address_prefixes     = ["10.90.16.0/20"]
}

resource "azurerm_subnet" "endpoints" {
  count                = var.enabled && var.enable_evidence_storage ? 1 : 0
  name                 = "endpoints"
  resource_group_name  = azurerm_resource_group.lab[0].name
  virtual_network_name = azurerm_virtual_network.lab[0].name
  address_prefixes     = ["10.90.32.0/24"]
}
