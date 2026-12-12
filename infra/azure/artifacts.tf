resource "azurerm_container_registry" "lab" {
  count                         = var.enabled ? 1 : 0
  name                          = "${local.resource_suffix}${local.suffix}"
  resource_group_name           = azurerm_resource_group.lab[0].name
  location                      = azurerm_resource_group.lab[0].location
  sku                           = "Basic"
  admin_enabled                 = false
  anonymous_pull_enabled        = false
  public_network_access_enabled = true
  tags                          = local.tags
}

resource "azurerm_role_assignment" "acr_pull" {
  count                = var.enabled ? 1 : 0
  scope                = azurerm_container_registry.lab[0].id
  role_definition_name = "AcrPull"
  principal_id         = azurerm_kubernetes_cluster.lab[0].kubelet_identity[0].object_id
  principal_type       = "ServicePrincipal"
}

resource "azurerm_storage_account" "evidence" {
  count                           = var.enabled && var.enable_evidence_storage ? 1 : 0
  name                            = "${local.resource_suffix}ev${local.suffix}"
  resource_group_name             = azurerm_resource_group.lab[0].name
  location                        = azurerm_resource_group.lab[0].location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  min_tls_version                 = "TLS1_2"
  public_network_access_enabled   = false
  shared_access_key_enabled       = false
  allow_nested_items_to_be_public = false
  default_to_oauth_authentication = true
  tags                            = local.tags
}

resource "azurerm_private_dns_zone" "blob" {
  count               = var.enabled && var.enable_evidence_storage ? 1 : 0
  name                = "privatelink.blob.core.windows.net"
  resource_group_name = azurerm_resource_group.lab[0].name
  tags                = local.tags
}

resource "azurerm_private_dns_zone_virtual_network_link" "blob" {
  count                 = var.enabled && var.enable_evidence_storage ? 1 : 0
  name                  = "${var.name}-blob"
  resource_group_name   = azurerm_resource_group.lab[0].name
  private_dns_zone_name = azurerm_private_dns_zone.blob[0].name
  virtual_network_id    = azurerm_virtual_network.lab[0].id
  tags                  = local.tags
}

resource "azurerm_private_endpoint" "blob" {
  count               = var.enabled && var.enable_evidence_storage ? 1 : 0
  name                = "${var.name}-blob"
  resource_group_name = azurerm_resource_group.lab[0].name
  location            = azurerm_resource_group.lab[0].location
  subnet_id           = azurerm_subnet.endpoints[0].id

  private_service_connection {
    name                           = "${var.name}-blob"
    private_connection_resource_id = azurerm_storage_account.evidence[0].id
    subresource_names              = ["blob"]
    is_manual_connection           = false
  }

  private_dns_zone_group {
    name                 = "blob"
    private_dns_zone_ids = [azurerm_private_dns_zone.blob[0].id]
  }
  tags = local.tags
}

output "lab" {
  value = var.enabled ? {
    resource_group = azurerm_resource_group.lab[0].name
    cluster_name   = azurerm_kubernetes_cluster.lab[0].name
    acr_server     = azurerm_container_registry.lab[0].login_server
    evidence_store = var.enable_evidence_storage ? azurerm_storage_account.evidence[0].name : null
    gpu_nodes      = var.gpu_nodes
  } : null
}
