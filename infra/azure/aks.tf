resource "azurerm_user_assigned_identity" "control_plane" {
  count               = var.enabled ? 1 : 0
  name                = "${var.name}-aks-control-plane"
  resource_group_name = azurerm_resource_group.lab[0].name
  location            = azurerm_resource_group.lab[0].location
  tags                = local.tags
}

resource "azurerm_role_assignment" "control_plane_subnet" {
  count                = var.enabled ? 1 : 0
  scope                = azurerm_subnet.nodes[0].id
  role_definition_name = "Network Contributor"
  principal_id         = azurerm_user_assigned_identity.control_plane[0].principal_id
  principal_type       = "ServicePrincipal"
}

resource "azurerm_log_analytics_workspace" "lab" {
  count               = var.enabled ? 1 : 0
  name                = "${var.name}-${local.suffix}-law"
  resource_group_name = azurerm_resource_group.lab[0].name
  location            = azurerm_resource_group.lab[0].location
  sku                 = "PerGB2018"
  retention_in_days   = 30
  daily_quota_gb      = 1
  tags                = local.tags
}

resource "azurerm_kubernetes_cluster" "lab" {
  count                               = var.enabled ? 1 : 0
  name                                = var.name
  resource_group_name                 = azurerm_resource_group.lab[0].name
  location                            = azurerm_resource_group.lab[0].location
  node_resource_group                 = "${var.name}-nodes-${local.suffix}"
  dns_prefix                          = "${var.name}-${local.suffix}"
  kubernetes_version                  = var.kubernetes_version
  automatic_upgrade_channel           = "patch"
  node_os_upgrade_channel             = "NodeImage"
  sku_tier                            = "Free"
  run_command_enabled                 = false
  private_cluster_enabled             = true
  private_cluster_public_fqdn_enabled = false
  local_account_disabled              = true
  role_based_access_control_enabled   = true
  oidc_issuer_enabled                 = true
  workload_identity_enabled           = true
  tags                                = local.tags

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.control_plane[0].id]
  }

  azure_active_directory_role_based_access_control {
    tenant_id              = data.azurerm_client_config.current[0].tenant_id
    azure_rbac_enabled     = true
    admin_group_object_ids = tolist(var.operator_group_object_ids)
  }

  default_node_pool {
    name                        = "system"
    node_count                  = 1
    vm_size                     = "Standard_D4ds_v5"
    os_sku                      = "Ubuntu"
    os_disk_size_gb             = 80
    vnet_subnet_id              = azurerm_subnet.nodes[0].id
    temporary_name_for_rotation = "sysrotate"
    tags                        = local.tags
  }

  network_profile {
    network_plugin      = "azure"
    network_plugin_mode = "overlay"
    network_data_plane  = "cilium"
    network_policy      = "cilium"
    load_balancer_sku   = "standard"
    outbound_type       = "loadBalancer"
    pod_cidr            = "10.244.0.0/16"
    service_cidr        = "10.30.0.0/16"
    dns_service_ip      = "10.30.0.10"
  }

  dynamic "oms_agent" {
    for_each = var.enable_container_insights ? [1] : []
    content {
      log_analytics_workspace_id      = azurerm_log_analytics_workspace.lab[0].id
      msi_auth_for_monitoring_enabled = true
    }
  }

  lifecycle {
    precondition {
      condition     = length(var.operator_group_object_ids) > 0
      error_message = "Supply at least one authorized Entra operator group."
    }
  }

  depends_on = [azurerm_role_assignment.control_plane_subnet]
}

resource "azurerm_monitor_diagnostic_setting" "aks" {
  count                          = var.enabled ? 1 : 0
  name                           = "${var.name}-aks-audit"
  target_resource_id             = azurerm_kubernetes_cluster.lab[0].id
  log_analytics_workspace_id     = azurerm_log_analytics_workspace.lab[0].id
  log_analytics_destination_type = "Dedicated"
  enabled_log {
    category = "kube-audit-admin"
  }
  enabled_log {
    category = "kube-apiserver"
  }
}

resource "azurerm_kubernetes_cluster_node_pool" "gpu" {
  count                       = var.enabled && var.gpu_nodes == 1 ? 1 : 0
  name                        = "gpu"
  kubernetes_cluster_id       = azurerm_kubernetes_cluster.lab[0].id
  vm_size                     = var.gpu_vm_size
  os_sku                      = "Ubuntu"
  os_disk_size_gb             = 120
  vnet_subnet_id              = azurerm_subnet.nodes[0].id
  mode                        = "User"
  node_count                  = 1
  temporary_name_for_rotation = "gpurotate"
  node_labels                 = { "flux-lab/gpu" = "true" }
  node_taints                 = ["nvidia.com/gpu=true:NoSchedule"]
  tags                        = local.tags
}

resource "azurerm_role_assignment" "operator_kubeconfig" {
  for_each             = var.enabled ? var.operator_group_object_ids : toset([])
  scope                = azurerm_kubernetes_cluster.lab[0].id
  role_definition_name = "Azure Kubernetes Service Cluster User Role"
  principal_id         = each.key
  principal_type       = "Group"
}

resource "azurerm_role_assignment" "operator" {
  for_each             = var.enabled ? var.operator_group_object_ids : toset([])
  scope                = azurerm_kubernetes_cluster.lab[0].id
  role_definition_name = "Azure Kubernetes Service RBAC Cluster Admin"
  principal_id         = each.key
  principal_type       = "Group"
}
