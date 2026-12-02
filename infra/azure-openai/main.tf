data "azurerm_resource_group" "this" {
  name = var.resource_group_name
}

# The endpoint subdomain is unique across all of Azure.
resource "random_string" "suffix" {
  length  = 6
  special = false
  upper   = false
}

resource "azurerm_cognitive_account" "openai" {
  name                  = var.account_name
  resource_group_name   = data.azurerm_resource_group.this.name
  location              = var.location
  kind                  = "OpenAI"
  sku_name              = "S0"
  custom_subdomain_name = "${lower(var.account_name)}-${random_string.suffix.result}"

  # "All networks, including the internet, can access this resource."
  public_network_access_enabled = true
}

resource "azurerm_cognitive_deployment" "model" {
  name                 = var.model_name
  cognitive_account_id = azurerm_cognitive_account.openai.id

  model {
    format  = "OpenAI"
    name    = var.model_name
    version = var.model_version
  }

  sku {
    name     = var.deployment_sku
    capacity = var.capacity
  }

  # Keep experiments reproducible: no silent move to a newer model version.
  version_upgrade_option = "NoAutoUpgrade"
}
