data "azurerm_resource_group" "this" {
  name = var.resource_group_name
}

# The endpoint subdomain is unique across all of Azure.
resource "random_string" "suffix" {
  length  = 6
  special = false
  upper   = false
}

# One Foundry ("AIServices") account hosts both open-weight models. Its Azure
# name keeps the "-review" suffix it was created with: renaming it would
# recreate the account and change its keys.
resource "azurerm_cognitive_account" "foundry" {
  name                  = "${var.account_name}-review"
  resource_group_name   = data.azurerm_resource_group.this.name
  location              = var.location
  kind                  = "AIServices"
  sku_name              = "S0"
  custom_subdomain_name = "${lower(var.account_name)}-review-${random_string.suffix.result}"

  # "All networks, including the internet, can access this resource."
  public_network_access_enabled = true
}

# Monitoring and the RIC agents.
resource "azurerm_cognitive_deployment" "agents" {
  name                 = var.agents_model_name
  cognitive_account_id = azurerm_cognitive_account.foundry.id

  model {
    format  = "OpenAI-OSS"
    name    = var.agents_model_name
    version = var.agents_model_version
  }

  sku {
    name     = var.deployment_sku
    capacity = var.agents_capacity
  }

  # Keep experiments reproducible: no silent move to a newer model version.
  version_upgrade_option = "NoAutoUpgrade"
}

# The governance review model, from another model family than the agents', so
# the review does not judge reasoning written by the same model.
resource "azurerm_cognitive_deployment" "review_model" {
  name                 = var.reviewer_model_name
  cognitive_account_id = azurerm_cognitive_account.foundry.id

  model {
    format  = "Meta"
    name    = var.reviewer_model_name
    version = var.reviewer_model_version
  }

  sku {
    name     = var.deployment_sku
    capacity = var.reviewer_capacity
  }

  version_upgrade_option = "NoAutoUpgrade"

  # Azure rejects concurrent changes to the deployments of one account.
  depends_on = [azurerm_cognitive_deployment.agents]
}

# Renames only: the existing account and gpt-oss-120b deployment are kept.
moved {
  from = azurerm_cognitive_account.reviewer
  to   = azurerm_cognitive_account.foundry
}

moved {
  from = azurerm_cognitive_deployment.reviewer
  to   = azurerm_cognitive_deployment.agents
}
