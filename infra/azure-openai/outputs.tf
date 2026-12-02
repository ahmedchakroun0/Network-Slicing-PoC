output "endpoint" {
  value = azurerm_cognitive_account.openai.endpoint
}

output "deployment_name" {
  value = azurerm_cognitive_deployment.model.name
}

output "api_key" {
  value     = azurerm_cognitive_account.openai.primary_access_key
  sensitive = true
}
