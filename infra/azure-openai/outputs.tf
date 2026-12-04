output "endpoint" {
  description = "OpenAI-compatible base URL, for both models"
  value       = "https://${azurerm_cognitive_account.foundry.custom_subdomain_name}.openai.azure.com/openai/v1/"
}

output "api_key" {
  value     = azurerm_cognitive_account.foundry.primary_access_key
  sensitive = true
}

output "agents_deployment_name" {
  value = azurerm_cognitive_deployment.agents.name
}

output "reviewer_deployment_name" {
  value = azurerm_cognitive_deployment.review_model.name
}
