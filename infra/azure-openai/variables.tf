variable "subscription_id" {
  description = "Azure for Students subscription"
  type        = string
  default     = "16210144-69b3-4c54-96ac-5fbf0d56ba7d"
}

variable "resource_group_name" {
  description = "Existing resource group (read, never created or destroyed here)"
  type        = string
  default     = "Ahmed-PhD"
}

variable "location" {
  description = "Must be a region allowed by the subscription policy"
  type        = string
  default     = "italynorth"
}

variable "account_name" {
  type    = string
  default = "Network-Slicing-PoC"
}

variable "model_name" {
  type    = string
  default = "gpt-4.1-mini"
}

variable "model_version" {
  type    = string
  default = "2025-04-14"
}

variable "deployment_sku" {
  description = "GlobalStandard is pay per token; prompts may be processed outside the region"
  type        = string
  default     = "GlobalStandard"
}

variable "capacity" {
  description = "Rate limit in thousands of tokens per minute"
  type        = number
  default     = 100
}
