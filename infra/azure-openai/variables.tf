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

variable "agents_model_name" {
  description = "Model and deployment name used by the agents"
  type        = string
  default     = "gpt-oss-120b"
}

variable "agents_model_version" {
  description = "Version of the agents' model"
  type        = string
  default     = "1"
}

variable "reviewer_model_name" {
  description = "Model and deployment name of the governance review"
  type        = string
  default     = "Llama-3.3-70B-Instruct"
}

variable "reviewer_model_version" {
  description = "Version of the review model"
  type        = string
  default     = "9"
}

variable "deployment_sku" {
  description = "GlobalStandard is pay per token; prompts may be processed outside the region"
  type        = string
  default     = "GlobalStandard"
}

variable "agents_capacity" {
  description = "Rate limit of the agents' model, thousands of tokens per minute"
  type        = number
  default     = 100
}

variable "reviewer_capacity" {
  description = "Rate limit of the review model, thousands of tokens per minute (quota: 20)"
  type        = number
  default     = 20
}
