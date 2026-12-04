# Azure Foundry deployment

One Foundry (`AIServices`) account in Italy North, in the existing resource
group `Ahmed-PhD`, with two open-weight models:

| Role | Model | Rate limit |
|---|---|---|
| Agents | `gpt-oss-120b` | 100k tokens/min |
| Governance review | `Llama-3.3-70B-Instruct` | 20k tokens/min |

## Deploy

```bash
az login                      # pick "Azure for Students"
cd infra/azure-openai
terraform init
terraform plan -out=main.tfplan
terraform apply main.tfplan
```

## Configure

In `.env` (each variable once):

```
MODEL_NAME=azure-network-slicing-model
GOVERNANCE_REVIEW_MODEL=azure-reviewer-model
AZURE_API_BASE=<terraform output -raw endpoint>
AZURE_API_KEY=<terraform output -raw api_key>
```

The gateway entries are in `litellm_config.yaml`. Restart the stack after any
change.

## Remove

```bash
terraform destroy             # the resource group is kept
```

## Notes

- `terraform.tfstate` contains the API key. It is git-ignored; do not share it.
- Both models are billed per token; an idle deployment costs nothing.
- `GlobalStandard` may process prompts outside the region.
