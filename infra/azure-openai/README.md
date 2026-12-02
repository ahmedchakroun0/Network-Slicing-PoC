# Azure OpenAI deployment

Creates an Azure OpenAI account (Italy North, S0, public network access) in the
existing resource group `Ahmed-PhD`, and one `gpt-4.1-mini` deployment.

## Deploy

```bash
az login                      # pick "Azure for Students"
cd infra/azure-openai
terraform init
terraform plan -out=main.tfplan
terraform apply main.tfplan
```

## Get the endpoint and key

```bash
terraform output -raw endpoint
terraform output -raw api_key
```

## Use it through the LiteLLM gateway

Add to `.env`:

```
AZURE_API_BASE=<endpoint>
AZURE_API_KEY=<api_key>
```

Add under `model_list` in `litellm_config.yaml`:

```yaml
  - model_name: azure-network-slicing-model
    litellm_params:
      model: azure/gpt-4.1-mini
      api_base: os.environ/AZURE_API_BASE
      api_key: os.environ/AZURE_API_KEY
      api_version: "2024-10-21"
```

Set `MODEL_NAME=azure-network-slicing-model` and restart the gateway.

## Remove

```bash
terraform destroy             # the resource group is kept
```

## Notes

- `terraform.tfstate` contains the API key. It is git-ignored; do not share it.
- `gpt-4.1-mini` is marked Legacy and retires on 2027-04-14.
- Usage is billed per token against the student credit.
