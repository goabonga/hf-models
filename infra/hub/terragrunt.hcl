# The repositories of the Hub, as infra/configs/<env>/config.yaml describes them.

locals {
  # Production by default.
  environment = get_env("ENV", "production")
  config      = yamldecode(file("${get_terragrunt_dir()}/../configs/${local.environment}/config.yaml"))
}

terraform {
  source = "${get_terragrunt_dir()}/../modules/hub"
}

# The provider reads its token from HF_TOKEN.
inputs = {
  namespace    = local.config.hub.namespace
  repositories = local.config.hub.repositories
}

remote_state {
  backend = "s3"

  config = {
    bucket = local.config.remote_state.bucket
    key    = "hf-models/${local.environment}/hub/terraform.tfstate"
    region = local.config.remote_state.region
    endpoints = {
      s3 = local.config.remote_state.endpoint
    }

    # The bucket is not on AWS: skip what only AWS answers.
    skip_credentials_validation = true
    skip_region_validation      = true
    skip_requesting_account_id  = true
    skip_metadata_api_check     = true
    skip_s3_checksum            = true
    use_path_style              = true

    # A second run on the same state fails instead of overwriting the first.
    use_lockfile = true
  }

  # The bucket exists already: Terragrunt must not try to create it.
  disable_init = true

  generate = {
    path      = "generated_backend.tf"
    if_exists = "overwrite_terragrunt"
  }
}
