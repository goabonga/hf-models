terraform {
  required_version = ">= 1.10.0"

  required_providers {
    huggingface = {
      source  = "goabonga/huggingface"
      version = "~> 0.1"
    }
  }
}
