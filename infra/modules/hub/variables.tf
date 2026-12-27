variable "namespace" {
  description = "User or organization of the Hub that owns the repositories."
  type        = string
}

variable "repositories" {
  description = "Repositories of the Hub, by the directory of projects/ that each one holds."
  type = map(object({
    type    = string
    name    = string
    private = optional(bool, false)
    sdk     = optional(string)
  }))

  validation {
    condition     = alltrue([for r in var.repositories : contains(["model", "dataset", "space"], r.type)])
    error_message = "The type of a repository is model, dataset or space."
  }

  validation {
    condition     = alltrue([for r in var.repositories : (r.type == "space") == (r.sdk != null)])
    error_message = "A Space needs an sdk, and the other repositories have none."
  }

  validation {
    condition     = length(distinct([for r in var.repositories : "${r.type}/${r.name}"])) == length(var.repositories)
    error_message = "Two directories cannot have the same repository."
  }
}
