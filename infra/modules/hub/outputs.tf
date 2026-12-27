output "urls" {
  description = "Address of each repository, by its directory."
  value       = { for directory, repository in huggingface_repo.this : directory => repository.url }
}
