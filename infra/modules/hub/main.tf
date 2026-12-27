resource "huggingface_repo" "this" {
  for_each = var.repositories

  namespace = var.namespace
  type      = each.value.type
  name      = each.value.name
  private   = each.value.private
  sdk       = each.value.sdk
}
