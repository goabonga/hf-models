#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris
#
# Plans infra/hub, and writes in DIR:
#   tfplan        the plan, for the apply
#   plan.txt      what OpenTofu printed
#   changes.json  the address and the actions of each change
#   digest        the SHA-256 of the changes, values included: two plans that would do the same
#                 have the same one
#
# Usage: infra/scripts/plan.sh DIR [option of tofu plan]...
#   ENV                                       a directory of infra/configs/, production by default
#   HF_TOKEN                                  a token that may read the repositories
#   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY  the access to the state
set -euo pipefail

dir=$(realpath "${1:?usage: plan.sh DIR [option of tofu plan]...}")
shift
unit=$(realpath "$(dirname "$0")/../hub")
run=(terragrunt run --non-interactive --no-color --log-level error --tf-forward-stdout
  --working-dir "$unit" --)

if ! "${run[@]}" plan -no-color -input=false -out="$dir/tfplan" "$@" > "$dir/plan.txt" 2>&1; then
  cat "$dir/plan.txt" >&2
  exit 1
fi

# An import and a move are changes too, even when nothing is updated.
changes=$("${run[@]}" show -json "$dir/tfplan" | jq -cS '
  if .errored then error("the plan is incomplete") else . end
  | {
      resources: [
        .resource_changes[]?
        | select(.change.actions != ["no-op"] or .change.importing != null or .previous_address != null)
        | {address, previous_address, change}
      ],
      outputs: ((.output_changes // {}) | with_entries(select(.value.actions != ["no-op"])))
    }')
sha256sum <<< "$changes" | cut -d' ' -f1 > "$dir/digest"
jq '[(.resources[] | {address, actions: .change.actions}),
     (.outputs | to_entries[] | {address: "output.\(.key)", actions: .value.actions})]' \
  <<< "$changes" > "$dir/changes.json"
