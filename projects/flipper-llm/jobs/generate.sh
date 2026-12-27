#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris
#
# Runs generate.py next to the server of the larger model, in the image of vLLM.
#
# Usage: generate.sh MODEL...
set -euo pipefail

# The server does not need the token.
env -u HF_TOKEN vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --served-model-name writer --max-model-len 8192 --host 127.0.0.1 --port 8000 > /tmp/vllm.log 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true' EXIT

if ! uv run --frozen --no-default-groups generate.py "$@" --publish; then
  tail -n 50 /tmp/vllm.log >&2
  exit 1
fi
