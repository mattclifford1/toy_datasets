#!/usr/bin/env bash
# Regenerates every results CSV; needs the NIH images cached at 64 and 128 pixels and a GPU.
set -eu
cd "$(dirname "$0")/../.."
for job in "metadata_shortcuts.py" "learnability.py 64 3" "learnability.py 128 3" "shortlist.py" "minority_curve.py"; do
  uv run python -W ignore scripts/chest_xray/$job
done
