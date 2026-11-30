#!/bin/sh
# Download the Needle 3 checkpoint (242 MB, fp16 safetensors) into checkpoints/.
# Uses the `needle` CLI from the Cactus Compute `needle` package.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
if ! command -v needle >/dev/null 2>&1; then
    echo "needle CLI not found; install it first (pip install cactus-needle)" >&2
    echo "or grab needle3.safetensors from Hugging Face (Cactus-Compute/needle3)" >&2
    exit 1
fi
mkdir -p checkpoints
needle download needle3.safetensors --out checkpoints/
echo "done: checkpoints/needle3.safetensors"
