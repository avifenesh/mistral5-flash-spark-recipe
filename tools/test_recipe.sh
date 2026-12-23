#!/usr/bin/env bash
# Check this checkout's 41 modules. Default to CPU, even on a Spark.
set -euo pipefail
umask 077
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash tools/test_recipe.sh WORK [NATIVE_FLASH_SNAPSHOT]" >&2
    exit 2
fi
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
work=$(cd -- "$1" && pwd -P)
py=$(<"$work/bin/python.path")
export TMPDIR="$work/scratch" XDG_CACHE_HOME="$work/cache"
export PATH="$work/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export PYTHONPATH="$work/src/recipe:$work/src/engine:$work/bin"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" FLARE_RUN_CUDA_TESTS=0
unset FLARE_MISTRAL5_FLASH_SNAPSHOT FLARE_MISTRAL5_FLASH_INDEX
python3.12 -B "$repo/tools/sources.py" --verify "$work/src"
if [[ $# = 2 ]]; then
    native=$(cd -- "$2" && pwd -P)
    export FLARE_MISTRAL5_FLASH_SNAPSHOT="$native"
    export FLARE_MISTRAL5_FLASH_INDEX="$native/consolidated.safetensors.index.json"
    test -s "$FLARE_MISTRAL5_FLASH_INDEX"
    if [[ -e "$native/params.json" ]] && grep -q '"myron_tp2"' "$native/params.json"; then
        echo "Use Mistral's original checkpoint for native tests." >&2
        exit 2
    fi
    active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$active" ]] || { echo "GPU is already in use." >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES=0 FLARE_RUN_CUDA_TESTS=1
fi
mapfile -t tests < "$repo/measurements/gpu-tests.txt"
cd "$work/src/recipe"
exec "$py" -B -m pytest -q -rs -p no:cacheprovider "${tests[@]}"
