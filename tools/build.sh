#!/usr/bin/env bash
# Compile the reader and the Python preparation extension outside the pinned trees.
set -euo pipefail
umask 077
if [[ $# != 1 || $(uname -sm) != 'Linux aarch64' ]]; then
    echo 'Usage on a DGX Spark: bash tools/build.sh WORK' >&2
    exit 2
fi
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
mkdir -p -- "$1"
work=$(cd -- "$1" && pwd -P)
mkdir -p "$work"/{bin,build,scratch}
export TMPDIR="$work/scratch" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
# Fix the build date embedded in libjpeg-turbo to the reader build on 2026-12-20.
export TZ=UTC SOURCE_DATE_EPOCH=1797724800
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
unset PYTHONPATH
if [[ -d "$work/src" ]]; then
    python3.12 "$repo/tools/sources.py" --verify "$work/src"
else
    python3.12 "$repo/tools/sources.py" "$work/src"
fi
if [[ -n "${FLASH_PYTHON:-}" ]]; then
    [[ "$FLASH_PYTHON" = /* && -x "$FLASH_PYTHON" ]] || { echo "Set FLASH_PYTHON to an absolute executable path." >&2; exit 2; }
    py=$FLASH_PYTHON
else
    py="$work/venv/bin/python"
    if [[ ! -x "$py" ]]; then
        uv venv --python 3.12.13 "$work/venv"
    fi
    uv pip install --python "$py" --no-deps --default-index https://download.pytorch.org/whl/cu132 -r "$repo/requirements-cu132.txt"
    uv pip install --python "$py" --no-deps -r "$repo/requirements-spark.txt"
    fi_rev=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["upstream"]["fi"]["commit"])' "$repo/sources.json")
    BUILD_NVEP=0 FLASHINFER_BUILD_NO_PIP=1 uv pip install --python "$py" --no-deps \
        "flashinfer-python @ git+https://github.com/local-inference-lab/flashinfer.git@$fi_rev"
fi
"$py" "$repo/tools/environment.py"
# Prefer the protoc bundled with this PyTorch build unless the caller chose one.
if [[ -z "${PROTOC:-}" ]]; then
    protoc=$("$py" -c 'from importlib.metadata import distribution; print(distribution("torch").locate_file("torch/bin/protoc"))')
    if [[ -x "$protoc" ]]; then
        export PROTOC="$protoc"
    elif ! command -v protoc >/dev/null; then
        echo 'Install protoc or set PROTOC to its absolute path.' >&2
        exit 1
    fi
fi
"${PROTOC:-protoc}" --version
export PYO3_PYTHON="$py" CARGO_TARGET_DIR="$work/build"
cd "$work/src/engine"
cargo build --locked --release --manifest-path flare-cli/Cargo.toml --features roce --bin flare
# The measured binding linked the distribution's static OpenSSL archives.
ssl_lib=$(pkg-config --variable=libdir openssl)
ssl_include=$(pkg-config --variable=includedir openssl)
for file in "$ssl_lib/libssl.a" "$ssl_lib/libcrypto.a" "$ssl_include/openssl/ssl.h"; do
    [[ -r "$file" ]] || { echo "Missing OpenSSL development file: $file" >&2; exit 1; }
done
OPENSSL_STATIC=1 OPENSSL_LIB_DIR="$ssl_lib" OPENSSL_INCLUDE_DIR="$ssl_include" \
    cargo build --locked --release --manifest-path heliopause/Cargo.toml --features qualification,extension-module
install -m 700 "$work/build/release/flare" "$work/bin/flare"
install -m 700 "$work/build/release/libflare_heliopause.so" "$work/bin/flare_heliopause.so"
export PYTHONPATH="$work/src/recipe:$work/src/engine:$work/bin"
export PATH="$work/bin:$PATH"
"$py" -c 'import flare_heliopause, sys; from pathlib import Path; assert Path(flare_heliopause.__file__).resolve().parent == Path(sys.argv[1])' "$work/bin"
"$py" -m hyperflare_recipes.cli --help > "$work/build/ignition-help.txt"
"$work/bin/flare" run --help > "$work/build/flare-help.txt"
python3.12 "$repo/tools/sources.py" --verify "$work/src"
printf '%s\n' "$py" > "$work/bin/python.path"
sha256sum "$work/bin/flare" "$work/bin/flare_heliopause.so"
