# How to verify this build

I rebuilt the reader and Python extension on a DGX Spark. With the original compiler, paths, build date and link settings, both files matched the benchmark binaries byte for byte. The recipe builds them locally. You supply your own signing identity when exporting a core.

[Two-host commands](HANDOVER.md) · [Pinned inputs and hashes](sources.json) · [Checkpoint](quant/README.md)

## Check the source without a GPU

Run this from the recipe root with Git and Python 3.12. Choose a new destination. The build in the [handover](HANDOVER.md#1-build-on-both-hosts) runs this step for you when `src` is absent.

```sh
WORK="$HOME/flash-tp2"
python3.12 tools/sources.py "$WORK/src"
python3.12 tools/sources.py --verify "$WORK/src"
```

The first command downloads three GitHub source archives pinned to full commits. I repeated the build on a Spark with newly downloaded sources, an empty Cargo cache and the verified Python environment. All five tree digests matched. To work from saved copies, pass `--archives DIR` during assembly. Name the archives `engine.tar.gz`, `recipe.tar.gz` and `fi.tar.gz` in that directory. The verification command works offline.

| Step | Input | Files after this step |
| --- | --- | ---: |
| Reader and preparation engine | [NVIDIA Hyperflare Inference](https://github.com/NVIDIA/hyperflare-inference/tree/2b017b6ab705fb9efd0db31024afdda85f77294e) | 1,948 |
| Recipe starting point | [Hyperflare Blackwell Recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/tree/fb7d995491faaeeba725da2273ed972bd8aff211) | 1,375 |
| Add compact TP2 input and qualification code | [First patch](patches/01-balanced50.patch) | 1,388 |
| Add b12x kernels and the compatibility loader | [FlashInfer](https://github.com/local-inference-lab/flashinfer/tree/99b0b71dd7c8280188570d60eb26527c5fb67bed/flashinfer/experimental/b12x) | 2,252 |
| Apply the 76 changed or added Spark files | [Second patch](patches/02-spark.patch) | 2,309 |

The engine is a separate tree. The last four rows describe the recipe. The second patch applies to the prepared 2,252-file tree. Applying it directly to the upstream recipe skips the compact loader and kernel sources.

[The assembler](tools/sources.py) checks both patches before applying them. It checks the file count and SHA-256 at each step. For each tree, it hashes a list sorted by relative path. Each line holds the file SHA-256, two spaces, the path and a newline. The digest covers file names and contents. It excludes timestamps, permissions and interpreter caches.

## Check the native build

I used GCC 13.3.0, GNU ld 2.42, Rust 1.98.1 for `aarch64-unknown-linux-gnu` and OpenSSL 3.0.13. The [builder](tools/build.sh) uses the upstream Cargo lockfiles. It builds `flare` with `roce` and the Heliopause binding with `qualification,extension-module`. I used PyTorch's bundled protoc 3.21.12, CMake 3.28.3, Ninja 1.11.1 and NASM 2.16.01. Install the OpenSSL development package with both static archives. The binding takes the include and library directories from `pkg-config`.

```sh
sha256sum "$WORK/bin/flare" "$WORK/bin/flare_heliopause.so"
```

| Binary used for the measurements | SHA-256 |
| --- | --- |
| `flare` | `c2af1aeed441ed369ea23465bcfedde02d228571433e9a21660506fe0e1a5262` |
| `flare_heliopause.so` | `3b2d6e18d14866a4e1c7b47044e2634aef39164dde3d0c24106f185b9bd5a3c3` |

Rust embeds paths to sources and generated files. Even Cargo's generated directory names changed when I relocated the source. libjpeg-turbo embeds a build date. For the byte comparison I used the original engine path and mapped generated paths back to their original build directories with `rustc --remap-path-prefix`. The builder fixes the date to 20 December 2026 using `SOURCE_DATE_EPOCH=1797724800`. It keeps your own paths, so a normal build elsewhere can have different binary hashes. Compare the source hashes first.

## Check the installed recipe

After downloading the input on rank 0, run these from the recipe root.

```sh
python3.12 tools/check_runtime.py "$WORK"
bash tools/test_recipe.sh "$WORK"
```

The first command resolves the actual compact checkpoint at TP2 with native MTP, checks the binding location and workspace paths, verifies the 262,144-entry Tekken tokenizer and parses both ranks' command lines. It also loads both clients. The second runs [41 test modules](measurements/gpu-tests.txt) with CUDA hidden. I got 118 passes and 140 skips in the fresh environment. The [original measurement](measurements/README.md) used a separate GPU run. I did not re-export or serve a new core for the packaging checks.
