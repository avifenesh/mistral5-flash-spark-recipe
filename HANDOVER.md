# Rebuild and run the Spark pair

I stopped at the single-stream text build measured on 23 December 2026. Start with the [results and limits](measurements/README.md) if you only need the numbers. The [checkpoint](quant/README.md) is the input to Ignition. The pair exports its own signed core before serving.

## What you need

Use two NVIDIA DGX Sparks, one GB10 per host. Rank 0 owns the checkpoint, signs the export and serves HTTP. Rank 1 holds its own weights and joins rank 0. Use an isolated RoCEv2 network. The preparation token authenticates transfers. The link carries checkpoint data in the clear. See [Hyperflare multi-host setup](https://github.com/NVIDIA/hyperflare-inference/blob/2b017b6ab705fb9efd0db31024afdda85f77294e/docs/multi-host.md).

| Resource | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| Input files | 204.16 GiB | None |
| Free space for full export after placing inputs and building | 229 GiB | 130 GiB |
| Available RAM before export | 114 GiB | 114 GiB |
| Available RAM before serving | 112 GiB | 112 GiB |

These checks assume a single local volume per workspace. Allow extra room for the toolchain, dependency caches and temporary downloads. The coordinator keeps both output ranks. The peer needs space for staging and then its serving copy. A clean export can occupy more space than the cached export I timed. Check your host reservations and close other GPU workloads first.

I used Ubuntu 24.04.5 aarch64, NVIDIA driver 580.196.07, CUDA Toolkit 13.0.3, Rust 1.98.1, uv 0.12.21 and Python 3.12.13. PyTorch was 2.14.1+cu132. The [Python package pins](requirements-spark.txt) and [PyTorch pins](requirements-cu132.txt) match the preparation environment.

The build needs Git, Bash, Python 3.12, uv, Rust and Cargo, CUDA, a C/C++ toolchain, CMake, Ninja, NASM, pkg-config, OpenSSL development files and Python, liburing and libibverbs headers. I used the protoc binary bundled with PyTorch. Use a systemd user session for export. The transfer examples use SSH and rsync. The scripts install under your workspace and use the configured toolchain.

## 1. Build on both hosts

Run these commands in a Bash terminal on each Spark. Keep the same recipe commit on both. If you already cloned it, start at the `cd` line.

```bash
git clone https://github.com/avifenesh/mistral5-flash-spark-recipe.git
cd mistral5-flash-spark-recipe
export WORK="$HOME/flash-tp2"
export CARGO_BUILD_JOBS=3
bash tools/build.sh "$WORK"
"$WORK/bin/flare" doctor
bash tools/test_recipe.sh "$WORK"
```

The builder fetches the source revisions, checks both patches, installs the pinned environment, builds the reader with RoCE and builds the Heliopause extension. Run `python3.12 tools/sources.py --verify "$WORK/src"` to recheck the trees. You can set `FLASH_PYTHON` to the absolute path of an existing matching interpreter before building. I tested both routes.

The default test command hides CUDA. I got **118 passed and 140 skipped** in a fresh environment. To repeat the earlier 258-test GPU run, reserve an idle Spark with the original [Mistral snapshot](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29) and pass its directory as the second argument to `tools/test_recipe.sh`. That earlier run passed all 258 with 71 warnings, including CUTLASS deprecations.

## 2. Initialize and download

Choose real values for the following examples. `ROOT_IP` is rank 0's RoCE IPv4 address on both hosts. `IFACE` names each host's local interface. `PEER` is rank 1's SSH destination from rank 0. The copy commands assume the default `$HOME/flash-tp2` on the peer.

```bash
export ROOT_IP=192.0.2.10
export IFACE=eth0
export PEER=spark-peer
```

On **rank 1**, initialize its private directory first.

```bash
python3.12 tools/pair.py init "$WORK" --rank 1
```

On **rank 0**, create local credentials, send only the preparation token to the peer and fetch the verified checkpoint.

```bash
python3.12 tools/pair.py init "$WORK" --rank 0
scp -p "$WORK/private/checkpoint.token" "$PEER:flash-tp2/private/checkpoint.token"
uv run --no-project --python 3.12 --with huggingface-hub==2.5.0 \
    python tools/checkpoint.py fetch "$WORK/flare-balanced50"
python3.12 tools/check_runtime.py "$WORK"
```

Initialize once. Keep `private/api.key` and the development signing key on rank 0. The peer will need the coordinator's public profile after export. Both preparation tokens must have mode 0600. Use the same paths and a fresh workspace if you need to start over.

## 3. Export once

Launch rank 0 and rank 1 in separate terminals, close together. Rank 0 verifies the full checkpoint again before opening the rendezvous. Add `--dry-run` to print either command without starting the export.

**Rank 0**

```bash
python3.12 tools/pair.py export "$WORK" --rank 0 --address "$ROOT_IP" --interface "$IFACE"
```

**Rank 1**

```bash
python3.12 tools/pair.py export "$WORK" --rank 1 --address "$ROOT_IP" --interface "$IFACE"
```

I used eight transfer streams, one compile worker, `--no-compile` and autotuning off. The recipe sets a 16,384-token prompt chunk, speculative token capacity six and three actual MTP drafts. The export uses `--language-model-only --gdp-quantization mxfp8-a16 --screened-bf16-proposals`.

The first attempt at a 16K chunk hit the 3 GiB memory reserve. Limiting the graph catalog to the required MTP widths made it fit. I kept the reserve. The wrapper sets the measured 119/101 GiB cgroup limits, disables swap for the export and stops at the 3 GiB available-memory floor or 26/18 GiB disk floors. If either rank fails, stop the other one and inspect the first error.

## 4. Stage the peer's files

On **rank 0**, use the new core directory reported by Ignition under `$WORK/cores`. For a fresh workspace, the following commands require exactly one matching core. When re-exporting, set `CORE` explicitly to the intended directory instead.

```bash
mapfile -t exports < <(find "$WORK/cores/models" -name model.safetensors -type f)
if (( ${#exports[@]} == 1 )); then
    CORE=$(dirname "${exports[0]}")
    ID=$(basename "$CORE")
    python3.12 tools/pair.py files "$WORK" --rank 1 > "$WORK/peer-files.txt" &&
        rsync -a --checksum --files-from="$WORK/peer-files.txt" "$CORE/" "$PEER:flash-tp2/$ID/" &&
        scp -p "$WORK/private/development-publisher.json" "$PEER:flash-tp2/private/coordinator.json" &&
        printf 'Core directory name %s\n' "$ID" &&
        sha256sum "$CORE/model.safetensors" "$WORK/private/development-publisher.json"
else
    echo 'Select the new core directory explicitly.' >&2
fi
```

Each host needs the manifest, 53 weight files and four deployment files for its rank. On **rank 1**, set `ID` to the printed directory name and compare both digests with rank 0 before serving.

```bash
CORE="$WORK/$ID"
sha256sum "$CORE/model.safetensors" "$WORK/private/coordinator.json"
```

## 5. Start the reader

Run the matching command in a terminal on each host. Use your own local `CORE` from the preceding step. On first use, review the signing identity on both hosts before accepting your local publisher. The launcher leaves signature and weight verification enabled.

```bash
# Rank 0
python3.12 tools/pair.py serve "$WORK" --rank 0 --address "$ROOT_IP" --core "$CORE/model.safetensors"
```

```bash
# Rank 1
python3.12 tools/pair.py serve "$WORK" --rank 1 --address "$ROOT_IP" --core "$CORE/model.safetensors"
```

The pair uses TCP 29665 for preparation and 29668 for the serving rendezvous. The HTTP server listens on rank 0 at `127.0.0.1:19876` with advertising off. The runtime permits one request, 65,536 KV tokens, three fixed MTP drafts, zero KV extension and a 3 GiB memory reserve.

## Run a local check

Once the reader is ready, use another terminal in the recipe directory on rank 0. Pick new output filenames each time. The clients refuse to overwrite an existing report.

```bash
WORK="$HOME/flash-tp2"
python3.12 tools/pair.py smoke "$WORK" --rank 0 --output "$WORK/smoke.jsonl"
python3.12 tools/pair.py bench "$WORK" --rank 0 --output "$WORK/bench.jsonl"
```

The smoke check records seven native requests including prefix reuse, then tests restore and resume with two choices. It writes both `smoke.jsonl` and `smoke.restore.json`. The benchmark warms up once and streams 64 tokens for each of four built-in prompts over three repetitions. Look for 12 cases and 768 tokens. `aggregate_delivery_tps` counts 756 decode intervals after the first tokens.

Start a fresh reader before repeating the benchmark so the fixed prompts stay cold. Compare the same workload on both builds. The [recorded measurements](measurements/README.md) used separate held-out inputs.

## Stop, recover or resume

* Stop the clients, then press Ctrl-C in both reader terminals. Check for remaining GPU processes and return both reservations to your scheduler.
* Keep the previous core and its public profile intact. To roll back, point each host at its prior matching manifest and use the corresponding workspace. A new signed export can have a different timestamp, key and digest.
* If hashes disagree, recheck the [input files](quant/README.md) and both source trees before investigating kernels. If RoCE discovery fails, check `flare doctor`, IPv4 GIDs, the local interface and peer reachability.
* uv 0.12.21 reports a platform mismatch for `nvidia-cusparselt-cu13==0.8.1`. The aarch64 wheel contains a `manylinux2014_sbsa` tag. I compared the ARM library to the measured environment and loaded its initializer. The builder checks its SHA-256 and symbol directly.
* I verified the fresh build, CPU tests and both sets of CLI arguments. I did not repeat the full two-host export and inference after packaging. The recorded GPU results came from the original pair. See [build identity](BUILD.md) before comparing binaries.
