#!/usr/bin/env python3
"""Fetch or audit the exact two-rank preparation checkpoint. Local checks use stdlib only."""

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from urllib.request import urlopen

QUANT = Path(__file__).resolve().parents[1] / "quant"
ORIGIN = json.loads((QUANT / "origin.json").read_bytes())
MODEL = ORIGIN["repo_id"]
REVISION = ORIGIN["revision"]


def manifest():
    data = (QUANT / "checkpoint.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != ORIGIN["inventory_sha256"]:
        raise ValueError("Inventory digest mismatch")
    spec = json.loads(data)
    files = spec["files"]
    if len(files) != 80 or sum(f["bytes"] for f in files.values()) != 219_210_480_552:
        raise ValueError("Incomplete file list")
    lines = "".join(f"{info['sha256']}  {name}\n" for name, info in sorted(files.items()))
    if lines.encode() != (QUANT / "SHA256SUMS").read_bytes():
        raise ValueError("SHA256SUMS mismatch")
    if spec["split_percent"] != 50 or ORIGIN["converter"]["percent"] != 50:
        raise ValueError("Wrong partition")
    return files


def check_file(path, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Missing, linked or wrong-sized file {path}")
    before = path.stat()
    with path.open("rb") as src:
        sha = hashlib.file_digest(src, "sha256").hexdigest()
    after = path.stat()
    if sha != expected["sha256"] or (before.st_ino, before.st_mtime_ns) != (after.st_ino, after.st_mtime_ns):
        raise ValueError(f"SHA-256 mismatch or file changed during read: {path}")


def check_extras(root, files):
    extras = sorted(
        p.name
        for p in root.iterdir()
        if p.name not in files
        and (
            p.suffix in {".bin", ".pt", ".safetensors"}
            or p.name.startswith("experts-")
            or p.name.endswith(".index.json")
        )
    )
    if extras:
        raise ValueError(f"Unexpected checkpoint files {extras}")


def verify_files(root, files):
    check_extras(root, files)
    for name, info in files.items():
        check_file(root / name, info)


def verify_layout(root, files):
    spec = json.loads((QUANT / "checkpoint.json").read_bytes())
    index = json.loads((root / "consolidated.safetensors.index.json").read_bytes())
    tensors = {n for n in files if n.endswith(".safetensors")}
    if set(index["weight_map"].values()) != tensors or len(tensors) != 39:
        raise ValueError("Tensor index disagrees with inventory")
    layout = []
    channels = 0
    for name in sorted(n for n in files if re.fullmatch(r"experts-\d\d\.json", n)):
        data = json.loads((root / name).read_bytes())
        bank = files[Path(name).with_suffix(".safetensors").name]
        identity = data["identity"]
        parts = data["partitions"]
        if (
            identity["percent"] != 50
            or identity["manifest"] != spec["source_manifest_sha256"]
            or data["file_bytes"] != bank["bytes"]
            or data["sha256"] != bank["sha256"]
            or [len(part["widths"]) for part in parts] != [512, 512]
        ):
            raise ValueError(f"Inconsistent TP2 layout in {name}")
        channels += sum(sum(part["widths"]) for part in parts)
        layout.append((name, files[name]["sha256"], bank["bytes"]))
    digest = hashlib.sha256(json.dumps(layout).encode()).hexdigest()
    if len(layout) != 36 or channels != 110_535_680 or digest != spec["expert_layout_sha256"]:
        raise ValueError("Incorrect expert layout")
    print(f"Verified {len(layout)} banks, 18,432 experts and {channels:,} retained channels.")


def fetch(root, files, download=None):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_extras(root, files)
    pending = []
    for name, info in files.items():
        path = root / name
        if path.exists() or path.is_symlink():
            check_file(path, info)
        else:
            pending.append(name)
    needed = sum(files[n]["bytes"] for n in pending)
    if needed > shutil.disk_usage(root).free:
        raise ValueError(f"Missing files alone require {needed:,} free bytes at {root}")
    if download is None:
        from huggingface_hub import hf_hub_download

        download = hf_hub_download
    for i, name in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] {name}", flush=True)
        download(repo_id=MODEL, revision=REVISION, filename=name, local_dir=root, token=False)
        check_file(root / name, files[name])
    check_extras(root, files)


def verify_hub(files):
    """Use Hub SHA-256 metadata for large files. Hash regular Git files directly."""
    from huggingface_hub import HfApi

    info = HfApi(token=False).model_info(MODEL, revision=REVISION, files_metadata=True)
    if info.id != MODEL or info.sha != REVISION or info.private or info.gated:
        raise ValueError("Hub repository or revision mismatch")
    remote = {f.rfilename: f for f in info.siblings}
    expected = dict(files)
    for name in ("SHA256SUMS", "checkpoint.json"):
        data = (QUANT / name).read_bytes()
        expected[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    if set(remote) - set(expected) - {"README.md", ".gitattributes"}:
        raise ValueError("Unexpected files at the pinned revision")
    large = 0
    for name, record in expected.items():
        item = remote[name]
        if item.size != record["bytes"]:
            raise ValueError(f"Hub size mismatch for {name}")
        if item.lfs:
            sha = item.lfs.sha256
            large += 1
        else:
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=60) as response:
                sha = hashlib.sha256(response.read()).hexdigest()
        if sha != record["sha256"]:
            raise ValueError(f"Hub SHA-256 mismatch for {name}")
    print(f"{MODEL}@{REVISION}")
    print(f"Verified {large} Hub object hashes and {len(expected) - large} direct reads.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["manifest", "verify", "fetch", "hub"])
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    if (args.action in {"fetch", "verify"}) != bool(args.directory):
        parser.error("Only 'fetch' and 'verify' require a directory")
    files = manifest()
    if args.action == "hub":
        verify_hub(files)
    if args.directory:
        os.umask(0o077)
        root = args.directory.expanduser().resolve()
        if args.action == "fetch":
            fetch(root, files)
        else:
            verify_files(root, files)
        verify_layout(root, files)
    print(f"{len(files)} files, {sum(f['bytes'] for f in files.values()):,} bytes.")


if __name__ == "__main__":
    main()
