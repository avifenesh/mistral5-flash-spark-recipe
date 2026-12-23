#!/usr/bin/env python3
"""Assemble the measured sources from public commits without a CUDA installation."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "sources.json").read_bytes())
KEEP = {
    "recipe": {"pyproject.toml", "hyperflare_recipes", "qualify", "tests"},
    "engine": {
        "LICENSE",
        "NOTICE",
        "docs",
        "eos",
        "flare",
        "flare-cli",
        "heliopause",
        "helios",
        "ignition",
        "pyproject.toml",
        "scripts",
        "selene",
        "selene-manager",
        "tests",
        "third_party",
    },
}
SKIP = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(root):
    """Sorted SHA256SUMS over relative paths, with a final LF."""
    files = {}
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for name in dirs + names:
            path = Path(directory, name)
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink {path}")
        for name in names:
            if name == ".DS_Store" or name.endswith((".pyc", ".pyo")):
                continue
            path = Path(directory, name)
            if not path.is_file():
                raise ValueError(f"Unexpected file {path}")
            files[path.relative_to(root).as_posix()] = digest(path)
    result = hashlib.sha256()
    for name, checksum in sorted(files.items()):
        result.update(f"{checksum}  {name}\n".encode())
    return len(files), result.hexdigest()


def check_tree(root, key):
    count, sha = identity(root)
    if [count, sha] != PINS["trees"][key]:
        raise ValueError(f"{key} mismatch at {root}, found {count} files with SHA-256 {sha}")
    print(f"{key:10s} {count} files  {sha}", flush=True)


def check_inputs():
    for name, expected in PINS["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Incorrect file hash for {name}")


def selected(parts, kind):
    if kind != "fi":
        return parts if parts and parts[0] in KEEP[kind] else ()
    if parts[:3] != ("flashinfer", "experimental", "b12x"):
        return ()
    rel = parts[3:]
    if rel == ("_compat", "b12x", "__init__.py"):
        return ("b12x", "__init__.py")
    if not rel or rel == ("__init__.py",) or not rel[-1].endswith((".c", ".h", ".py")):
        return ()
    return ("b12x", *rel)


def unpack(archive, root, kind):
    """Read only regular files. Recreate the two engine license links as copies."""
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe archive path {name}")
            if member.isdir():
                continue
            parts = selected(name.parts[1:], kind)
            if not parts:
                continue
            if kind == "engine" and parts in {("heliopause", "LICENSE"), ("heliopause", "NOTICE")}:
                continue
            if not member.isreg():
                raise ValueError(f"Unexpected archive entry {name}")
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if member.mode & 0o111:
                target.chmod(0o700)
    if kind == "engine":
        for name in ("LICENSE", "NOTICE"):
            shutil.copyfile(root / name, root / "heliopause" / name)


def obtain(kind, directory, offline):
    archive = directory / f"{kind}.tar.gz"
    if offline:
        return archive
    info = PINS["upstream"][kind]
    url = f"https://codeload.github.com/{info['github']}/tar.gz/{info['commit']}"
    print(f"Fetching {url}", flush=True)
    with urlopen(url, timeout=90) as src, archive.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    return archive


def apply(tree, patch):
    # Keep git apply independent of the checkout containing the destination.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(tree.parent)
    subprocess.run(
        ["git", "apply", "--whitespace=nowarn", ROOT / "patches" / patch],
        cwd=tree,
        env=env,
        check=True,
        timeout=90,
    )


def verify(root):
    check_tree(root / "engine", "engine")
    check_tree(root / "recipe", "tuned")
    tests = (ROOT / "measurements/gpu-tests.txt").read_text().splitlines()
    if len(set(tests)) != 41 or any(not (root / "recipe" / t).is_file() for t in tests):
        raise ValueError("Incomplete GPU test list")
    print("All 41 test modules present.")


def prepare(dest, archives=None):
    if dest.exists():
        raise FileExistsError(f"Choose a new destination or use --verify for {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sources-", dir=dest.parent) as scratch:
        stage = Path(scratch)
        sources = stage / "src"
        cache = archives or stage
        recipe = sources / "recipe"
        for kind in ("engine", "recipe"):
            unpack(obtain(kind, cache, bool(archives)), sources / kind, kind)
            check_tree(sources / kind, kind)
        apply(recipe, "01-balanced50.patch")
        check_tree(recipe, "balanced50")
        unpack(obtain("fi", cache, bool(archives)), recipe, "fi")
        check_tree(recipe, "base")
        apply(recipe, "02-spark.patch")
        verify(sources)
        sources.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Recheck an assembled tree offline")
    modes.add_argument("--archives", type=Path, help="Read local engine.tar.gz, recipe.tar.gz and fi.tar.gz")
    args = parser.parse_args()
    os.umask(0o077)
    check_inputs()
    root = args.directory.expanduser().resolve()
    if args.verify:
        verify(root)
    else:
        prepare(root, args.archives)


if __name__ == "__main__":
    main()
