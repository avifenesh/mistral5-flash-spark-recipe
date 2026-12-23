#!/usr/bin/env python3
"""Parse both sides of a deployment against the built CLI and compact metadata. CPU only."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pair


def check(work, model):
    import flare_heliopause
    from hyperflare_recipes.recipes import recipes
    from hyperflare_recipes.recipes.mistral5.tokenizer import convert_with_config
    from ignition.cli import parse_args
    from ignition.cli.config import Configuration
    from ignition.registry import resolve

    if Path(flare_heliopause.__file__).resolve().parent != work / "bin":
        raise ValueError("Loaded a different Heliopause extension")
    config = Configuration.load(work / "private/config.toml")
    for key, folder in (("core_cache", "cores"), ("export_staging", "stage"), ("kernel_cache", "kernels")):
        if config.directory(key) != work / folder:
            raise ValueError(f"Check {key} in the initialized workspace")
    pair.sources.check_inputs()
    pair.sources.verify(work / "src")
    pair.checkpoint.verify_layout(model, pair.checkpoint.manifest())
    catalog = tuple(recipes())
    resolved = resolve(str(model), recipes=catalog).checkpoint
    if (
        resolved.alias != "mistral5-flash"
        or set(resolved.ranks) != {2}
        or resolved.draft_bytes != 6_521_661_952
    ):
        raise ValueError("Expected compact Flash with native MTP")
    print("Matched compact Flash at TP2 with native MTP.")
    tokenizer, _ = convert_with_config(model)
    vocab = json.loads((model / "params.json").read_bytes())["vocab_size"]
    sample = "What is 7 plus 6?"
    ids = tokenizer.encode(sample, add_special_tokens=False).ids
    if tokenizer.get_vocab_size() != vocab or tokenizer.decode(ids) != sample:
        raise ValueError("Tekken vocabulary or text round trip differs")
    print(f"Checked Tekken with {vocab:,} vocabulary entries.")
    for rank in ("0", "1"):
        common = [str(work), "--rank", rank, "--address", "192.0.2.10"]
        export = pair.parse(["export", *common, "--interface", "eth0"])
        args = pair.command(export, sys.executable)[4:]
        if not export.rank:
            args[1] = str(model)
        parse_args(args, recipes=catalog)
        serve = pair.parse(["serve", *common, "--core", str(work / "model.safetensors")])
        command = pair.command(serve, sys.executable)
        subprocess.run([*command, "--help"], stdout=subprocess.DEVNULL, check=True, timeout=30)
        print(f"Rank {rank} preparation and reader flags accepted.")
    for action in ("smoke", "bench"):
        opts = pair.parse([action, str(work), "--rank", "0", "--output", str(work / "probe.jsonl")])
        subprocess.run(
            [*pair.command(opts, sys.executable), "--help"], stdout=subprocess.DEVNULL, check=True, timeout=90
        )
    print("Smoke and benchmark clients loaded. No server started.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--checkpoint", type=Path, help="Use a separately verified checkpoint directory")
    args = cli.parse_args()
    root = args.work.expanduser().resolve()
    python = (root / "bin/python.path").read_text().strip()
    if os.environ.get("FLASH_CHECK_WORK") != str(root):
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(str(root / p) for p in ("src/recipe", "src/engine", "bin")),
            PATH=f"{root}/bin:{os.environ['PATH']}",
            PYTHONDONTWRITEBYTECODE="1",
            FLASH_CHECK_WORK=str(root),
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            TMPDIR=str(root / "scratch"),
            XDG_CACHE_HOME=str(root / "cache"),
        )
        os.execve(python, [python, "-B", *sys.argv], env)
    check(root, (args.checkpoint or root / "flare-balanced50").expanduser().resolve())
