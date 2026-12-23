#!/usr/bin/env python3
"""Run one side of the single-stream DGX Spark recipe."""

import argparse
import ipaddress
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import checkpoint, sources
else:
    import checkpoint
    import sources


DEPLOYMENT = "gb10-tp2-cluster"
GIB = 1 << 30


def initialize(work, rank):
    """Create fresh per-host state. Only the coordinator makes shared credentials."""
    private = work / "private"
    private.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (private / "config.toml").open("x") as f:
        print("[paths]", file=f)
        for key, folder in (
            ("core_cache", "cores"),
            ("export_staging", "stage"),
            ("kernel_cache", "kernels"),
        ):
            (work / folder).mkdir(exist_ok=True)
            print(f"{key} = {json.dumps(str(work / folder))}", file=f)
        print("\n[preparation]\ncompile_workers = 1", file=f)
        print("\n[server]\nscheduler_checkpoint_extra_work_fraction = 0.05", file=f)
    (private / "rank").write_text(str(rank))
    if rank == 0:
        for name in ("checkpoint.token", "api.key"):
            with (private / name).open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                subprocess.run(["openssl", "rand", "-hex", "32"], stdout=f, check=True, timeout=15)


def paths(rank):
    graph = f"deployments/{DEPLOYMENT}/rank-{rank}"
    weights = f"weights/tp2/rank-{rank}"
    return [
        "model.safetensors",
        f"{weights}/misc.safetensors",
        *(f"{weights}/layer-{i:03d}.safetensors" for i in range(52)),
        *(
            f"{graph}/{n}.safetensors"
            for n in ("graphs", "initial-state-globals", "initial-state", "kernels")
        ),
    ]


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "files", "export", "serve", "smoke", "bench"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--address", type=ipaddress.IPv4Address, help="Rank zero's private RoCE IPv4 address")
    parser.add_argument("--interface", help="This rank's Gloo device name")
    parser.add_argument("--core", type=Path, help="Path to the local model.safetensors manifest")
    parser.add_argument("--output", type=Path, help="A new local JSONL file for smoke or bench")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the executable command without running it"
    )
    opt = parser.parse_args(argv)
    opt.work = opt.work.expanduser().resolve()
    if opt.action in ("export", "serve") and not opt.address:
        parser.error("Both hosts need --address")
    if opt.action == "export" and not opt.interface:
        parser.error("Set --interface on each host")
    if opt.action == "serve":
        if not opt.core or opt.core.name != "model.safetensors":
            parser.error("Set --core to a local model.safetensors")
        opt.core = opt.core.expanduser().resolve()
    if opt.action in ("smoke", "bench"):
        if opt.rank != 0 or not opt.output:
            parser.error("Run the client on rank 0 with --output")
        opt.output = opt.output.expanduser().resolve()
    if opt.action == "init" and opt.dry_run:
        parser.error("init has no external launch command")
    return opt


def command(opt, python):
    work = opt.work
    rank = opt.rank
    private = work / "private"
    config = ["--config", str(private / "config.toml")]
    model = str(work / "flare-balanced50")
    api = str(private / "api.key")
    if opt.action == "export":
        cmd = [str(python), "-B", "-m", "hyperflare_recipes.cli"]
        endpoint = f"{opt.address}:29665"
        if rank:
            cmd += ["join", endpoint, *config, "--rank", "1", "--ranks", "2", "--gpu", "0"]
        else:
            cmd += [
                "export",
                model,
                *config,
                "--repo-id",
                "local-development/flash-tp2",
                "--ranks",
                "2",
                "--gpus",
                "0",
                "--rendezvous",
                endpoint,
                "--transfer-streams",
                "8",
                "--language-model-only",
                "--max-concurrency",
                "1",
                "--speculative-token-capacity",
                "6",
                "--prefill-chunk-size",
                "16384",
                "--compile-workers",
                "1",
                "--autotune-effort",
                "off",
                "--mtp-draft-tokens",
                "3",
                "--no-compile",
                "--verbose",
                "--gdp-quantization",
                "mxfp8-a16",
                "--screened-bf16-proposals",
            ]
        return [*cmd, "--checkpoint-token-file", str(private / "checkpoint.token")]
    if opt.action == "serve":
        profile = "coordinator.json" if rank else "development-publisher.json"
        return [
            str(work / "bin/flare"),
            "run",
            str(opt.core),
            *config,
            "--rank",
            str(rank),
            "--rendezvous",
            f"{opt.address}:29668",
            "--prestaged",
            "--deployment",
            DEPLOYMENT,
            "--tensor-parallel",
            "2",
            "--publisher-keys",
            str(private / profile),
            "--trust-store",
            str(private / "trust.toml"),
            "--verify-weights",
            "--host",
            "127.0.0.1",
            "--no-advertise",
            "--port",
            "19876",
            "--max-concurrency",
            "1",
            "--kv-cache-limit",
            "65536",
            "--kv-cache-extend",
            "off",
            "--memory-limit",
            "-3G",
            "--mtp-draft-tokens",
            "3",
            "--no-mtp-adaptive-verification",
            *([] if rank else ["--api-key-file", api]),
        ]
    return [
        str(python),
        "-B",
        "-m",
        "qualify.mistral5_native",
        model,
        str(opt.output),
        "--port",
        "19876",
        "--depth",
        "3",
        "--key-file",
        api,
        *(["--stream-repetitions", "3"] if opt.action == "bench" else []),
    ]


def available():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024


def capacity(opt):
    minimum = 114 if opt.action == "export" else 112
    if available() < minimum * GIB:
        raise RuntimeError(f"Need {minimum} GiB available on this host before {opt.action}")
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], timeout=15
    ).strip()
    if busy:
        raise RuntimeError("GPU already in use")
    if opt.action == "export":
        minimum = 130 if opt.rank else 229
        if shutil.disk_usage(opt.work).free < minimum * GIB:
            raise RuntimeError(f"Full export needs {minimum} GiB free after checkpoint placement")


def export_scope(rank, cmd):
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "-p",
        "MemoryMax=" + ("101G" if rank else "119G"),
        "-p",
        "MemoryHigh=36G",
        "-p",
        "MemorySwapMax=0",
        *cmd,
    ]


def export_guarded(opt, cmd):
    """Stop the rank if the OS or the export volume runs out of headroom."""
    floor = (18 if opt.rank else 26) * GIB

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGHUP, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    with subprocess.Popen(export_scope(opt.rank, cmd), start_new_session=True) as proc:
        try:
            while True:
                try:
                    status = proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if available() < 3 * GIB or shutil.disk_usage(opt.work).free < floor:
                        raise RuntimeError("Stopped export at the memory or disk reserve")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
        if status:
            raise SystemExit(status)


def main(argv):
    opt = parse(argv)
    os.umask(0o077)
    work = opt.work
    if opt.action == "files":
        print("\n".join(paths(opt.rank)))
        return
    if opt.action == "init":
        initialize(work, opt.rank)
        return
    if opt.dry_run:
        saved = work / "bin/python.path"
        python = saved.read_text().strip() if saved.exists() else work / "venv/bin/python"
        cmd = command(opt, python)
        print(shlex.join(export_scope(opt.rank, cmd) if opt.action == "export" else cmd))
        return
    private = work / "private"
    if (private / "rank").read_text() != str(opt.rank):
        raise ValueError("Rank disagrees with the initialized workspace")
    python = (work / "bin/python.path").read_text().strip()
    if opt.action in ("export", "serve"):
        capacity(opt)
    if opt.action == "serve":
        for name in paths(opt.rank):
            path = opt.core.parent / name
            if not path.is_file() or path.is_symlink() or not path.stat().st_size:
                raise ValueError(f"Missing or linked rank payload {name}")
    else:
        sources.check_inputs()
        sources.verify(work / "src")
    if opt.action == "export":
        if not (Path("/sys/class/net") / opt.interface).is_dir():
            raise ValueError(f"Unknown local interface {opt.interface}")
        os.environ["GLOO_SOCKET_IFNAME"] = opt.interface
        token = private / "checkpoint.token"
        if (
            not token.is_file()
            or token.is_symlink()
            or token.stat().st_mode & 0o077
            or token.stat().st_size < 32
        ):
            raise ValueError("Provision the same private 0600 checkpoint token on both hosts")
        if not opt.rank:
            files = checkpoint.manifest()
            snapshot = work / "flare-balanced50"
            checkpoint.verify_files(snapshot, files)
            checkpoint.verify_layout(snapshot, files)
            capacity(opt)
    if opt.output:
        targets = [opt.output]
        if opt.action == "smoke":
            targets.append(opt.output.with_suffix(".restore.json"))
        for path in targets:
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
    (work / "scratch").mkdir(exist_ok=True)
    os.environ.update(
        PYTHONPATH=os.pathsep.join(str(work / d) for d in ("src/recipe", "src/engine", "bin")),
        PATH=f"{work}/bin:{os.environ.get('CUDA_HOME', '/usr/local/cuda')}/bin:{os.environ['PATH']}",
        XDG_CACHE_HOME=str(work / "cache"),
        TMPDIR=str(work / "scratch"),
        OMP_NUM_THREADS="2",
        MALLOC_ARENA_MAX="2",
        MALLOC_MMAP_THRESHOLD_="131072",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    cmd = command(opt, python)
    os.chdir(work / "src/recipe")
    sys.stdout.flush()
    if opt.action == "export":
        return export_guarded(opt, cmd)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
