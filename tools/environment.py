"""Check distribution versions and the ARM cuSPARSELt binary before compilation."""

import ctypes
import hashlib
import json
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append(f"Expected Python 3.12, found {sys.version.split()[0]}")
    packages = ["flashinfer-python==0.7.3"]
    for suffix in ("cu132", "spark"):
        packages.extend((ROOT / f"requirements-{suffix}.txt").read_text().splitlines())
    for line in packages:
        name, expected = line.split("==")
        try:
            package = distribution(name)
        except PackageNotFoundError:
            errors.append(f"Missing {line}")
            continue
        if package.version != expected:
            errors.append(f"Expected {line}, found {package.version}")
        if name == "nvidia-cusparselt-cu13":
            # The aarch64 wheel reports an internal manylinux2014_sbsa tag.
            library = package.locate_file("nvidia/cusparselt/lib/libcusparseLt.so.0")
            with library.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != "fbb03bbf8d2238670f24256c5452281c2a660162899b838bb4d0cc06dad027df":
                errors.append("Unexpected cuSPARSELt binary")
            elif not ctypes.CDLL(str(library)).cusparseLtInit:
                errors.append("Missing cuSPARSELt initializer")
        if name == "flashinfer-python":
            meta = json.loads(package.read_text("direct_url.json") or "{}")
            pins = json.loads((ROOT / "sources.json").read_bytes())
            if meta.get("vcs_info", {}).get("commit_id") != pins["upstream"]["fi"]["commit"]:
                errors.append("FlashInfer must be installed from the pinned Git revision")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(packages)} package versions and the FlashInfer revision.")


if __name__ == "__main__":
    main()
