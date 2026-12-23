"""Run with python3.12 -m unittest discover -s tests. No network or GPU needed."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from tools import checkpoint, sources


class CheckpointTests(unittest.TestCase):
    def test_published_manifest(self):
        files = checkpoint.manifest()
        self.assertEqual(sum(f["bytes"] for f in files.values()), 219_210_480_552)
        self.assertEqual(len(files), 80)
        self.assertEqual(sum(n.startswith("experts-") and n.endswith(".safetensors") for n in files), 36)

    def test_same_size_change_and_unexpected_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dense.safetensors"
            path.write_bytes(b"ABC")
            records = {path.name: {"sha256": hashlib.sha256(b"ABC").hexdigest(), "bytes": 3}}
            checkpoint.verify_files(path.parent, records)
            path.write_bytes(b"ABD")
            with self.assertRaisesRegex(ValueError, "dense.safetensors"):
                checkpoint.verify_files(path.parent, records)
            path.write_bytes(b"ABC")
            (path.parent / "extra.safetensors").write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "extra.safetensors"):
                checkpoint.verify_files(path.parent, records)

    def test_incorrect_weight_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dense.safetensors"
            path.write_bytes(b"old")
            files = {path.name: {"sha256": hashlib.sha256(b"new").hexdigest(), "bytes": 3}}
            with self.assertRaisesRegex(ValueError, "dense.safetensors"):
                checkpoint.fetch(path.parent, files, download=lambda **kw: self.fail(kw))
            self.assertEqual(path.read_bytes(), b"old")


class SourceTests(unittest.TestCase):
    def test_tree_hash_includes_relative_paths_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.py"
            path.write_bytes(b"1")
            (path.parent / "__pycache__").mkdir()
            (path.parent / "__pycache__" / "foo.pyc").touch()
            digest = hashlib.sha256(b"1").hexdigest()
            expected = hashlib.sha256(f"{digest}  source.py\n".encode()).hexdigest()
            self.assertEqual(sources.identity(path.parent), (1, expected))
            path.rename(path.parent / "new.py")
            self.assertNotEqual(sources.identity(path.parent)[1], expected)

    def test_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "bad.tar.gz"
            with tarfile.open(source, "w:gz") as tf:
                item = tarfile.TarInfo("project-revision/tests/../../escape")
                item.size = 1
                tf.addfile(item, io.BytesIO(b"x"))
            with self.assertRaises(ValueError):
                sources.unpack(source, root / "tree", "recipe")
            self.assertFalse((root / "escape").exists())

    def test_pins(self):
        sources.check_inputs()
        pins = json.loads((sources.ROOT / "sources.json").read_text())
        self.assertEqual(pins["trees"]["tuned"][0], 2309)


if __name__ == "__main__":
    unittest.main()
