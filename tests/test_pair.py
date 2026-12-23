"""The two hosts must agree on the model, verification depth and transport."""

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import pair


class PairTest(unittest.TestCase):
    def request(self, action, rank):
        root = Path("/sandbox")
        args = [action, str(root), "--rank", str(rank), "--address", "192.0.2.10"]
        if action == "export":
            args.extend(["--interface", "eth0"])
        if action == "serve":
            args.extend(["--core", "/sandbox/model.safetensors"])
        opts = pair.parse(args)
        return pair.command(opts, "/python")

    def test_export(self):
        root, peer = [self.request("export", n) for n in (0, 1)]
        self.assertIn("export", root)
        self.assertIn("join", peer)
        self.assertIn(root[root.index("--rendezvous") + 1], peer)
        self.assertEqual(root[root.index("--prefill-chunk-size") + 1], "16384")
        self.assertEqual(root[root.index("--speculative-token-capacity") + 1], "6")
        self.assertIn("--screened-bf16-proposals", root)
        self.assertEqual(root[root.index("--gdp-quantization") + 1], "mxfp8-a16")
        self.assertIn("--language-model-only", root)
        self.assertNotIn("--repo-id", peer)
        for cmd in root, peer:
            self.assertIn("--checkpoint-token-file", cmd)

    def test_serve(self):
        for rank in (0, 1):
            cmd = self.request("serve", rank)
            self.assertEqual(cmd[cmd.index("--rank") + 1], str(rank))
            for key, value in {
                "--host": "127.0.0.1",
                "--max-concurrency": "1",
                "--mtp-draft-tokens": "3",
                "--tensor-parallel": "2",
                "--kv-cache-limit": "65536",
                "--memory-limit": "-3G",
            }.items():
                self.assertEqual(cmd[cmd.index(key) + 1], value)
            self.assertIn("--no-mtp-adaptive-verification", cmd)
            self.assertIn("--verify-weights", cmd)
            self.assertIn("--prestaged", cmd)
            self.assertNotIn("--unverified", cmd)
            self.assertEqual("--api-key-file" in cmd, rank == 0)
            self.assertFalse(any(a.startswith("--dangerously") for a in cmd))

    def test_export_memory_limits(self):
        for rank, ceiling in ((0, "119G"), (1, "101G")):
            cmd = pair.export_scope(rank, ["python", "prepare"])
            self.assertIn("MemoryHigh=36G", cmd)
            self.assertIn(f"MemoryMax={ceiling}", cmd)
            self.assertIn("MemorySwapMax=0", cmd)
            self.assertEqual(cmd[-2:], ["python", "prepare"])

    def test_rank_inventory(self):
        ranks = [pair.paths(n) for n in (0, 1)]
        self.assertEqual(set(ranks[0]) & set(ranks[1]), {"model.safetensors"})
        for n, paths in enumerate(ranks):
            self.assertEqual(len(paths), 58)
            self.assertEqual(len({p for p in paths if p.startswith(f"weights/tp2/rank-{n}/")}), 53)
            self.assertEqual(len({p for p in paths if p.startswith("deployments/")}), 4)

    def test_existing_restore_report_stops_smoke_before_any_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke.jsonl"
            restore = out.with_suffix(".restore.json")
            restore.write_text("prior")
            args = ["smoke", tmp, "--rank", "0", "--output", str(out)]
            pair.initialize(Path(tmp), 0)
            (out.parent / "bin").mkdir()
            (out.parent / "bin/python.path").write_text("/python")
            with (
                patch.object(pair.sources, "verify"),
                patch.object(pair.os, "chdir"),
                patch.object(pair.os, "umask"),
                patch.object(pair.os, "execv") as launch,
                patch.dict(pair.os.environ),
                self.assertRaises(FileExistsError) as err,
            ):
                pair.main(args)
            launch.assert_not_called()
            self.assertEqual(err.exception.args[0], restore)
            self.assertFalse(out.exists())
            self.assertEqual(restore.read_text(), "prior")

    def test_new_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            pair.initialize(work, 0)
            private = work / "private"
            config = tomllib.loads((private / "config.toml").read_text())
            self.assertEqual(config["server"]["scheduler_checkpoint_extra_work_fraction"], 0.05)
            key = private / "checkpoint.token"
            self.assertEqual(key.stat().st_mode & 0o777, 0o600)
            stamp = key.stat().st_mtime_ns
            with self.assertRaises(FileExistsError):
                pair.initialize(work, 0)
            self.assertEqual(stamp, key.stat().st_mtime_ns)


if __name__ == "__main__":
    unittest.main()
