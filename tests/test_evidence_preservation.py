"""Tests for evidence integrity and recovery path boundaries."""
from pathlib import Path
import tempfile
import unittest

from scripts.preserve_baseline import contained_file, sha256, verify


class EvidencePreservationTests(unittest.TestCase):
    def test_reports_tampering_and_missing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "model.bin"
            artifact.write_bytes(b"original")
            manifest = {"files": [{"path": "model.bin", "size": 8, "sha256": sha256(artifact)}]}
            self.assertEqual(verify(root, manifest), [])
            artifact.write_bytes(b"tampered")
            self.assertEqual(verify(root, manifest), ["CHANGED model.bin"])
            artifact.unlink()
            self.assertEqual(verify(root, manifest), ["MISSING model.bin"])

    def test_rejects_paths_outside_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in ("../outside.bin", str(root.parent / "outside.bin")):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    contained_file(root, path)


if __name__ == "__main__":
    unittest.main()
