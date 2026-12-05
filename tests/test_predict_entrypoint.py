from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PredictEntrypointTests(unittest.TestCase):
    def test_checkout_scoring_requires_explicit_artifact_and_purpose(self):
        command = [sys.executable, "-B", str(ROOT / "predict.py")]
        help_result = subprocess.run(command + ["score", "--help"], cwd=ROOT, text=True,
                                     capture_output=True, check=True)
        for flag in ("--registry", "--registry-sha256", "--model-id", "--purpose", "--input"):
            self.assertIn(flag, help_result.stdout)

        result = subprocess.run(command + ["score"], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--registry-sha256", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
