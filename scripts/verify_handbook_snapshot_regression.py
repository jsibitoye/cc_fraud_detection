"""Require the five specific Handbook read races on the unchanged pre-fix commit."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


BASE = "5024f71ae5f01efa258f87eb3ed613b56696e813"
ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "docs/research/handbook-benchmark-protocol.md", "research_pipeline/__init__.py",
    "research_pipeline/handbook_data.py", "research_pipeline/handbook_metrics.py",
    "scripts/handbook_benchmark.py", "scripts/verify_handbook_predictions.py",
    "scripts/output_guard.py", "scripts/run_synthetic_timing_pilot.py",
)
EXPECTED = {
    "test_development_label_change_before_freeze": "development label changed",
    "test_policy_replacement": "policy changed",
    "test_predictors_and_audit_use_original_source_after_replacement": "predictor changed",
    "test_score_replacement": "score changed",
    "test_transient_final_label_change_preserves_original_audit": "final label count changed under original digest",
}


def main():
    with TemporaryDirectory() as directory:
        baseline = Path(directory).resolve()
        for name in FILES:
            path = baseline / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(subprocess.check_output(["git", "--no-replace-objects", "show", f"{BASE}:{name}"], cwd=ROOT))

        sys.path[:0] = [str(baseline), str(ROOT / "tests")]
        from test_handbook_integrity import HandbookIntegrityTests, data, runner, verify

        for module in (data, runner, sys.modules[verify.__module__]):
            if not Path(module.__file__).resolve().is_relative_to(baseline):
                raise SystemExit(f"Unexpected module source for {module.__name__}")
        suite = unittest.TestSuite(HandbookIntegrityTests(name) for name in EXPECTED)
        print(f"Baseline {BASE} must fail exactly five verified-input assertions.", flush=True)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        failures = {test._testMethodName: detail.splitlines()[-1] for test, detail in result.failures}
        if (result.testsRun != len(EXPECTED) or result.errors or result.skipped or failures.keys() != EXPECTED.keys()
                or any(not failures[name].startswith("AssertionError:") or not failures[name].endswith(message)
                       for name, message in EXPECTED.items())):
            raise SystemExit("Unexpected baseline result")
        print("Observed all five expected assertion failures on the original implementation.")


if __name__ == "__main__":
    main()
