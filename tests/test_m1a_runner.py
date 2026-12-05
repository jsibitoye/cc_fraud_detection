"""Regression checks for compatibility verification evidence."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import verify_m1a


class VerificationRunnerTests(unittest.TestCase):
    @staticmethod
    def run_case(case):
        return unittest.TextTestRunner(stream=StringIO(), resultclass=verify_m1a.EvidenceResult).run(
            unittest.TestSuite([case])
        )

    def test_failed_subtests_are_visible_in_the_machine_readable_result(self):
        class Cases(unittest.TestCase):
            def runTest(self):
                with self.subTest(case="assertion"):
                    self.fail("assertion failed")
                with self.subTest(case="error"):
                    raise ValueError("fixture error")

        case = Cases()
        result = self.run_case(case)
        self.assertFalse(result.is_acceptable())
        self.assertEqual(result.outcomes[case.id()], "ERROR")
        self.assertEqual(result.outcomes[f"{case.id()} (case='assertion')"], "FAILED")
        self.assertEqual(result.outcomes[f"{case.id()} (case='error')"], "ERROR")
        self.assertEqual(len(result.issues()["failures"]), 2)

    def test_skip_cannot_form_acceptance_evidence(self):
        class Cases(unittest.TestCase):
            def runTest(self):
                self.skipTest("fixture unavailable")

        case = Cases()
        result = self.run_case(case)
        self.assertTrue(result.wasSuccessful())
        self.assertFalse(result.is_acceptable())
        self.assertEqual(result.outcomes, {case.id(): "SKIPPED"})
        self.assertEqual(result.issues()["skips"], [(case.id(), "fixture unavailable")])

    def test_default_verification_rejects_dirty_tracked_tree_before_tests(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "verification.json"
            with (patch.object(verify_m1a.sys, "argv", ["verify_m1a.py", "--output", str(report)]),
                  patch.object(verify_m1a, "repository_state", return_value=("a" * 40, True)),
                  patch.object(verify_m1a.unittest.TextTestRunner, "run") as run,
                  redirect_stderr(StringIO())):
                self.assertEqual(verify_m1a.main(), 1)
            result = json.loads(report.read_text(encoding="utf-8"))
            run.assert_not_called()
            self.assertEqual(result["status"], "BLOCKED")
            self.assertEqual(result["verification_mode"], "exact-commit")
            self.assertFalse(result["exact_commit_verified"])


if __name__ == "__main__":
    unittest.main()
