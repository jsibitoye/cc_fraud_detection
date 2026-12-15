"""Require the known concurrency regression to fail for a supplied baseline.

The baseline is an original storage.py obtained with git show. Only its export
method is loaded; the test still uses real PostgreSQL and the current test
harness. This avoids loading unrelated model dependencies in a storage test.
"""

import ast
from io import StringIO
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from reviewer_app import storage


def main():
    if len(sys.argv) != 2 or not os.environ.get("REVIEWER_TEST_DATABASE_URL"):
        raise SystemExit("Supply the baseline storage.py and REVIEWER_TEST_DATABASE_URL")
    path = Path(sys.argv[1])
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    exports = [
        method for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ReviewStore"
        for method in node.body if isinstance(method, ast.FunctionDef) and method.name == "export"
    ]
    if len(exports) != 1:
        raise SystemExit("Expected exactly one baseline ReviewStore.export method")
    namespace = vars(storage).copy()
    original_method = ast.Module(body=exports, type_ignores=[])
    exec(compile(original_method, str(path), "exec"), namespace)
    suite = unittest.defaultTestLoader.loadTestsFromName(
        "reviewer_app.tests.test_storage.ExportStorageTests.test_concurrent_review_cannot_mix_export_snapshots"
    )
    output = StringIO()
    with patch.object(storage.ReviewStore, "export", namespace["export"]):
        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    expected_failure = (
        result.testsRun == 1 and len(result.failures) == 1 and not result.errors and not result.skipped
        and "An export must describe one committed review snapshot" in result.failures[0][1]
    )
    print("Baseline negative-control output (the snapshot assertion must fail):")
    print(output.getvalue())
    if not expected_failure:
        raise SystemExit("Baseline did not reproduce the expected export-snapshot defect")
    print("Baseline negative control reproduced the expected snapshot mismatch.")


if __name__ == "__main__":
    main()
