"""Require both source-integrity races to fail against the exact original reader.

Supply ulb_benchmark.py from commit da200ec06af04ffe4370fff34db1bba4c1b3b7fd
using git show. Only its original _verified_source function is substituted;
the current regression tests still use real files, writer threads and pandas.
"""

import ast
import hashlib
import importlib.util
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from research_pipeline import ulb_benchmark


BASELINE_SHA256 = "5a2bd0460000a4adc26035228053a0b90773c34e0319aad86fe28f6036807b22"
EXPECTED_FAILURES = {
    "test_predictors_are_parsed_from_the_verified_bytes": "A predictor read must use the verified snapshot",
    "test_labels_are_parsed_from_the_verified_bytes": "A label read must use the verified snapshot",
}


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Supply the exact baseline ulb_benchmark.py")
    path = Path(sys.argv[1])
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != BASELINE_SHA256:
        raise SystemExit("Baseline ulb_benchmark.py does not match the frozen source digest")
    tree = ast.parse(source, filename=str(path))
    readers = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_verified_source"
    ]
    if len(readers) != 1:
        raise SystemExit("Expected exactly one baseline _verified_source function")
    namespace = vars(ulb_benchmark).copy()
    exec(compile(ast.Module(body=readers, type_ignores=[]), str(path), "exec"), namespace)

    test_path = Path(__file__).resolve().parents[1] / "tests" / "test_ulb_benchmark.py"
    spec = importlib.util.spec_from_file_location("ulb_snapshot_regression_tests", test_path)
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    suite = unittest.TestSuite(tests.UlbBenchmarkTests(name) for name in EXPECTED_FAILURES)
    output = StringIO()
    with patch.object(ulb_benchmark, "_verified_source", namespace["_verified_source"]):
        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    failures = {test._testMethodName: detail for test, detail in result.failures}
    expected = (
        result.testsRun == 2 and len(result.failures) == 2 and not result.errors and not result.skipped
        and set(failures) == set(EXPECTED_FAILURES)
        and all(
            failures[name].splitlines()[-1].startswith("AssertionError:")
            and failures[name].splitlines()[-1].endswith(message)
            for name, message in EXPECTED_FAILURES.items()
        )
    )
    print("Baseline negative-control output (both verified-byte assertions must fail):")
    print(output.getvalue())
    if not expected:
        raise SystemExit("Baseline did not reproduce exactly the two source-integrity assertion failures")
    print("Baseline negative control reproduced both expected source-integrity failures.")


if __name__ == "__main__":
    main()
