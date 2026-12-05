"""Tiny, no-classifier probes of the supervisor's R1-R4 findings.

Run before corrections under run_m1a_checks.ps1 -ReproduceReview. All link
targets are disposable descendants of a temporary directory, never evidence.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from research_pipeline.catboost_v2 import FittedCatBoostPreprocessorV2
from scripts.output_guard import create_new_output
from scripts.preserve_baseline import sha256
from scripts.verify_m1a import peak_working_set_bytes


def observe(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = call()
            result = {"accepted": True, "value": value}
        except Exception as error:
            result = {"accepted": False, "error_type": type(error).__name__, "message": str(error)}
        result["warnings"] = [str(w.message) for w in caught]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite evidence")
    result = {"purpose": "Pre-correction environment-specific reproduction; acceptance is a demonstrated defect",
              "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "python": platform.python_version(), "platform": platform.platform(), "pandas": pd.__version__,
              "source_sha256": {name: sha256(ROOT / name) for name in
                                ("research_pipeline/catboost_v2.py", "scripts/output_guard.py", "scripts/verify_m1a.py")}}
    result["R1"] = {}
    for kind in ("configured_root", "parent_component"):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "runs"
            external = base / "outside" / "absent_target"
            link = root if kind == "configured_root" else root / "redirect"
            link.parent.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(external)],
                                      capture_output=True, text=True, check=True)
                link_type = "Windows junction created with mklink /J"
            else:
                link.symlink_to(external, target_is_directory=True)
                link_type = "directory symlink"
            try:
                probe = observe(lambda: str(create_new_output(link / "new", allowed_root=root)))
                probe.update(link_type=link_type, external_created=external.exists(),
                             external_output_created=(external / "new").exists())
                result["R1"][kind] = probe
            finally:
                if sys.platform == "win32":
                    link.rmdir()  # Remove only our temporary junction, never its target.
                else:
                    link.unlink()
    training = pd.DataFrame({"Amount": [10., 20.], "CardRisk": [.2, .8]})
    result["R2"] = {}
    probes = {"complex": ("CardRisk", [.2 + 7j, .8 + 0j]),
              "complex_nonfinite": ("CardRisk", [complex(.2, float("inf")), .8 + 0j]),
              "datetime": ("Amount", pd.to_datetime(["2025-01-01", "2025-01-02"])),
              "timedelta": ("Amount", pd.to_timedelta([1, 2], unit="D")),
              "empty_string": ("CardRisk", ["", ".8"])}
    for label, (column, values) in probes.items():
        frame = training.copy()
        frame[column] = values
        fitted = FittedCatBoostPreprocessorV2().fit(training)
        result["R2"][label] = {
            "transform": observe(lambda: fitted.transform(frame)[column].tolist()),
            "fit": observe(lambda: FittedCatBoostPreprocessorV2().fit_transform(frame)[column].tolist()),
        }
    amount_train = pd.DataFrame({"Amount": [.1, .2], "Category": ["A", "A"],
                                 "AmountToCategoryMedian": [1., 1.], "AmountZScoreByCategory": [0., 0.]})
    fitted = FittedCatBoostPreprocessorV2().fit(amount_train)
    result["R3"] = observe(lambda: fitted.transform(amount_train.iloc[[0]].assign(Amount=1e308)).iloc[0].to_dict())
    left, right = pd.DataFrame({"x": [.2]}), pd.DataFrame({"x": [.200001]})
    result["R4"] = {"submitted_comparator": observe(lambda: pd.testing.assert_frame_equal(left, right, check_dtype=False)),
                    "explicit_exact_comparator": observe(lambda: pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True))}
    result["worker_peak_working_set_bytes"] = peak_working_set_bytes()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
