"""No training is executed; exercise guards at helpers and real entrypoints."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import output_guard
import run_experiments_standard as experiments
import tune_thresholds
import compare_experiment_results
import run_full_post_training_pipeline as postprocess


class OutputGuardTests(unittest.TestCase):
    def test_fresh_output_and_existing_file_or_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            path = output_guard.create_new_output(root / "new", allowed_root=root)
            (path / "evidence.txt").write_text("retain", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                output_guard.create_new_output(path, allowed_root=root)
            with self.assertRaises(FileExistsError):
                output_guard.create_new_output(path / "evidence.txt", allowed_root=root)
            self.assertEqual((path / "evidence.txt").read_text(), "retain")

    def test_traversal_root_and_outside_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            for path in (root, root / ".." / "escape", root / "x" / ".." / "inside", root.parent / "elsewhere"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    output_guard.create_new_output(path, allowed_root=root)
            self.assertFalse(root.exists())

    def test_redirected_parent_cannot_escape_output_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            target = Path(directory) / "protected"
            root.mkdir()
            target.mkdir()
            sentinel = target / "retained.txt"
            sentinel.write_text("retain", encoding="utf-8")
            link = root / "redirect"
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                               check=True, capture_output=True, text=True)
            else:
                link.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "Redirected"):
                output_guard.create_new_output(link / "attempt", allowed_root=root)
            self.assertFalse((target / "attempt").exists())
            self.assertEqual(sentinel.read_text(), "retain")

    def test_overlapping_outputs(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(output_guard, "RUNS_ROOT", Path(directory)):
            root = Path(directory)
            for paths in ([root / "a", root / "a"], [root / "a", root / "a" / "b"]):
                with self.assertRaises(ValueError):
                    output_guard.validate_distinct_outputs(paths)
            output_guard.validate_distinct_outputs([root / "a", root / "b"])

    def _check_dangling_link(self, kind, target_inside=False):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "runs"
            link = root if kind == "root" else root / "redirect"
            target = root / "absent" if target_inside else base / "outside" / "absent"
            link.parent.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                               check=True, capture_output=True, text=True)
            else:
                link.symlink_to(target, target_is_directory=True)
            try:
                self.assertFalse(target.exists())
                with self.assertRaisesRegex(ValueError, "Redirected"):
                    output_guard.create_new_output(link / "new", allowed_root=root)
                self.assertFalse(target.exists())
                self.assertFalse((base / "outside").exists())
            finally:
                if os.name == "nt":
                    link.rmdir()  # Our junction only; never traverse the target.
                else:
                    link.unlink()

    def test_dangling_configured_root_rejected_before_external_creation(self):
        self._check_dangling_link("root")

    def test_dangling_parent_rejected_before_target_creation(self):
        for inside in (False, True):
            with self.subTest(target_inside=inside):
                self._check_dangling_link("parent", target_inside=inside)

    def test_training_cli_rejects_protected_output_before_loading_data(self):
        with patch.object(sys, "argv", ["run_experiments_standard.py", "--outdir", str(ROOT / "results_standard_research_clean")]), \
             patch.object(experiments, "find_version_files", side_effect=AssertionError("must not load data")):
            with self.assertRaises(ValueError):
                experiments.main()

    def test_direct_version_entrypoint_rejects_existing_or_escaped_output(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(output_guard, "RUNS_ROOT", Path(directory)), \
             patch.object(experiments, "load_dataset", side_effect=AssertionError("must not load data")):
            root = Path(directory)
            (root / "v3").mkdir()
            with self.assertRaises(FileExistsError):
                experiments.evaluate_version(Path("unused.csv"), "v3", False, root)
            with self.assertRaises(ValueError):
                experiments.evaluate_version(Path("unused.csv"), "../escaped", False, root)

    def test_postprocessing_destinations_are_guarded(self):
        protected = str(ROOT / "results_standard_research_clean")
        cases = [
            (compare_experiment_results, ["--no_smote", "unused.csv", "--smote", "unused.csv", "--outdir", protected]),
            (tune_thresholds, ["--predictions_root", str(ROOT / "results_standard_research_clean"), "--outdir", protected]),
            (postprocess, ["--no_smote_threshold_outdir", protected, "--smote_threshold_outdir", "runs/b", "--comparison_outdir", "runs/c"]),
        ]
        for module, args in cases:
            with self.subTest(module=module.__name__), patch.object(sys, "argv", [module.__name__, *args]):
                with self.assertRaises(ValueError):
                    module.main()


if __name__ == "__main__":
    unittest.main()
