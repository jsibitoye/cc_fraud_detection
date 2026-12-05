"""Exercise the public local scoring command with a small software fixture."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from research_pipeline.score_cli import MAX_INPUT_BYTES, MAX_INPUT_ROWS, main
from scripts.make_registry_fixture import build_registry_fixture


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_REVISION = "f5a6855f2804a560fe3f9afcfc57a6619958835d"


class RegistryCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.fixture = Path(scratch.name) / "fixture"
        cls.digest = build_registry_fixture(cls.fixture, FIXTURE_REVISION)
        cls.records = json.loads((cls.fixture / "records.json").read_text(encoding="utf-8"))

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def args(self, command, model_id="fixture-all", *, fixture=None, digest=None, **options):
        values = [
            command, "--registry", str(fixture or self.fixture), "--registry-sha256",
            digest or self.digest, "--model-id", model_id,
        ]
        if command == "score":
            options = {"purpose": "research-fixture", "input": self.fixture / "records.json", **options}
        for key, value in options.items():
            values += [f"--{key}", str(value)]
        return values

    def run_cli(self, args):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(args)
        return result, stdout.getvalue(), stderr.getvalue()

    def score(self, args):
        result, stdout, stderr = self.run_cli(args)
        self.assertEqual(result, 0, stderr)
        return json.loads(stdout)["scores"]

    def test_fresh_process_inspects_then_applies_explicit_policy_in_batch(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        inspect = subprocess.run(
            [sys.executable, "-B", "-m", "research_pipeline.score_cli", *self.args("inspect")],
            cwd=ROOT, env=environment, check=True, capture_output=True, text=True, timeout=30,
        )
        registry = json.loads(inspect.stdout)
        self.assertEqual(registry["registry_sha256"], self.digest)
        self.assertEqual(registry["metadata"]["policy"]["threshold"], 0)
        all_scores = self.score(self.args("score"))
        no_scores = self.score(self.args("score", "fixture-none"))
        self.assertEqual(len(all_scores), 2)
        for all_entry, none_entry in zip(all_scores, no_scores):
            self.assertIs(all_entry["review"], True)
            self.assertIs(none_entry["review"], False)
            self.assertEqual(all_entry["score"], none_entry["score"])
            self.assertEqual(all_entry["input_fingerprint"], none_entry["input_fingerprint"])
            self.assertEqual(all_entry["score_semantics"], "uncalibrated_fraud_score")

    def test_one_record_matches_batch_with_reversed_input_keys(self):
        record = dict(reversed(list(self.records[0].items())))
        single = self.root / "single.json"
        single.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(self.score(self.args("score", input=single)), self.score(self.args("score"))[:1])

    def test_score_exactly_at_registered_threshold_is_flagged_for_review(self):
        threshold = self.score(self.args("score"))[0]["score"]
        tied = self.root / "tied"
        shutil.copytree(self.fixture, tied)
        registry = tied / "registry.json"
        manifest = json.loads(registry.read_text(encoding="utf-8"))
        manifest["models"][0]["policy"]["threshold"] = threshold
        content = json.dumps(manifest, allow_nan=False).encode()
        registry.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        first = self.score(self.args("score", fixture=tied, digest=digest))[0]
        self.assertEqual(first["score"], first["threshold"])
        self.assertIs(first["review"], True)

    def test_metadata_inspection_can_succeed_without_working_model_file(self):
        damaged = self.root / "damaged"
        shutil.copytree(self.fixture, damaged)
        (damaged / "fixture.cbm").write_bytes(b"wrong native artifact")
        result, stdout, stderr = self.run_cli(self.args("inspect", fixture=damaged))
        self.assertEqual(result, 0, stderr)
        self.assertEqual(json.loads(stdout)["metadata"]["id"], "fixture-all")
        result, stdout, stderr = self.run_cli(self.args("score", fixture=damaged))
        self.assertEqual(result, 2)
        self.assertEqual(stdout, "")
        self.assertTrue(stderr)

    def test_rejects_invalid_input_without_creating_output(self):
        examples = (
            (b'{"Amount": 1, "Amount": 2}', "duplicate keys"),
            (b'{"Amount": Infinity}', "cannot contain Infinity"),
            (b'{"Amount": 1e400}', "finite floats"),
            (b'{"Amount": 1e-400}', "finite floats"),
            (b'{"Amount": [1]}', "scalars or null"),
            (b'[{"Amount": 1}, {"Category": null}]', "same fields"),
            (json.dumps([{"Amount": 1}] * (MAX_INPUT_ROWS + 1)).encode(), "JSON records"),
            (b" " * (MAX_INPUT_BYTES + 1), "exceeds"),
        )
        source = self.root / "invalid.json"
        output = self.root / "output.json"
        for payload, message in examples:
            with self.subTest(error=message):
                source.write_bytes(payload)
                result, stdout, stderr = self.run_cli(self.args("score", input=source, output=output))
                self.assertEqual(result, 2)
                self.assertEqual(stdout, "")
                self.assertIn(message, stderr)
                self.assertFalse(output.exists())

    def test_does_not_overwrite_output_or_publish_for_wrong_purpose(self):
        output = self.root / "scored.json"
        invalid = self.root / "blocked.json"
        result, stdout, stderr = self.run_cli(self.args("score", purpose="research-replay", output=invalid))
        self.assertEqual(result, 2)
        self.assertEqual(stdout, "")
        self.assertTrue(stderr)
        self.assertFalse(invalid.exists())
        result, stdout, stderr = self.run_cli(self.args("score", output=output))
        self.assertEqual(result, 0, stderr)
        self.assertEqual(stdout, "")
        original = output.read_bytes()
        self.assertEqual(len(json.loads(original)["scores"]), 2)
        result, stdout, stderr = self.run_cli(self.args("score", "fixture-none", output=output))
        self.assertEqual(result, 2)
        self.assertIn("overwrite", stderr)
        self.assertEqual(output.read_bytes(), original)

    def test_preserves_numeric_semantics_before_preprocessing(self):
        source = self.root / "record.json"
        examples = (
            ("Amount", True, "without Boolean coercion"),
            ("Hour", False, "without Boolean coercion"),
            ("MerchantRisk", True, "without Boolean coercion"),
            ("MerchantRisk", "1e-400", "would round to zero"),
            ("MerchantRisk", "1.00000000000000001", "between zero and one"),
            ("Hour", "11.00000000000000001", "permitted integer value"),
        )
        for column, value, message in examples:
            with self.subTest(column=column, value=value):
                source.write_text(json.dumps({**self.records[0], column: value}), encoding="utf-8")
                result, stdout, stderr = self.run_cli(self.args("score", input=source))
                self.assertEqual(result, 2)
                self.assertEqual(stdout, "")
                self.assertIn(message, stderr)
        source.write_text(json.dumps({**self.records[0], "IsNightTransaction": False}), encoding="utf-8")
        self.assertEqual(len(self.score(self.args("score", input=source))), 1)

    def test_bare_json_numbers_cannot_round_into_valid_feature_values(self):
        source = self.root / "record.json"
        environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        examples = (
            ("MerchantRisk", "1.00000000000000001", "between zero and one"),
            ("Hour", "11.00000000000000001", "permitted integer value"),
            ("HighAmountFlag", "0.99999999999999999", "permitted integer value"),
        )
        for column, token, message in examples:
            with self.subTest(column=column, token=token):
                output = self.root / f"blocked-{column}.json"
                document = json.dumps({**self.records[0], column: "RAW_NUMBER"})
                source.write_text(document.replace('"RAW_NUMBER"', token), encoding="utf-8")
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "research_pipeline.score_cli",
                     *self.args("score", input=source, output=output)],
                    cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)
                self.assertFalse(output.exists())

    def test_bare_json_numbers_keep_the_existing_float_fingerprint(self):
        source = self.root / "record.json"
        document = json.dumps({**self.records[0], "MerchantRisk": "RAW_NUMBER"})
        document = document.replace('"RAW_NUMBER"', "0.1234567890123456789")
        source.write_text(document, encoding="utf-8")
        original = json.loads(document)
        schema = json.loads((self.fixture / "registry.json").read_text(encoding="utf-8"))["models"][0]["input_schema"]
        features = schema["features"]
        encoded = json.dumps([schema["version"], features, [original[name] for name in features]], separators=(",", ":"))
        result = self.score(self.args("score", input=source))[0]
        self.assertEqual(result["input_fingerprint"], hashlib.sha256(encoded.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    unittest.main()
