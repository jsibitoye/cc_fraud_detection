"""Inspect or score an explicitly selected artifact from a trusted local registry."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from research_pipeline.model_registry import ModelRegistry, RegistryError, checked_feature_float
from scripts.output_guard import validate_new_output


MAX_INPUT_BYTES = 1024 * 1024
MAX_INPUT_ROWS = 1000


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Input JSON objects cannot contain duplicate keys")
        result[key] = value
    return result


def _finite_json_number(value: str) -> Decimal | float:
    number = float(value)
    significand = value.lower().partition("e")[0]
    underflows = number == 0 and any(digit in "123456789" for digit in significand)
    if not math.isfinite(number) or underflows:
        raise ValueError("Input JSON numbers must be representable as finite floats")
    # Preserve nonzero tokens for field-aware validation before conversion.
    return Decimal(value) if number else number


def _reject_constant(value: str):
    raise ValueError(f"Input JSON cannot contain {value}")


def _load_frame(path: Path):
    import pandas as pd

    if not path.is_file():
        raise ValueError("Input must be a regular UTF-8 JSON file")
    with path.open("rb") as source:
        payload = source.read(MAX_INPUT_BYTES + 1)
    if len(payload) > MAX_INPUT_BYTES:
        raise ValueError(f"Input exceeds {MAX_INPUT_BYTES} bytes")
    try:
        document = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_float=_finite_json_number,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Input must contain valid, flat UTF-8 JSON records") from error

    records = [document] if isinstance(document, dict) else document
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_INPUT_ROWS:
        raise ValueError(f"Input must contain between 1 and {MAX_INPUT_ROWS} JSON records")
    if any(not isinstance(record, dict) or not record for record in records):
        raise ValueError("Every record must be a nonempty JSON object")
    fields = set(records[0])
    for record in records:
        if set(record) != fields:
            raise ValueError("Every record must contain the same fields; use null for a missing value")
        if any(isinstance(value, (list, dict)) for value in record.values()):
            raise ValueError("Feature values must be JSON scalars or null")
        for field, value in record.items():
            if isinstance(value, Decimal):
                record[field] = checked_feature_float(field, value)
    return pd.DataFrame(records, dtype=object)


def _emit(payload: dict, destination: Path | None) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if destination is None:
        sys.stdout.write(serialized)
        return
    # Write in the same directory, then publish without replacing a target that
    # a concurrent run may have created since the preflight.
    with tempfile.TemporaryDirectory(prefix=".cc-fraud-score-", dir=destination.parent) as staging:
        complete = Path(staging) / "result.json"
        complete.write_text(serialized, encoding="utf-8", newline="\n")
        if os.name == "nt":
            os.rename(complete, destination)
        else:
            os.link(complete, destination)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cc-fraud-score",
        description="Inspect or score an explicitly selected trusted local research model.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Read metadata without loading model artifacts")
    score = commands.add_parser("score", help="Apply the registered decision policy to JSON records")
    for command in (inspect, score):
        command.add_argument("--registry", required=True, type=Path, help="Trusted local registry directory")
        command.add_argument("--registry-sha256", required=True, help="Trusted SHA-256 of registry.json")
        command.add_argument("--model-id", required=True, help="Exact model or policy entry ID")
        command.add_argument("--output", type=Path, help="New JSON file in an existing directory; default: stdout")
    score.add_argument("--purpose", required=True, help="Permitted purpose recorded in the registry entry")
    score.add_argument(
        "--input", required=True, type=Path,
        help=f"UTF-8 JSON object or array of up to {MAX_INPUT_ROWS} flat objects ({MAX_INPUT_BYTES} bytes)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        destination = args.output
        if destination is not None:
            destination = validate_new_output(destination, allowed_root=destination.parent)
        registry = ModelRegistry.open(args.registry, expected_sha256=args.registry_sha256)
        result = {
            "schema_version": 1,
            "registry_sha256": args.registry_sha256.lower(),
            "model_id": args.model_id,
        }
        if args.command == "inspect":
            result["metadata"] = registry.inspect(args.model_id)
        else:
            frame = _load_frame(args.input)
            model = registry.load(args.model_id, purpose=args.purpose)
            result.update(purpose=args.purpose, scores=model.score(frame))
        _emit(result, destination)
    except (RegistryError, OSError, ValueError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
