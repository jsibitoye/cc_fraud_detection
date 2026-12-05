"""Run the bounded, separately frozen ULB oversampling comparison on Windows."""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import uuid

from scripts.output_guard import validate_new_output
from scripts.run_synthetic_timing_pilot import (
    DISK_LIMIT, EVIDENCE_ROOT, ExtendedLimits, MEMORY_LIMIT, MONITOR_INTERVAL,
    NATIVE_THREAD_VARS, ROOT, WALL_LIMIT, WORKER_CUTOFF,
    _check, _disk, _job, _join_job, _memory, _winapi,
)


SOURCE = ("numpy", "scipy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "catboost", "joblib", "threadpoolctl")
PINNED_CODE = ("docs/research/ulb-treatment-protocol.md", "research_pipeline/ulb_benchmark.py",
               "research_pipeline/ulb_treatment_study.py", "scripts/run_ulb_treatments.py",
               "scripts/run_synthetic_timing_pilot.py", "scripts/output_guard.py")


def binding(revision=None):
    if revision is None:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {
        "project_revision_at_start": revision,
        "code_and_protocol_sha256": {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() for relative in PINNED_CODE},
        "python": sys.version.split()[0], "packages": {name: version(name) for name in SOURCE},
    }


def read_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_record(path, document):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(document, output, indent=2, allow_nan=False, sort_keys=True)
        output.write("\n")


def bounded_freeze(args):
    run = args.output.resolve()
    if args.resume:
        validate_new_output(run / f"resume-check-{uuid.uuid4().hex}.json", allowed_root=EVIDENCE_ROOT)
        original = read_record(run / "binding.json")
        if original != binding() or (run / "freeze.json").exists():
            raise ValueError("A completed or differently bound run cannot resume fitting")
        receipts = sorted(run.glob("compute-*.json"))
        if set(item.stem.removeprefix("starting-") for item in run.glob("starting-*.json")) != set(
            item.stem.removeprefix("compute-") for item in receipts
        ):
            raise ValueError("An interrupted attempt lacks measured resource usage. Preserve the partial run for review.")
        spent = sum(read_record(path)["seconds_elapsed"] for path in receipts)
    else:
        validate_new_output(run, allowed_root=EVIDENCE_ROOT)
        run.mkdir(exist_ok=False)
        write_record(run / "binding.json", binding())
        spent = 0.0
    remaining = WORKER_CUTOFF - spent
    if remaining <= 5:
        raise ValueError("No further fitting permitted within the original cumulative compute budget")

    kernel = _winapi()
    token = uuid.uuid4().hex
    name = f"Local\\CCFraudULB-{token}"
    job, affinity = _job(kernel, name)
    start = perf_counter()
    output = {"utc_start": datetime.now(timezone.utc).isoformat(), "spent_prior_attempts": spent,
              "memory_limit_bytes": MEMORY_LIMIT, "disk_limit_bytes": DISK_LIMIT, "wall_limit_seconds": WALL_LIMIT,
              "cpu_affinity_mask": affinity, "status": "failed"}
    write_record(run / f"starting-{token}.json", output)
    proc = None
    try:
        env = {**os.environ, **dict.fromkeys(NATIVE_THREAD_VARS, "1"), "PYTHONDONTWRITEBYTECODE": "1",
               "TEMP": str(run), "TMP": str(run), "MPLCONFIGDIR": str(run)}
        command = [sys.executable, "-B", "-m", "scripts.run_ulb_treatments", "freeze", "--output", str(run),
                   "--data", str(args.data.resolve()), "--worker-job", name, "--deadline", str(start + remaining)]
        proc = subprocess.Popen(command, cwd=ROOT, env=env)
        while proc.poll() is None:
            if perf_counter() - start >= remaining or _disk(run) >= DISK_LIMIT:
                _check(kernel.TerminateJobObject(job, 1))
                output["status"] = "resource_cutoff"
                break
            try:
                proc.wait(timeout=MONITOR_INTERVAL)
            except subprocess.TimeoutExpired:
                continue
        output["worker_exit"] = proc.wait()
        if output["worker_exit"] == 0:
            output["status"] = "passed"
        limits = ExtendedLimits()
        _check(kernel.QueryInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None))
        output["peak_job_commit_bytes"] = limits.peak_job_memory
    finally:
        kernel.CloseHandle(job)
        if proc is not None and proc.poll() is None:
            proc.wait(timeout=10)
        output.update(seconds_elapsed=perf_counter() - start, output_bytes=_disk(run))
        write_record(run / f"compute-{token}.json", output)
    print(json.dumps(output))
    return int(output["status"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--resume", action="store_true", help="Resume verified checkpoints within the original budget")
    parser.add_argument("--worker-job", help=argparse.SUPPRESS)
    parser.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase == "freeze" and args.worker_job is None:
        return bounded_freeze(args)
    if args.phase == "freeze":
        if args.deadline is None:
            parser.error("A verified worker lease and deadline are required")
        kernel = _winapi()
        _join_job(kernel, args.worker_job)
        from threadpoolctl import threadpool_limits

        from research_pipeline.ulb_treatment_study import freeze

        saved_binding = read_record(args.output / "binding.json")
        if saved_binding != binding(saved_binding["project_revision_at_start"]):
            raise ValueError("Worker code or environment differs from the study binding")
        with threadpool_limits(limits=1):
            digest = freeze(args.data, args.output, saved_binding, args.deadline, lambda: _memory(kernel))
        print(json.dumps({"freeze_sha256": digest, "evaluation_labels_read": False}))
        return 0
    if not args.freeze_sha256:
        parser.error("Evaluation requires the SHA-256 printed by the freeze phase")
    validate_new_output(args.output / "evaluation", allowed_root=EVIDENCE_ROOT)
    current = binding()["code_and_protocol_sha256"]
    if current != read_record(args.output / "freeze.json")["binding"]["code_and_protocol_sha256"]:
        raise ValueError("Scoring and protocol code differ from the frozen evidence")
    from threadpoolctl import threadpool_limits

    from research_pipeline.ulb_treatment_study import evaluate

    with threadpool_limits(limits=1):
        result = evaluate(args.data, args.output, args.freeze_sha256)
    print(json.dumps({"evaluate_sha256": result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
