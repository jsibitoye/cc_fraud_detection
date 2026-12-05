"""Preserve the existing research evidence without changing its bytes.

Only tracked files and the explicitly listed local artifact locations are
captured. A new external snapshot and a new manifest are required for capture.
Verification is read-only. This is a local recovery copy, not off-site backup.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


LOCAL_EVIDENCE = ("archive", ".old", "data/archive")
MODEL_SUFFIXES = {".joblib", ".pkl", ".pickle", ".cbm"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contained_file(root: Path, relative: str) -> Path:
    path = root / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Evidence path escapes root: {relative}")
    if path.is_symlink():
        raise ValueError(f"Evidence symlink is unsupported: {relative}")
    return path


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def collect_paths(root: Path) -> tuple[list[str], set[str]]:
    tracked = set(git(root, "ls-files", "-z").decode("utf-8").strip("\0").split("\0")) - {""}
    paths = set(tracked)
    for location in LOCAL_EVIDENCE:
        directory = root / location
        if directory.exists():
            for path in directory.rglob("*"):
                if path.is_file() and not any(p in SKIP_DIRS for p in path.relative_to(root).parts):
                    paths.add(path.relative_to(root).as_posix())
    for directory in root.glob("results*"):
        if directory.is_dir():
            for path in directory.rglob("*"):
                if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES:
                    paths.add(path.relative_to(root).as_posix())
    return sorted(paths), tracked


def verify(root: Path, manifest: dict) -> list[str]:
    errors = []
    for entry in manifest["files"]:
        path = contained_file(root, entry["path"])
        if not path.is_file():
            errors.append(f"MISSING {entry['path']}")
        elif path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
            errors.append(f"CHANGED {entry['path']}")
    return errors


def capture(root: Path, snapshot: Path, output: Path, expected_revision: str) -> dict:
    root, snapshot, output = root.resolve(), snapshot.resolve(), output.resolve()
    revision = git(root, "rev-parse", "HEAD").decode().strip()
    if revision != expected_revision:
        raise ValueError(f"Expected {expected_revision}; found {revision}")
    if git(root, "status", "--porcelain", "--untracked-files=no").strip():
        raise ValueError("Tracked working files must be clean before capture")
    if snapshot.is_relative_to(root) or root.is_relative_to(snapshot):
        raise ValueError("Snapshot must be outside and not contain the repository")
    if snapshot.exists() or output.exists():
        raise FileExistsError("Capture refuses an existing snapshot or manifest")
    paths, tracked = collect_paths(root)
    snapshot.mkdir(parents=True, exist_ok=False)
    entries = []
    for number, relative in enumerate(paths, start=1):
        source = contained_file(root, relative)
        target = contained_file(snapshot, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(source)
        shutil.copy2(source, target)
        if sha256(target) != digest or sha256(source) != digest:
            raise RuntimeError(f"Copy verification failed or source changed: {relative}")
        entries.append({"path": relative, "size": source.stat().st_size,
                        "sha256": digest, "git_tracked": relative in tracked})
        if number % 250 == 0:
            print(f"Verified {number}/{len(paths)} copied files", flush=True)
    bundle = snapshot / "baseline-repository.bundle"
    git(root, "bundle", "create", str(bundle), "HEAD")
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline_revision": revision,
        "hash_algorithm": "sha256",
        "scope": "Git tracked files plus archive, .old, data/archive and result model artifacts",
        "file_count": len(entries),
        "total_bytes": sum(entry["size"] for entry in entries),
        "git_bundle_sha256": sha256(bundle),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": sorted(
                (f"{d.metadata['Name']}=={d.version}" for d in distributions()), key=str.lower
            ),
        },
        "files": entries,
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    with (snapshot / "evidence-manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "verify"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--expected-revision")
    args = parser.parse_args()
    if args.action == "capture":
        if not args.snapshot or not args.expected_revision:
            parser.error("capture requires --snapshot and --expected-revision")
        result = capture(args.root, args.snapshot, args.manifest, args.expected_revision)
        print(json.dumps({k: result[k] for k in ("baseline_revision", "file_count", "total_bytes")}))
        return 0
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    errors = verify(args.root, manifest)
    print(json.dumps({"checked": len(manifest["files"]), "errors": errors}, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
