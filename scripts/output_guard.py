"""Protect baseline evidence by confining new run outputs to fresh runs/ paths.

This guards operator mistakes in supported entrypoints, not malicious concurrent
filesystem modification. Historical/archived entrypoints are not authorized.
"""
from pathlib import Path
import stat

RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs"


def validate_new_output(path: Path, *, allowed_root: Path | None = None) -> Path:
    candidate = Path(path)
    root = Path(allowed_root) if allowed_root is not None else RUNS_ROOT
    if ".." in candidate.parts:
        raise ValueError("Parent traversal is forbidden in output paths")
    # Do not allow a substituted runs root or any redirected parent component.
    for ancestor in (root, *root.parents, candidate, *candidate.parents):
        try:
            info = ancestor.lstat()  # Inspect the link itself, including a missing target.
        except FileNotFoundError:
            continue  # An ordinary not-yet-created directory is supported.
        is_reparse = bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        if stat.S_ISLNK(info.st_mode) or is_reparse or ancestor.absolute() != ancestor.resolve():
            raise ValueError(f"Redirected output path is unsupported: {ancestor}")
    resolved, root = candidate.resolve(), root.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"New output must be a fresh descendant of {root}")
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {resolved}")
    return resolved


def create_new_output(path: Path, *, allowed_root: Path | None = None) -> Path:
    resolved = validate_new_output(path, allowed_root=allowed_root)
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def validate_distinct_outputs(paths: list[Path]) -> None:
    resolved = [validate_new_output(path) for path in paths]
    for index, left in enumerate(resolved):
        for right in resolved[index + 1:]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError("Output destinations must be distinct and non-overlapping")
