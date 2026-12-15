"""Chronological cohorts for the original ULB/Worldline credit-card release."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import shutil
from tempfile import TemporaryFile

import numpy as np
import pandas as pd


ULB_FEATURES = tuple(f"V{number}" for number in range(1, 29)) + ("Amount",)
PREDICTORS = ("Time", *ULB_FEATURES)
SOURCE_COLUMNS = (*PREDICTORS, "Class")
DEVELOPMENT_ROLES = ("fit", "calibration", "validation")
PARTITION_ROLES = (*DEVELOPMENT_ROLES, "final")
PARTITION_PERCENTAGES = (60, 75, 85)
LABEL_DELAY_SECONDS = 3_600
ROW_ID = "source_row"


@dataclass(frozen=True)
class Partition:
    features: pd.DataFrame
    labels: pd.Series
    time: pd.Series


@contextmanager
def _verified_source(path: Path, expected_sha256: str):
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("A trusted SHA-256 digest is required for the source CSV")
    if not path.is_file():
        raise ValueError("The benchmark source must be a local regular file")
    # Hash and parse the same private snapshot. Rewinding the original handle
    # would allow an in-place source edit to change already-verified bytes.
    with TemporaryFile(mode="w+b", prefix="ulb-verified-") as stream:
        with path.open("rb") as source:
            shutil.copyfileobj(source, stream, length=1024 * 1024)
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256.lower():
            raise ValueError("Source CSV SHA-256 differs from the declared release")
        stream.seek(0)
        yield stream


def _read_predictors(path: Path, expected_sha256: str) -> pd.DataFrame:
    with _verified_source(path, expected_sha256) as stream:
        header = pd.read_csv(stream, nrows=0, encoding="utf-8-sig")
        if tuple(header.columns) != SOURCE_COLUMNS:
            raise ValueError("Source CSV does not have the original ULB column order and names")
        stream.seek(0)
        data = pd.read_csv(
            stream, usecols=PREDICTORS, dtype=np.float64, skip_blank_lines=False,
            float_precision="round_trip", encoding="utf-8-sig",
        )
    if not isinstance(data.index, pd.RangeIndex) or len(data) == 0:
        raise ValueError("Source CSV must contain uniformly structured transaction rows")
    if not np.isfinite(data.to_numpy()).all() or (data[["Time", "Amount"]] < 0).any().any():
        raise ValueError("ULB predictors must be finite, with nonnegative Time and Amount")
    data.index.name = ROW_ID
    return data


def _read_labels(path: Path, expected_sha256: str, row_ids: pd.Index) -> pd.Series:
    physical_rows = {int(row_id) + 1 for row_id in row_ids}  # CSV header occupies row zero.
    if not physical_rows or len(physical_rows) != len(row_ids):
        raise ValueError("Label selection requires a nonempty set of distinct source rows")
    with _verified_source(path, expected_sha256) as stream:
        labels = pd.read_csv(
            stream, usecols=["Class"], dtype={"Class": "string"}, nrows=len(physical_rows),
            skiprows=lambda row: row != 0 and row not in physical_rows,
            skip_blank_lines=False, encoding="utf-8-sig",
        )["Class"]
    if len(labels) != len(physical_rows) or not labels.isin(("0", "1")).all():
        raise ValueError("Selected ULB labels must be explicit binary values")
    labels.index = pd.Index(sorted(row - 1 for row in physical_rows), name=ROW_ID)
    return labels.reindex(row_ids).astype(np.int8)


def _partition_slices(data: pd.DataFrame) -> dict[str, slice]:
    times = data["Time"].to_numpy()
    if len(times) < len(PARTITION_ROLES):
        raise ValueError("The retained cohort is too small for four chronological roles")
    ends = [0]
    for percent in PARTITION_PERCENTAGES:
        target_count = (len(times) * percent + 99) // 100
        ends.append(int(np.searchsorted(times, times[target_count - 1], side="right")))
    ends.append(len(times))
    if any(left >= right for left, right in zip(ends, ends[1:])):
        raise ValueError("Elapsed-time ties prevent four distinct chronological roles")
    return {role: slice(left, right) for role, left, right in zip(PARTITION_ROLES, ends, ends[1:])}


def _row_id_digest(rows: pd.Index) -> str:
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


class UlbCohort:
    """Read only the label subsets requested by the selected benchmark phase."""

    def __init__(self, source: Path, source_sha256: str, predictors: pd.DataFrame):
        self._source = source
        self._source_sha256 = source_sha256.lower()
        self._source_rows = len(predictors)
        self._source_already_sorted = bool(predictors["Time"].is_monotonic_increasing)
        repeated = predictors.duplicated(keep=False)
        self._duplicate_rows = int(repeated.sum())
        self._duplicate_groups = len(predictors.loc[repeated].drop_duplicates())
        # Exclusion is label blind. A repeated record cannot affect any phase, including
        # where eventual labels of otherwise identical records conflict.
        self._predictors = predictors.loc[~repeated].sort_values("Time", kind="stable")
        self._splits = _partition_slices(self._predictors)

    def _rows(self, role: str) -> pd.DataFrame:
        return self._predictors.iloc[self._splits[role]]

    def _mature(self, role: str) -> pd.DataFrame:
        assigned = self._rows(role)
        return assigned.loc[assigned["Time"] <= assigned["Time"].iloc[-1] - LABEL_DELAY_SECONDS]

    def development(self) -> dict[str, Partition]:
        subsets = {role: self._mature(role) for role in DEVELOPMENT_ROLES}
        empty = [role for role, subset in subsets.items() if subset.empty]
        if empty:
            raise ValueError(f"No mature labels at the role cutoffs: {', '.join(empty)}")
        row_ids = subsets["fit"].index.append([subsets[role].index for role in DEVELOPMENT_ROLES[1:]])
        labels = _read_labels(self._source, self._source_sha256, row_ids)
        return {
            role: Partition(rows.loc[:, ULB_FEATURES].copy(), labels.loc[rows.index].copy(), rows["Time"].copy())
            for role, rows in subsets.items()
        }

    def final_features(self) -> pd.DataFrame:
        return self._rows("final").loc[:, ULB_FEATURES].copy()

    def final_time(self) -> pd.Series:
        return self._rows("final")["Time"].copy()

    def final_labels(self) -> pd.Series:
        """Join the eventual final labels after the benchmark scores are frozen."""
        return _read_labels(self._source, self._source_sha256, self._rows("final").index)

    def metadata(self) -> dict:
        result = {
            "source_sha256": self._source_sha256,
            "source_rows": self._source_rows,
            "source_already_sorted": self._source_already_sorted,
            "duplicate_groups_excluded": self._duplicate_groups,
            "duplicate_rows_excluded": self._duplicate_rows,
            "label_delay_seconds": LABEL_DELAY_SECONDS,
            "row_id_convention": "Zero-based CSV data row before chronological sorting",
            "partitions": {},
        }
        for role in PARTITION_ROLES:
            assigned = self._rows(role)
            eligible = self._mature(role) if role in DEVELOPMENT_ROLES else assigned
            metadata = {
                "assigned_rows": len(assigned),
                "eligible_rows": len(eligible),
                "first_elapsed_second": float(assigned["Time"].iloc[0]),
                "last_elapsed_second": float(assigned["Time"].iloc[-1]),
                "eligible_row_id_sha256": _row_id_digest(eligible.index),
            }
            if role in DEVELOPMENT_ROLES:
                metadata["maturity_cutoff_elapsed_second"] = metadata["last_elapsed_second"]
                metadata["delay_excluded_rows"] = len(assigned) - len(eligible)
            result["partitions"][role] = metadata
        return result


def load_ulb(path: Path, expected_sha256: str) -> UlbCohort:
    """Validate the authorized source digest and read only its predictor columns."""
    source = Path(path)
    return UlbCohort(source, expected_sha256, _read_predictors(source, expected_sha256))
