"""Source validation and point-in-time predictors for the Handbook simulation."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_COLUMNS = (
    "TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT",
    "TX_TIME_SECONDS", "TX_TIME_DAYS", "TX_FRAUD", "TX_FRAUD_SCENARIO",
)
LABEL_COLUMNS = ("TX_FRAUD", "TX_FRAUD_SCENARIO")
SOURCE_ROWS = 1_754_155
SNAPSHOT_LIMIT = 256 * 1024**2
DAYS = 183
DAY_SECONDS = 86_400
ROLE_RANGES = {"fit": (0, 56), "tune": (63, 84), "calibration": (91, 105),
               "selection": (112, 133), "final": (140, 183)}
FIT_LIMIT = 20_000
FIT_SEEDS = (1701, 1703, 1704)
SIGNATURE = ("CUSTOMER_ID", "TERMINAL_ID", "TX_TIME_SECONDS", "amount_cents")
WINDOWS = (1, 7, 30)
FEATURES = {"A": ("amount",), "B/D": ("log_amount", "time_of_day")}
FEATURES["E"] = (*FEATURES["B/D"], *(f"{field}_{days}d" for days in WINDOWS
                                for field in ("customer_count", "customer_average", "terminal_count")),
                 "relative_amount_7d")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_bytes(path: Path, expected_sha: str, mismatch: str) -> bytes:
    """Verify a bounded, immutable copy. Consumers never reopen the checked path."""
    with path.open("rb") as source, BytesIO() as buffer:
        while chunk := source.read(1024**2):
            if buffer.tell() + len(chunk) > SNAPSHOT_LIMIT:
                raise ValueError(f"Handbook input exceeds the snapshot limit: {path.name}")
            buffer.write(chunk)
        snapshot = buffer.getvalue()
    if hashlib.sha256(snapshot).hexdigest() != expected_sha:
        raise ValueError(mismatch)
    return snapshot


def _read_csv(snapshot: bytes, **options) -> pd.DataFrame:
    # File-like inputs have no filename for pandas to infer gzip compression.
    compression = "gzip" if snapshot.startswith(b"\x1f\x8b") else None
    with BytesIO(snapshot) as stream:
        return pd.read_csv(stream, compression=compression, **options)


def read_predictors(snapshot: bytes) -> pd.DataFrame:
    columns = tuple(_read_csv(snapshot, nrows=0).columns)
    if len(columns) != len(SOURCE_COLUMNS) or set(columns) != set(SOURCE_COLUMNS):
        raise ValueError("The Handbook transaction schema does not match the pinned generator")
    frame = _read_csv(snapshot, usecols=SOURCE_COLUMNS[:-2], float_precision="round_trip")
    if len(frame) != SOURCE_ROWS or frame.isna().any().any():
        raise ValueError("Unexpected cardinality or missing predictor cells in the standard simulation")
    for name, low, high in (("TRANSACTION_ID", 0, SOURCE_ROWS - 1), ("TX_TIME_SECONDS", 0, DAYS * DAY_SECONDS - 1),
                            ("TX_TIME_DAYS", 0, DAYS - 1), ("CUSTOMER_ID", 0, 4999), ("TERMINAL_ID", 0, 9999)):
        vector = frame[name].to_numpy()
        if vector.dtype.kind not in "iu" or (vector < low).any() or (vector > high).any():
            raise ValueError(f"Invalid integer values in {name}")
    if not np.array_equal(frame["TRANSACTION_ID"], np.arange(SOURCE_ROWS)):
        raise ValueError("Expected consecutive chronological transaction IDs")
    seconds = frame["TX_TIME_SECONDS"].to_numpy()
    if (np.diff(seconds) < 0).any() or not np.array_equal(seconds // DAY_SECONDS, frame["TX_TIME_DAYS"]):
        raise ValueError("Elapsed simulation day must agree with chronological second")
    dates = pd.to_datetime(frame["TX_DATETIME"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    if not dates.eq(pd.to_datetime(seconds, unit="s", origin="2018-04-01")).all():
        raise ValueError("Calendar timestamp disagrees with simulation elapsed seconds")
    amounts = frame["TX_AMOUNT"].to_numpy()
    if amounts.dtype.kind not in "fiu" or not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Amounts must be finite nonnegative simulation units")
    cents = np.rint(amounts * 100).astype(np.int64)
    if not np.allclose(cents, amounts * 100, rtol=0, atol=1e-6):
        raise ValueError("Amounts have unexpected fractional-currency units")
    frame["amount_cents"] = cents
    return frame


def read_outcomes(snapshot: bytes, *, nrows: int | None = None) -> pd.DataFrame:
    labels = _read_csv(snapshot, usecols=LABEL_COLUMNS, nrows=nrows)
    fraud, scenario = (labels[column].to_numpy() for column in LABEL_COLUMNS)
    if fraud.dtype.kind not in "iu" or scenario.dtype.kind not in "iu":
        raise ValueError("Simulator labels and scenario codes must be integers")
    if not np.isin(fraud, (0, 1)).all() or not np.isin(scenario, (0, 1, 2, 3)).all():
        raise ValueError("Found labels outside the declared simulator definitions")
    if not np.array_equal(fraud != 0, scenario != 0):
        raise ValueError("Scenario code 0 must coincide with legitimate simulated outcome")
    return labels


def split_roles(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    repeated = frame.duplicated(list(SIGNATURE), keep=False).to_numpy()
    days = frame["TX_TIME_DAYS"].to_numpy()
    roles = {name: np.flatnonzero((days >= low) & (days < high) & ~repeated)
             for name, (low, high) in ROLE_RANGES.items()}
    for role in roles.values():
        if not len(role):
            raise ValueError("An evaluation role is empty after exclusions")
    for previous, next_part in zip(tuple(roles.values())[:-1], tuple(roles.values())[1:], strict=True):
        if days[previous[-1]] + 7 >= days[next_part[0]]:
            raise ValueError("Supervised roles lack a complete seven-day maturity gap")
    return roles, repeated


def sample_fit(fit_rows: np.ndarray, seed: int) -> np.ndarray:
    chosen = np.random.default_rng(seed).choice(fit_rows, size=min(FIT_LIMIT, len(fit_rows)), replace=False)
    return np.sort(chosen)


def _daily_prefix(entity, day, values, n_entities, n_days):
    daily = np.bincount(entity * n_days + day, weights=values, minlength=n_entities * n_days)
    return np.pad(daily.reshape(n_entities, n_days).cumsum(axis=1), ((0, 0), (1, 0)))


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Use current amount/time and aggregate each entity over strictly prior days."""
    amount = frame["TX_AMOUNT"].to_numpy(dtype=float)
    day = frame["TX_TIME_DAYS"].to_numpy()
    count_days = int(day.max()) + 1
    customer = frame["CUSTOMER_ID"].to_numpy()
    terminal = frame["TERMINAL_ID"].to_numpy()
    result = {"amount": amount, "log_amount": np.log1p(amount),
              "time_of_day": (frame["TX_TIME_SECONDS"].to_numpy() % DAY_SECONDS) / DAY_SECONDS}
    customer_counts = _daily_prefix(customer, day, None, int(customer.max()) + 1, count_days)
    customer_amounts = _daily_prefix(customer, day, amount, int(customer.max()) + 1, count_days)
    terminal_counts = _daily_prefix(terminal, day, None, int(terminal.max()) + 1, count_days)
    for width in WINDOWS:
        from_day = np.maximum(day - width, 0)
        count = customer_counts[customer, day] - customer_counts[customer, from_day]
        total = customer_amounts[customer, day] - customer_amounts[customer, from_day]
        average = np.divide(total, count, out=np.zeros_like(amount), where=count > 0)
        result[f"customer_count_{width}d"] = count
        result[f"customer_average_{width}d"] = average
        result[f"terminal_count_{width}d"] = terminal_counts[terminal, day] - terminal_counts[terminal, from_day]
    result["relative_amount_7d"] = amount / (1 + result["customer_average_7d"])
    return pd.DataFrame(result, index=frame.index)


def _quantiles(values: pd.Series) -> dict:
    percentiles = values.quantile([0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0])
    return {f"p{int(probability * 100):02}": float(value) for probability, value in percentiles.items()}


def audit(frame: pd.DataFrame, labels: pd.DataFrame, features: pd.DataFrame, *,
          source_sha256: str, source_bytes: int) -> dict:
    """Audit all generated outcomes after the policy and score files are frozen."""
    if not frame.index.equals(labels.index):
        raise ValueError("Audit outcomes must align with their source rows")
    rows, duplicated = split_roles(frame)
    joined = frame.join(labels, validate="one_to_one")
    duplicates = joined.loc[duplicated]
    duplicate_groups = duplicates.groupby(list(SIGNATURE), observed=True)
    final_customers = set(frame.iloc[rows["final"]]["CUSTOMER_ID"])
    fit_customers = set(frame.iloc[rows["fit"]]["CUSTOMER_ID"])
    ordered = joined.sort_values(["CUSTOMER_ID", "TERMINAL_ID", "TX_TIME_SECONDS", "amount_cents"])
    neighbors = ordered.loc[:, list(SIGNATURE)]
    same_entities = neighbors[["CUSTOMER_ID", "TERMINAL_ID"]].eq(neighbors[["CUSTOMER_ID", "TERMINAL_ID"]].shift()).all(axis=1)
    near = same_entities & neighbors["TX_TIME_SECONDS"].diff().between(0, 1) & neighbors["amount_cents"].diff().abs().le(1)
    extra_near = near & (neighbors["TX_TIME_SECONDS"].diff().ne(0) | neighbors["amount_cents"].diff().ne(0))
    daily = joined.groupby("TX_TIME_DAYS")["TX_FRAUD"].agg(["count", "sum"])
    amount_by_class = {str(label): _quantiles(group["TX_AMOUNT"]) for label, group in joined.groupby("TX_FRAUD")}
    profiles_by_class = {}
    for label in (0, 1):
        subset = features.loc[labels["TX_FRAUD"].eq(label)]
        profiles_by_class[str(label)] = {name: _quantiles(subset[name]) for name in subset}
    quartiles = joined["TX_AMOUNT"].quantile([0.25, 0.75])
    upper_fence = quartiles.iloc[1] + 1.5 * (quartiles.iloc[1] - quartiles.iloc[0])
    return {
        "source_sha256": source_sha256, "source_bytes": source_bytes,
        "source_columns": list(SOURCE_COLUMNS), "source_rows": len(frame), "source_column_count": len(SOURCE_COLUMNS),
        "source_dtypes": {name: str(joined[name].dtype) for name in SOURCE_COLUMNS},
        "missing_cells": {name: int(joined[name].isna().sum()) for name in SOURCE_COLUMNS},
        "numerical_infinities": {name: int(np.isinf(joined[name]).sum()) for name in joined.select_dtypes("number")},
        "fraud_rows": int(labels["TX_FRAUD"].sum()), "legitimate_rows": int(labels["TX_FRAUD"].eq(0).sum()),
        "prevalence": float(labels["TX_FRAUD"].mean()),
        "scenario_counts": {str(code): int(count) for code, count in labels["TX_FRAUD_SCENARIO"].value_counts().sort_index().items()},
        "customer_ids_observed": int(frame["CUSTOMER_ID"].nunique()), "terminal_ids_observed": int(frame["TERMINAL_ID"].nunique()),
        "date_range": [str(frame.iloc[0]["TX_DATETIME"]), str(frame.iloc[-1]["TX_DATETIME"])],
        "days_observed": int(frame["TX_TIME_DAYS"].nunique()), "repeated_ids": int(frame["TRANSACTION_ID"].duplicated().sum()),
        "exact_duplicate_full_rows": int(joined.duplicated().sum()), "duplicate_observable_groups": len(duplicate_groups),
        "rows_with_duplicate_observable_fingerprint": int(duplicated.sum()),
        "contradictory_duplicate_observable_groups": int(duplicate_groups["TX_FRAUD"].nunique().gt(1).sum()),
        "additional_near_neighbor_pairs": int(extra_near.sum()),
        "near_neighbor_pairs_differing_labels": int((extra_near & ordered["TX_FRAUD"].ne(ordered["TX_FRAUD"].shift())).sum()),
        "final_customer_ids_seen_in_fit": len(final_customers & fit_customers),
        "final_distinct_customer_ids": len(final_customers),
        "amount_quantiles_by_class": amount_by_class,
        "amount_tukey_upper_fence": float(upper_fence), "amount_upper_outliers": int(joined["TX_AMOUNT"].gt(upper_fence).sum()),
        "feature_quantiles_by_class": profiles_by_class,
        "pearson_feature_correlation": features.corr().round(8).to_dict(),
        "daily_counts": [{"day": int(day), "transactions": int(row["count"]), "frauds": int(row["sum"])}
                         for day, row in daily.iterrows()],
        "roles": {name: {"rows": len(index), "frauds": int(labels.iloc[index]["TX_FRAUD"].sum())}
                  for name, index in rows.items()},
        "dataset_scope": "independently developed synthetic transaction simulation",
    }
