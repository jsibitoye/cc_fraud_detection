"""Reproduce the pinned Handbook simulation in a private evidence directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


REVISION = "81cf7d1714bb7b2f5b496407d9055d91dc68dc25"
NOTEBOOK_URL = (
    "https://raw.githubusercontent.com/Fraud-Detection-Handbook/fraud-detection-handbook/"
    f"{REVISION}/Chapter_3_GettingStarted/SimulatedDataset.ipynb"
)
NOTEBOOK_SHA256 = "3906c03740e37ecf1606f548fa937a2e8664127f76a54edad43d1bd64e9a731b"
FUNCTION_CELLS = (5, 9, 13, 25, 33, 45)
CONFIG = {"n_customers": 5000, "n_terminals": 10000, "nb_days": 183, "start_date": "2018-04-01", "r": 5}


def regenerate(notebook_path: Path, output: Path) -> dict:
    """Run only six inspected definitions from the pinned source bytes."""
    notebook_bytes = notebook_path.read_bytes()
    if hashlib.sha256(notebook_bytes).hexdigest() != NOTEBOOK_SHA256:
        raise ValueError("The notebook must match the reviewed, pinned upstream bytes")
    if not output.is_dir():
        raise ValueError("Create a new private output directory before running the simulator")
    table_path = output / "handbook.csv.gz"
    if table_path.exists() or (output / "generation.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    cells = json.loads(notebook_bytes)["cells"]
    namespace = {"np": np, "pd": pd, "random": random, "time": time}
    old_groupby = "customer_profiles_table.groupby('CUSTOMER_ID').apply(lambda x : generate_transactions_table(x.iloc[0], nb_days=nb_days)).reset_index(drop=True)"
    new_groupby = "pd.concat((generate_transactions_table(row, nb_days=nb_days) for row in customer_profiles_table.itertuples(index=False)), ignore_index=True)"
    start = time.perf_counter()
    for index in FUNCTION_CELLS:
        source = "".join(cells[index]["source"])
        if index == 33:
            if source.count(old_groupby) != 1:
                raise ValueError("The reviewed pandas compatibility expression no longer matches")
            source = source.replace(old_groupby, new_groupby)
        exec(compile(source, f"pinned-handbook-cell-{index}", "exec"), namespace)
    with threadpool_limits(limits=1):
        customers, terminals, transactions = namespace["generate_dataset"](**CONFIG)
        transactions = namespace["add_frauds"](customers, terminals, transactions)
        with table_path.open("xb") as stream:
            transactions.to_csv(stream, index=False, lineterminator="\n",
                                compression={"method": "gzip", "compresslevel": 1, "mtime": 0})
    with table_path.open("rb") as stream:
        table_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"origin": "Fraud Detection Handbook synthetic simulation", "source_revision": REVISION,
               "notebook_url": NOTEBOOK_URL, "notebook_sha256": NOTEBOOK_SHA256,
               "configuration": CONFIG, "elapsed_seconds": time.perf_counter() - start,
               "output": table_path.name, "sha256": table_sha256, "bytes": table_path.stat().st_size,
               "pandas": pd.__version__, "numpy": np.__version__,
               "pandas_compatibility": "iterate customers in order and retain CUSTOMER_ID for pandas 3"}
    with (output / "generation.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == Path(__file__).resolve().parents[1] or Path(__file__).resolve().parents[1] in output.parents:
        parser.error("Use a private directory outside the repository")
    notebook_path = args.notebook
    if notebook_path is None:
        output.mkdir(parents=True, exist_ok=False)
        notebook_path = output / "SimulatedDataset.ipynb"
        with urlopen(NOTEBOOK_URL, timeout=60) as response, notebook_path.open("xb") as stream:
            stream.write(response.read(16 * 1024 * 1024))
    print(json.dumps(regenerate(notebook_path, output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
