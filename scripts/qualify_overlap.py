"""Synthetic full-size overlap qualification, no labels or historical data."""
import ast, json, platform, time, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

# Run exact function body, no training or model deserialization.
source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "scripts/verify_ulb_treatment_artifacts.py"
node = next(n for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == '_feature_overlap')
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'))
rng = np.random.default_rng(20261229)
columns = [f'V{i}' for i in range(1, 29)] + ['Amount']
roles = dict(zip(('fit', 'calibration', 'validation'), (170000, 35000, 30000)))
parts = {k: pd.DataFrame(rng.normal(size=(n, len(columns))), columns=columns)
         for k,n in roles.items()}
final = pd.DataFrame(rng.normal(size=(42439, len(columns))), columns=columns)
# Exact matches, duplicate final rows, duplicated development rows,
# signed zero equivalence and next-representable-float nonmatches.
expected = np.zeros(len(final), bool)
for i, (role, frame) in enumerate(parts.items()):
    start = i * 300
    final.iloc[start:start+200] = frame.iloc[:200].to_numpy()
    expected[start:start+200] = True
    final.iloc[start+200:start+250] = frame.iloc[:50].to_numpy()
    expected[start+200:start+250] = True
    frame.iloc[200,0] = -0.0
    final.iloc[start+250] = frame.iloc[200]
    final.iloc[start+250,0] = 0.0
    expected[start+250] = True
    final.iloc[start+251] = frame.iloc[200]
    final.iloc[start+251,1] = np.nextafter(final.iloc[start+251,1], np.inf)
    frame.iloc[201] = frame.iloc[200]
# Oracle uses numeric tuple equality, not NumPy byte sorting.
start = time.perf_counter()
known = {tuple(row) for frame in parts.values() for row in frame.to_numpy()}
oracle = np.array([tuple(row) in known for row in final.to_numpy()])
oracle_elapsed = time.perf_counter()-start
assert np.array_equal(oracle, expected)
del known
cohort = SimpleNamespace(_mature=lambda role: parts[role])
start = time.perf_counter()
actual = _feature_overlap(cohort, final)
elapsed = time.perf_counter()-start
assert np.array_equal(actual, oracle)
print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
    development_rows=sum(roles.values()), roles=roles, final_rows=len(final), predictor_columns=len(columns),
    matched=int(actual.sum()), mismatches=int(np.count_nonzero(actual != oracle)),
    verifier_seconds=round(elapsed,6), oracle_seconds=round(oracle_elapsed,6)), indent=2))
