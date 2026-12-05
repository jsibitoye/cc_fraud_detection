"""Reproduce the preserved full-run threshold results from CSV scores only."""

from __future__ import annotations

import hashlib
import json
from math import isclose
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


VERSIONS = ('v1', 'v2', 'v3', 'v4', 'v5')
MODELS = ('LogisticRegression', 'DecisionTree', 'RandomForest', 'XGBoost', 'CatBoost')
SETUPS = (
    ('No-SMOTE', 'results_standard_research_clean', 'results_threshold_research_clean_no_smote'),
    ('SMOTE', 'results_standard_research_clean_smote', 'results_threshold_research_clean_smote'),
)
THRESHOLDS = np.arange(10, 91) / 100
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'tn', 'fp', 'fn', 'tp')


def verified_file(root: Path, relative: str, manifest: dict[str, dict]) -> Path:
    path = root / relative
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != manifest[relative]['sha256']:
        raise ValueError(f'{relative} differs from the preservation manifest')
    return path


def read_predictions(path: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={'transaction_id': str})
    if len(frame) != 99_997 or set(frame['split']) != {split}:
        raise ValueError(f'{path.name} has an unexpected row count or split')
    if frame['transaction_id'].isna().any() or not frame['transaction_id'].is_unique:
        raise ValueError(f'{path.name} has missing or repeated transaction IDs')
    if set(frame['y_true']) != {0, 1} or frame['y_true'].sum() != 12_500:
        raise ValueError(f'{path.name} has unexpected labels')
    if not frame['y_pred'].isin([0, 1]).all():
        raise ValueError(f'{path.name} has invalid predicted labels')
    if not frame['y_proba'].between(0, 1).all() or not frame['y_proba'].equals(frame['proba_fraud']):
        raise ValueError(f'{path.name} has invalid or conflicting scores')
    return frame


def confusion_metrics(tn: int, fp: int, fn: int, tp: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'accuracy': (tn + tp) / (tn + fp + fn + tp),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp,
        'false_positive_rate': fp / (tn + fp),
        'false_negative_rate': fn / (fn + tp),
        'alerts_per_1000': 1000 * (tp + fp) / (tn + fp + fn + tp),
    }


def operating_points(frame: pd.DataFrame, thresholds: np.ndarray) -> list[dict]:
    labels = frame['y_true'].to_numpy()
    scores = frame['y_proba'].to_numpy()
    negative = np.sort(scores[labels == 0])
    positive = np.sort(scores[labels == 1])
    true_negatives = np.searchsorted(negative, thresholds, side='left')
    false_negatives = np.searchsorted(positive, thresholds, side='left')
    return [
        {'threshold': float(threshold), **confusion_metrics(tn, len(negative) - tn, fn, len(positive) - fn)}
        for threshold, tn, fn in zip(thresholds, true_negatives.tolist(), false_negatives.tolist(), strict=True)
    ]


def score_metrics(frame: pd.DataFrame) -> dict:
    labels = frame['y_true'].to_numpy()
    scores = frame['y_proba'].to_numpy()
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    bin_numbers = np.minimum((10 * scores).astype(int), 9)
    calibration_error = np.abs(np.bincount(bin_numbers, weights=scores - labels)).sum() / len(scores)
    capacity = 1_000
    boundary = np.partition(scores, len(scores) - capacity)[len(scores) - capacity]
    higher = scores > boundary
    tied = scores == boundary
    expected_alerted_positives = labels[higher].sum() + (capacity - higher.sum()) * labels[tied].mean()
    return {
        'average_precision': float(average_precision_score(labels, scores)),
        'roc_auc': float(roc_auc_score(labels, scores)),
        'brier_score': float(brier_score_loss(labels, scores)),
        'expected_calibration_error_10_equal_width_bins': float(calibration_error),
        'recall_at_fpr_0_001': float(tpr[fpr <= 0.001].max()),
        'recall_at_fpr_0_01': float(tpr[fpr <= 0.01].max()),
        'expected_precision_at_top_1000_uniform_score_ties': float(expected_alerted_positives / capacity),
        'score_ties_at_top_1000_boundary': int(tied.sum()),
    }


def default_metrics(frame: pd.DataFrame) -> dict:
    counts = np.bincount(2 * frame['y_true'].to_numpy() + frame['y_pred'].to_numpy(), minlength=4)
    return confusion_metrics(*counts.tolist())


def check_record(observed: dict, saved: dict, keys: tuple[str, ...], context: str) -> None:
    for key in keys:
        if not isclose(observed[key], saved[key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f'{context} disagrees on {key}: {observed[key]} versus {saved[key]}')


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'evidence/baseline-c8de58f.json').read_text(encoding='utf-8'))
    hashes = {entry['path']: entry for entry in manifest['files']}
    common_split = {}
    results = []
    representatives = []
    for setup, predictions_root, thresholds_root in SETUPS:
        summary_path = f'{thresholds_root}/best_thresholds_by_version.csv'
        summary = pd.read_csv(verified_file(root, summary_path, hashes)).set_index('version')
        if not summary.index.is_unique:
            raise ValueError(f'{summary_path} has duplicate version entries')
        for version in VERSIONS:
            candidates = []
            for model in MODELS:
                frames = {}
                prediction_hashes = {}
                for split in ('validation', 'test'):
                    prediction_path = f'{predictions_root}/{version}/{model}_{split}_predictions.csv'
                    frames[split] = read_predictions(verified_file(root, prediction_path, hashes), split)
                    identity = frames[split][['transaction_id', 'y_true']]
                    if not identity.equals(common_split.setdefault(split, identity)):
                        raise ValueError(f'{prediction_path} differs from the shared split IDs, labels, or order')
                    prediction_hashes[split] = hashes[prediction_path]['sha256']

                threshold_path = f'{thresholds_root}/{version}/{model}/best_threshold.json'
                record = json.loads(verified_file(root, threshold_path, hashes).read_text(encoding='utf-8'))
                if (record['selection_split'], record['evaluation_split'], record['selection_mode']) != (
                    'validation', 'test', 'max_f1'
                ):
                    raise ValueError(f'{threshold_path} declares an unexpected selection procedure')

                validation = operating_points(frames['validation'], THRESHOLDS)
                grid_path = f'{thresholds_root}/{version}/{model}/threshold_metrics.csv'
                saved_grid = pd.read_csv(verified_file(root, grid_path, hashes)).to_dict('records')
                for observed, saved in zip(validation, saved_grid, strict=True):
                    check_record(observed, saved, ('threshold', *METRICS), grid_path)

                selected = max(validation, key=lambda row: (row['f1'], row['recall'], row['precision'], row['accuracy']))
                check_record({'best_threshold': selected['threshold']}, record, ('best_threshold',), threshold_path)
                selection_record = {key: record[f'selection_{key}'] for key in METRICS}
                check_record(selected, selection_record, METRICS, threshold_path)
                test = frames['test']
                tuned = operating_points(test, np.array([selected['threshold']]))[0]
                check_record(tuned, record, METRICS, threshold_path)

                result = {
                    'setup': setup,
                    'version': version,
                    'model': model,
                    'prediction_sha256': prediction_hashes,
                    'threshold_json_sha256': hashes[threshold_path]['sha256'],
                    'threshold_grid_sha256': hashes[grid_path]['sha256'],
                    'validation_selected': selected,
                    'test_selected_threshold': tuned,
                    'test_saved_default_predictions': default_metrics(test),
                    'test_score_metrics': score_metrics(test),
                }
                results.append(result)
                candidates.append(result)

            representative = max(candidates, key=lambda row: tuple(
                row['validation_selected'][metric] for metric in ('f1', 'precision', 'recall', 'accuracy')
            ))
            saved_representative = summary.loc[version].to_dict()
            if saved_representative['model_name'] != representative['model']:
                raise ValueError(f'{summary_path} disagrees on the validation-selected model for {version}')
            check_record(representative['test_selected_threshold'], saved_representative, METRICS, summary_path)
            representatives.append({
                'setup': setup,
                'version': version,
                'model': representative['model'],
                'test_f1': representative['test_selected_threshold']['f1'],
            })

    if set(common_split['validation']['transaction_id']) & set(common_split['test']['transaction_id']):
        raise ValueError('Validation and test prediction files share transaction IDs')
    print(json.dumps({
        'baseline_revision': manifest['baseline_revision'],
        'python': platform.python_version(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scikit_learn': sklearn.__version__,
        'setup_version_model_count': len(results),
        'verified_grid_points_per_configuration': len(THRESHOLDS),
        'shared_disjoint_validation_test_ids': True,
        'rows_per_split': {split: len(frame) for split, frame in common_split.items()},
        'validation_selected_representatives': representatives,
        'results': results,
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
