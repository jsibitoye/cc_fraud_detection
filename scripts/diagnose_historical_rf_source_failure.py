"""Trace the preserved v5 Random Forest's decisions by original synthetic source."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from generate_all_versions import normalize_card_type, normalize_category, normalize_location, parse_time_series
from ml_pipeline_core import prepare_features
from reproduce_historical_predictions import operating_points, read_predictions, verified_file


ROOT = Path(__file__).resolve().parents[1]
RUN = 'results_standard_research_clean/v5'
MODEL_PATH = f'{RUN}/randomforest_model.joblib'
MODEL_SHA256 = '44eb0f8a061f8b669c8d5598580b59d7fa6d073b66dd2ed73aa6ca5e80e241d9'
THRESHOLD_PATH = 'results_threshold_research_clean_no_smote/v5/RandomForest/best_threshold.json'
SOURCE_PREFIX = 'data/nigeria_credit_card_fraud_dataset_'
SOURCE_KEY = ['Amount', 'Merchant', 'Category', 'CardType', 'Location', 'Time']
ORIGINS = ('original_v3', 'original_v4')
FPR_LIMITS = (0.001, 0.01)


def match_sources(master: pd.DataFrame, manifest: dict) -> pd.Series:
    originals = [pd.read_csv(verified_file(ROOT, f'{SOURCE_PREFIX}{version}.csv', manifest))
                 for version in ('v5', 'v4', 'v3')]
    merge_path = verified_file(ROOT, 'data/nigeria_credit_card_merged_v3_v4_v5.csv', manifest)
    preserved = pd.read_csv(merge_path)
    combined = pd.concat((*originals[:2], originals[2].iloc[:-1]), ignore_index=True)
    pd.testing.assert_frame_equal(combined, preserved)
    del combined, preserved

    original_v5, original_v4, original_v3 = originals
    original_v5_index = pd.MultiIndex.from_frame(original_v5.drop_duplicates())
    original_v4_index = pd.MultiIndex.from_frame(original_v4)
    if not original_v5_index.isin(original_v4_index).all():
        raise ValueError('Original v5 contains rows outside original v4.')
    source = pd.concat((original_v3.iloc[:-1].assign(origin=ORIGINS[0]),
                        original_v4.assign(origin=ORIGINS[1])), ignore_index=True).drop_duplicates()
    source['Amount'] = source['Amount'].round(2)
    source['Merchant'] = source['Merchant'].str.strip()
    source['Category'] = source['Category'].map(normalize_category)
    source['CardType'] = source['CardType'].map(normalize_card_type)
    source['Location'] = source['Location'].map(normalize_location)
    source['Time'] = parse_time_series(source['Time']).dt.strftime('%Y-%m-%d %H:%M:%S')
    properties = ['FraudFlag', 'MerchantRisk', 'CardRisk']
    matched = master[['TransactionID', *SOURCE_KEY, *properties]].merge(
        source[[*SOURCE_KEY, *properties, 'origin']], on=SOURCE_KEY,
        how='left', suffixes=('', '_source'), validate='one_to_one',
    )
    if len(source) != len(master) or matched['origin'].isna().any():
        raise ValueError('Original sources and canonical records did not match one to one.')
    if not matched['FraudFlag'].equals(matched['FraudFlag_source']):
        raise ValueError('Original and canonical labels differ.')
    for risk in ('MerchantRisk', 'CardRisk'):
        np.testing.assert_allclose(matched[risk], matched[f'{risk}_source'] / 3, atol=1e-15, rtol=0)
    return matched.set_index('TransactionID')['origin']


def open_fitted_pipeline(manifest: dict):
    # Only this repository-produced historical artifact is eligible for the diagnostic.
    # Recompute the identity from the exact bytes that Joblib will deserialize.
    model_bytes = verified_file(ROOT, MODEL_PATH, manifest).read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != MODEL_SHA256:
        raise ValueError('Random Forest bytes do not match the separately recorded historical hash.')
    model = joblib.load(io.BytesIO(model_bytes))
    if list(model.classes_) != [0, 1] or list(model.named_steps) != ['feature_engineering', 'preprocess', 'smote', 'clf']:
        raise ValueError('The artifact does not have the expected historical class or step ordering.')
    if model.named_steps['smote'] != 'passthrough':
        raise ValueError('The artifact does not represent the no-SMOTE run.')
    model.named_steps['clf'].n_jobs = 1
    return model


def score_partition(model, features, master, indices, origins, manifest, split):
    relative = f'{RUN}/RandomForest_{split}_predictions.csv'
    saved = read_predictions(verified_file(ROOT, relative, manifest), split)
    cohort = master.loc[indices, 'TransactionID']
    if not saved['transaction_id'].eq(cohort.to_numpy()).all():
        raise ValueError(f'{split} transaction IDs disagree with the reconstructed split.')
    if not saved['y_true'].eq(master.loc[indices, 'FraudFlag'].to_numpy()).all():
        raise ValueError(f'{split} labels disagree with the reconstructed split.')
    saved['origin'] = saved['transaction_id'].map(origins)
    rows = features.loc[indices]
    scores = model.predict_proba(rows)[:, 1]
    delta = float(np.max(np.abs(scores - saved['y_proba'].to_numpy())))
    np.testing.assert_allclose(scores, saved['y_proba'], atol=1e-12, rtol=0)
    # Argmax implements class-order tie handling used by the fitted forest.
    decisions = scores > 0.5
    if not saved['y_pred'].eq(decisions).all():
        raise ValueError(f'{split} artifact decisions differ from stored default decisions.')
    saved['replayed_score'] = scores
    return saved, {'rows': len(saved), 'max_absolute_score_delta': delta, 'default_decision_mismatches': 0}


def cohort_metrics(frame: pd.DataFrame) -> dict:
    labels, scores = frame['y_true'], frame['y_proba']
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return {
        'rows': len(frame), 'fraud': int(labels.sum()), 'prevalence': float(labels.mean()),
        'average_precision': float(average_precision_score(labels, scores)),
        'roc_auc': float(roc_auc_score(labels, scores)),
        'brier': float(brier_score_loss(labels, scores)),
        'max_observed_recall_at_fpr': {
            str(limit): float(tpr[fpr <= limit].max()) for limit in FPR_LIMITS
        },
        'score_quantiles_by_label': {
            str(label): scores[labels.eq(label)].quantile([0, .01, .5, .99, 1]).to_dict() for label in (0, 1)
        },
    }


def metrics_at(frame: pd.DataFrame, threshold: float) -> dict:
    result = operating_points(frame, np.array([threshold]))[0]
    if not np.isfinite(result['threshold']):
        result['threshold'] = 'above maximum score'
    return result


def cohort_parts(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {'pooled': frame, **{source: frame[frame['origin'].eq(source)] for source in ORIGINS}}


def validation_fpr_policy(validation: pd.DataFrame, limit: float) -> float:
    fpr, tpr, thresholds = roc_curve(validation['y_true'], validation['y_proba'], drop_intermediate=False)
    eligible = fpr <= limit
    best = tpr[eligible].max()
    return float(thresholds[eligible & (tpr == best)][0])


def capacity_metrics(frame: pd.DataFrame, capacity: int) -> dict:
    score = frame['y_proba']
    cutoff = float(score.nlargest(capacity).iloc[-1])
    higher = score.gt(cutoff)
    tied = score.eq(cutoff)
    fraction = (capacity - higher.sum()) / tied.sum()
    results = {}
    for name, subset in cohort_parts(frame).items():
        above = higher.loc[subset.index]
        at = tied.loc[subset.index]
        positive = subset['y_true'].eq(1)
        alerted = float(above.sum() + fraction * at.sum())
        tp = float((above & positive).sum() + fraction * (at & positive).sum())
        results[name] = {
            'expected_alerts': alerted, 'expected_true_positives': tp,
            'expected_precision': tp / alerted if alerted else None,
            'expected_recall': tp / int(subset['y_true'].sum()),
        }
    return {'capacity': capacity, 'cutoff': cutoff, 'ties_at_cutoff': int(tied.sum()), 'cohorts': results}


def merchant_probe(model, rows: pd.DataFrame, saved: pd.DataFrame, threshold: float) -> dict:
    # A paired perturbation of the encoded feature isolates the model's direct reliance on Merchant.
    # Other encoded fields remain fixed. These vectors are diagnostic probes only.
    engineer, preprocess, classifier = (model.named_steps[name] for name in ('feature_engineering', 'preprocess', 'clf'))
    prepped = preprocess.transform(engineer.transform(rows))
    categorical = preprocess.named_transformers_['cat'].named_steps['freq']
    merchant_index = preprocess.output_indices_['cat'].start + categorical.columns_.index(0)
    merchant_column = preprocess.transformers_[0][2][0]
    if merchant_column != 'Merchant':
        raise ValueError('Unexpected historical categorical transformation order.')
    mapping = categorical.frequency_maps_[0]
    sample = saved.groupby(['origin', 'y_true'], group_keys=False).sample(n=1_024, random_state=42)
    results = {}
    source_values = {}
    for origin in ORIGINS:
        positions = sample.index[sample['origin'].eq(origin)].to_numpy()
        features = prepped[positions].copy()
        labels = saved.loc[positions, 'y_true'].to_numpy()
        initial_scores = classifier.predict_proba(features)[:, 1]
        other = next(candidate for candidate in ORIGINS if candidate != origin)
        donors = sorted(rows.iloc[saved.index[saved['origin'].eq(other)]]['Merchant'].unique())
        source_values[other] = [mapping[merchant] for merchant in donors]
        matrix = []
        for merchant in donors:
            features[:, merchant_index] = mapping[merchant]
            matrix.append(classifier.predict_proba(features)[:, 1])
        replacements = np.stack(matrix)
        results[origin] = {
            'probe_rows': len(labels), 'contributing_donor_merchant_values': donors,
            'original_score_means_by_label': {str(c): float(initial_scores[labels == c].mean()) for c in (0, 1)},
            'mean_score_over_all_cross_source_merchant_replacements_by_label': {
                str(c): float(replacements[:, labels == c].mean()) for c in (0, 1)
            },
            'threshold_alert_rate_over_all_replacements_by_label': {
                str(c): float((replacements[:, labels == c] >= threshold).mean()) for c in (0, 1)
            },
            'original_threshold_alert_rate_by_label': {
                str(c): float((initial_scores[labels == c] >= threshold).mean()) for c in (0, 1)
            },
            'any_replacement_crosses_cutoff_by_label': {
                str(c): int(((replacements[:, labels == c] >= threshold) !=
                             (initial_scores[labels == c] >= threshold)).any(axis=0).sum()) for c in (0, 1)
            },
        }
    separation_floor, separation_ceiling = max(source_values[ORIGINS[0]]), min(source_values[ORIGINS[1]])
    if separation_floor >= separation_ceiling:
        raise ValueError('Historical merchant codes do not separate the two origins.')
    trees_with_source_separating_merchant_split = sum(
        int(((tree.tree_.feature == merchant_index) &
             (tree.tree_.threshold >= separation_floor) & (tree.tree_.threshold < separation_ceiling)).any())
        for tree in classifier.estimators_
    )
    return {
        'learned_merchant_frequencies': mapping,
        'merchant_code_interval_separating_origins': [separation_floor, separation_ceiling],
        'tree_count': len(classifier.estimators_),
        'trees_with_source_separating_merchant_split': trees_with_source_separating_merchant_split,
        'cohort_probe': results,
    }


def input_group_probes(model, rows: pd.DataFrame, saved: pd.DataFrame, threshold: float) -> dict:
    sample = saved.groupby(['origin', 'y_true'], group_keys=False).sample(n=1_024, random_state=42)
    random = np.random.default_rng(42)
    results = {}
    for origin in ORIGINS:
        cohort = sample[sample['origin'].eq(origin)]
        original = rows.iloc[cohort.index]
        labels = cohort['y_true'].to_numpy()
        baseline = model.predict_proba(original)[:, 1]
        probes = {}
        for group in (['MerchantRisk', 'CardRisk'], ['Amount']):
            replacement = original.copy()
            replacement[group] = original[group].to_numpy()[random.permutation(len(original))]
            scores = model.predict_proba(replacement)[:, 1]
            probes['+'.join(group)] = {
                'roc_auc': float(roc_auc_score(labels, scores)),
                'alert_rate_by_label': {str(label): float((scores[labels == label] >= threshold).mean()) for label in (0, 1)},
                'mean_absolute_score_change': float(np.abs(scores - baseline).mean()),
            }
        results[origin] = {
            'rows_per_label': 1_024,
            'unmodified_roc_auc': float(roc_auc_score(labels, baseline)),
            'unmodified_alert_rate_by_label': {str(label): float((baseline[labels == label] >= threshold).mean())
                                               for label in (0, 1)},
            'permute_within_source': probes,
        }
    return results


def main() -> None:
    capture = json.loads((ROOT / 'evidence/baseline-c8de58f.json').read_text(encoding='utf-8'))
    manifest = {entry['path']: entry for entry in capture['files']}
    master = pd.read_csv(verified_file(ROOT, 'data/dataset_v5.csv', manifest), dtype={'TransactionID': str})
    origins = match_sources(master, manifest)
    features, labels = prepare_features(master)
    summary = json.loads(verified_file(ROOT, f'{RUN}/summary.json', manifest).read_text(encoding='utf-8'))
    if summary['feature_columns'] != features.columns.tolist():
        raise ValueError('Historical v5 feature schema mismatch.')
    development, test_indices = train_test_split(master.index, test_size=0.20, random_state=42, stratify=labels)
    train, validation_indices = train_test_split(
        development, test_size=0.25, random_state=42, stratify=labels.loc[development]
    )
    model = open_fitted_pipeline(manifest)
    if not np.array_equal(np.sort(features.loc[train, 'Amount']), model.named_steps['feature_engineering'].sorted_amounts_):
        raise ValueError('Fitted amount percentile reference differs from the reconstructed training split.')
    validation, validation_replay = score_partition(model, features, master, validation_indices, origins, manifest, 'validation')
    test, test_replay = score_partition(model, features, master, test_indices, origins, manifest, 'test')
    record = json.loads(verified_file(ROOT, THRESHOLD_PATH, manifest).read_text(encoding='utf-8'))
    grid = operating_points(validation, np.arange(10, 91) / 100)
    selected = max(grid, key=lambda row: (row['f1'], row['recall'], row['precision'], row['accuracy']))
    threshold = record['best_threshold']
    if selected['threshold'] != threshold:
        raise ValueError('Validation grid replay differs from the preserved threshold.')
    for partition, replay in ((validation, validation_replay), (test, test_replay)):
        if not partition['replayed_score'].ge(threshold).equals(partition['y_proba'].ge(threshold)):
            raise ValueError('Replayed scores disagree with the saved decisions at the recorded threshold.')
        replay['threshold_decision_mismatches'] = 0
    validation_parts, test_parts = cohort_parts(validation), cohort_parts(test)
    first_v3_fraud_threshold = float(test_parts[ORIGINS[0]].loc[lambda x: x['y_true'].eq(1), 'y_proba'].max())
    fpr_policies = {
        f'{origin}_validation_fpr_{limit}': validation_fpr_policy(cohort, limit)
        for origin, cohort in validation_parts.items() for limit in FPR_LIMITS
    }
    policies = {'original': threshold, 'at_test_first_v3_fraud_descriptive_only': first_v3_fraud_threshold, **fpr_policies}
    output = {
        'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
        'scikit_learn': sklearn.__version__, 'joblib': joblib.__version__,
        'model_sha256': MODEL_SHA256,
        'source_join': {'canonical_rows_matched': len(origins), 'matched_without_label_or_generated_id': True,
                        'verified_label_risk_values': True, 'source_counts': origins.value_counts().to_dict()},
        'fitted_preprocessing': {
            'feature_columns': features.columns.tolist(),
            'training_amount_reference_count': len(train),
            'stored_high_amount_threshold': model.named_steps['feature_engineering'].high_amount_threshold_,
            'test_null_counts': features.loc[test_indices].isna().sum().to_dict(),
        },
        'replay_comparison': {'validation': validation_replay, 'test': test_replay},
        'validation_cohort_metrics': {key: cohort_metrics(part) for key, part in validation_parts.items()},
        'test_cohort_metrics': {key: cohort_metrics(part) for key, part in test_parts.items()},
        'operating_points_on_test': {
            policy: {name: metrics_at(part, cutoff) for name, part in test_parts.items()}
            for policy, cutoff in policies.items()
        },
        'test_capacity': [capacity_metrics(test, capacity) for capacity in (1_000, 5_000, 10_000)],
        'merchant_sensitivity': merchant_probe(model, features.loc[test_indices], test, threshold),
        'conditional_input_sensitivity': input_group_probes(model, features.loc[test_indices], test, threshold),
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
