"""Synthetic checks for the public ULB report disclosure boundary."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from scripts import summarize_ulb_treatment_study as report
except ModuleNotFoundError:
    import summarize_ulb_treatment_study as report


def policy_fixture():
    return dict(rows=11, positives=3, tp=2, fp=1, fn=1, tn=7, reviews=3,
                precision=2/3, recall=2/3, f1=2/3, fpr=1/8, fnr=1/3,
                threshold=.5, alerts_per_1000=3000/11,
                hypothetical_cost={'1_0_20':23, '1_2_100':105, '1_5_500':508})


def capacity_fixture(reviews):
    rows, fraud = 11, 3
    tp = min(reviews, fraud)
    fp, fn = reviews - tp, fraud - tp
    tn = rows - fraud - fp
    return dict(rows=rows, positives=fraud, tp=tp, fp=fp, fn=fn, tn=tn, reviews=reviews,
                precision=tp/reviews if reviews else None, recall=tp/fraud,
                f1=2*tp/(reviews+fraud), fpr=fp/(fp+tn), fnr=fn/fraud,
                alerts_per_1000=1000*reviews/rows,
                hypothetical_cost={'1_0_20':reviews+20*fn, '1_2_100':reviews+2*fp+100*fn,
                                   '1_5_500':reviews+5*fp+500*fn},
                fraud_label_amount=10*tp, fraud_by_elapsed_hour={'0':tp})


def capacities_fixture():
    return {**{f'retrospective_{k}':capacity_fixture(11) for k in (25,50,100,200)},
            'hourly_5_per_1000':capacity_fixture(0)}


def fixture():
    bins = [dict(lower=0, upper=.1, n=8, average_prediction=.02, event_rate=.125),
            dict(lower=.1, upper=.2, n=1, average_prediction=.17319, event_rate=1),
            dict(lower=.2, upper=.3, n=2, average_prediction=.25, event_rate=.5)]
    policies = {name: policy_fixture() for name in ('common_calibrated_0_50', 'validation_f1', 'common_raw_0_50',
                                      'validation_fpr_0_001', 'validation_fpr_0_01')}
    arms = {name: dict(average_precision=.5, roc_auc=.6, brier_score=.2,
                      calibration_bins=copy.deepcopy(bins),
                      precision_recall={'recall':[1, 0], 'precision':[.2, 1]},
                      policies=copy.deepcopy(policies), capacity=capacities_fixture())
            for name, _, _ in report.VISUAL_ARMS}
    population = dict(rows=11, fraud=3, arms=arms, amount_first=capacities_fixture(), uniform_random={'hourly_5_per_1000':{'reviews':0}},
                      paired_threshold_contrast={'primary_arm':next(iter(arms)),
                                                 'paired_contrasts':{next(iter(arms)): {}}})
    return dict(populations={'all':population, 'exclude_exact_model_input_overlap':copy.deepcopy(population)},
                development_label_support={}, cohort={}, freeze_sha256='a'*64, provenance={})


class SummaryPrivacyTests(unittest.TestCase):
    def test_summary_redacts_singletons_without_altering_source(self):
        private = fixture()
        saved = copy.deepcopy(private)
        public = report.summarize(private)
        self.assertEqual(private, saved)
        for model in public['models']:
            rows = model['calibration_bins']
            original = saved['populations']['all']['arms'][model['name']]['calibration_bins']
            self.assertEqual(rows[0], original[0])
            self.assertEqual(rows[2], original[2])
            self.assertEqual(rows[1], dict(original[1], average_prediction=None, event_rate=None))
        self.assertNotIn('0.17319', json.dumps(public))

    def test_calibration_projection_excludes_private_extension_fields(self):
        private = fixture()
        for arm in private['populations']['all']['arms'].values():
            for row in arm['calibration_bins']:
                row['private_extension'] = {'transaction_id': 'synthetic-private-marker'}
        before = copy.deepcopy(private)
        public = report.summarize(private)
        self.assertEqual(private, before)
        for model in public['models']:
            for row in model['calibration_bins']:
                self.assertEqual(set(row), {'lower', 'upper', 'n', 'average_prediction', 'event_rate'})
        self.assertNotIn('synthetic-private-marker', json.dumps(public))

    def test_calibration_rejects_nonnumeric_public_values(self):
        for index, field, value in ((0, 'lower', 'synthetic-private-marker'),
                                     (0, 'average_prediction', {'record': 'private'}),
                                     (2, 'event_rate', True),
                                     (2, 'event_rate', float('nan')),
                                     (1, 'upper', -1)):
            with self.subTest(index=index, field=field, value=value):
                private = fixture()
                for arm in private['populations']['all']['arms'].values():
                    arm['calibration_bins'][index][field] = value
                with self.assertRaises(ValueError):
                    report.summarize(private)

    def test_curve_rejects_invalid_points_before_compaction(self):
        cases = (
            {'recall': [1, 0], 'precision': [{'row': 'synthetic-private-marker'}, 1]},
            {'recall': [1, .5, .5, .5, 0], 'precision': [.1, .2, 'hidden-private-marker', .4, 1]},
            {'recall': [1, True, 0], 'precision': [.1, .2, 1]},
            {'recall': [1, .5, 0], 'precision': [.1, float('nan'), 1]},
            {'recall': [1, 0], 'precision': [.1, 2]},
            {'recall': [1, .4, .6, 0], 'precision': [.1, .2, .3, 1]},
            {'recall': [1, 0], 'precision': [.1, 1, .5]},
            {'recall': [], 'precision': []},
        )
        for curve in cases:
            with self.subTest(curve=curve), self.assertRaises(ValueError):
                report.compact_curve(curve)

    def test_curve_preserves_vertical_jumps_and_drops_private_extensions(self):
        curve = {'recall': [1, .5, .5, .5, 0], 'precision': [.1, .2, .3, .4, 1],
                 'thresholds': ['synthetic-private-marker']}
        self.assertEqual(report.compact_curve(curve),
                         {'recall': [1, .5, .5, 0], 'precision': [.1, .2, .4, 1]})

    def test_policy_projection_excludes_nested_private_extensions(self):
        private = fixture()
        for arm in private['populations']['all']['arms'].values():
            for policy in arm['policies'].values():
                policy['private_record'] = {'transaction': 'synthetic-private-marker'}
                policy['hypothetical_cost']['private_record'] = 'synthetic-private-marker'
        before = copy.deepcopy(private)
        public = report.summarize(private)
        self.assertEqual(private, before)
        self.assertNotIn('synthetic-private-marker', json.dumps(public))
        self.assertEqual(public['models'][0]['fixed_threshold'], policy_fixture())

    def test_policy_and_ranking_metrics_reject_nonpublic_values(self):
        for field, value in (('threshold', {'row': 'private'}), ('tp', True),
                             ('precision', float('nan')), ('reviews', 10),
                             ('alerts_per_1000', 1001), ('threshold', None)):
            with self.subTest(field=field, value=value):
                private = fixture()
                next(iter(private['populations']['all']['arms'].values()))['policies']['validation_f1'][field] = value
                with self.assertRaises(ValueError):
                    report.summarize(private)
        for field in ('average_precision', 'roc_auc', 'brier_score'):
            with self.subTest(field=field):
                private = fixture()
                next(iter(private['populations']['all']['arms'].values()))[field] = {'row': 'private'}
                with self.assertRaises(ValueError):
                    report.summarize(private)

    def test_threshold_policy_reconciles_ratios_and_costs(self):
        for key, value in (("precision", .1), ("recall", .1), ("f1", .1),
                           ("fpr", .2), ("fnr", .2), ("alerts_per_1000", 1),
                           ("hypothetical_cost", {"1_0_20": 0, "1_2_100": 0, "1_5_500": 0})):
            with self.subTest(key=key):
                private = fixture()
                arm = next(iter(private["populations"]["all"]["arms"].values()))
                arm["policies"]["validation_f1"][key] = value
                with self.assertRaises(ValueError):
                    report.summarize(private)

    def test_threshold_policy_rejects_wrong_population_and_fixed_cut(self):
        for changes in ({"rows": 12, "tn": 8, "fpr": 1/9, "alerts_per_1000": 250},
                        {"threshold": .4}):
            with self.subTest(changes=changes):
                private = fixture()
                arm = next(iter(private["populations"]["all"]["arms"].values()))
                arm["policies"]["common_calibrated_0_50"].update(changes)
                with self.assertRaises(ValueError):
                    report.summarize(private)

    def test_null_threshold_and_undefined_precision_remain_supported(self):
        policy = policy_fixture()
        policy.update(threshold=None, precision=None, reviews=0, tp=0, fp=0,
                      fn=3, tn=8, recall=0, f1=0, fpr=0, fnr=1,
                      alerts_per_1000=0, hypothetical_cost={'1_0_20':60,'1_2_100':300,'1_5_500':1500})
        private = fixture()
        next(iter(private['populations']['all']['arms'].values()))['policies']['validation_fpr_0_001'] = policy
        public = report.summarize(private)
        self.assertEqual(public['models'][0]['validation_fpr_0_001'], policy)

    def test_capacity_projection_drops_private_extensions(self):
        private = fixture()
        selected = private['populations']['all']
        for capacity in [selected['amount_first']] + [arm['capacity'] for arm in selected['arms'].values()]:
            capacity['synthetic-private-marker'] = {'row': 'private'}
            capacity['retrospective_25']['private_record'] = 'synthetic-private-marker'
            capacity['retrospective_25']['hypothetical_cost']['private_record'] = 'synthetic-private-marker'
        before = copy.deepcopy(private)
        public = report.summarize(private)
        self.assertEqual(private, before)
        self.assertNotIn('synthetic-private-marker', json.dumps(public))
        self.assertEqual(public['amount_first'], capacities_fixture())
        self.assertEqual(public['models'][0]['capacities'], capacities_fixture())

    def test_capacity_rejects_false_counts_budget_cost_and_hours(self):
        for key, value in (('reviews', 10), ('rows', 12), ('tp', True), ('precision', .25),
                           ('alerts_per_1000', 1), ('fraud_label_amount', float('inf')),
                           ('fraud_by_elapsed_hour', {'private-record':3}),
                           ('fraud_by_elapsed_hour', {'0':2}),
                           ('hypothetical_cost', {'1_0_20':12,'1_2_100':27,'1_5_500':51})):
            with self.subTest(key=key, value=value):
                private = fixture()
                private['populations']['all']['amount_first']['retrospective_25'][key] = value
                with self.assertRaises(ValueError):
                    report.summarize(private)

    def test_capacity_rejects_invalid_hourly_budget(self):
        private = fixture()
        private['populations']['all']['uniform_random']['hourly_5_per_1000']['reviews'] = 1
        with self.assertRaises(ValueError):
            report.summarize(private)

    def test_plot_does_not_receive_singleton_values_even_with_private_input(self):
        # Call the plotting helper directly with a deliberately unsanitized summary.
        summary = report.summarize(fixture())
        for model in summary['models']:
            model['calibration_bins'][1].update(average_prediction=.17319, event_rate=1)
        with tempfile.TemporaryDirectory() as root:
            with patch.object(report.plt, 'close', wraps=report.plt.close) as close:
                report.plots(summary, Path(root)/'plot.png')
                figure = close.call_args.args[0]
                self.assertTrue((Path(root)/'plot.png').read_bytes().startswith(b'\x89PNG'))
            for line in figure.axes[1].lines[:len(report.VISUAL_ARMS)]:
                self.assertEqual(list(line.get_xdata()), [.02, None, .25])
                self.assertEqual(list(line.get_ydata()), [.125, None, .5])

    def test_cli_emits_redacted_json_and_real_png(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)/'private.json'
            data = json.dumps(fixture()).encode()
            source.write_bytes(data)
            output = Path(root)/'public'
            args = ['summarize', '--results', str(source), '--results-sha256',
                    hashlib.sha256(data).hexdigest(), '--output', str(output)]
            with patch('sys.argv', args):
                report.main()
            self.assertEqual(source.read_bytes(), data)
            result = json.loads((output/'summary.json').read_text())
            self.assertTrue((output/'ulb-ranking-calibration.png').read_bytes().startswith(b'\x89PNG'))
            self.assertTrue(all(m['calibration_bins'][1]['average_prediction'] is None and
                                m['calibration_bins'][1]['event_rate'] is None for m in result['models']))


if __name__ == '__main__':
    unittest.main()
