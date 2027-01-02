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


def fixture():
    bins = [dict(lower=0, upper=.1, n=8, average_prediction=.02, event_rate=.125),
            dict(lower=.1, upper=.2, n=1, average_prediction=.17319, event_rate=1),
            dict(lower=.2, upper=.3, n=2, average_prediction=.25, event_rate=.5)]
    policies = {name: {} for name in ('common_calibrated_0_50', 'validation_f1', 'common_raw_0_50',
                                      'validation_fpr_0_001', 'validation_fpr_0_01')}
    arms = {name: dict(average_precision=.5, roc_auc=.6, brier_score=.2,
                      calibration_bins=copy.deepcopy(bins),
                      precision_recall={'recall':[1, 0], 'precision':[.2, 1]},
                      policies=policies, capacity={'hourly_5_per_1000':{'tp':2}})
            for name, _, _ in report.VISUAL_ARMS}
    population = dict(rows=11, fraud=3, arms=arms, amount_first={}, uniform_random={},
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
