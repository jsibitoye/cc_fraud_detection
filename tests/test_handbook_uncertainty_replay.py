"""Frozen block-resampling claims: synthetic, without original data or models."""
from copy import deepcopy
import json
import unittest
import numpy as np
from scripts.verify_handbook_predictions import verify
import test_handbook_workload_replay as workload


class UncertaintyReplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workload.WorkloadReplayTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        f = self.fixture
        pairs = ('logistic-b', 'logistic-b-ros', 'logistic-b-smote', 'logistic-e', 'logistic-e-ros',
                 'logistic-e-none-1703', 'logistic-e-ros-1703', 'logistic-e-none-1704', 'logistic-e-ros-1704')
        models = {name: deepcopy(f.arms['model-a']) for name in pairs}
        for arm in models.values():
            arm['thresholds']['fixed_0_50'] = deepcopy(arm['thresholds']['validation_f1'])
        f.arms = {**models, **{name: f.arms[name] for name in ('amount_first', 'relative_amount_first')}}
        f.freeze.write_text(json.dumps({'benchmarks': {name: {'thresholds': {'validation_f1': .5, 'fixed_0_50': .5}} for name in models}}))
        np.savez(f.predictions, row_ids=np.arange(4), days=np.array([140,140,147,147]), labels=np.array([0,1,0,1]),
                 **{name: np.array([.1,.9,.7,.2]) for name in f.arms})
        self.claim = {'resampling_unit':'consecutive seven-day blocks; final partial block retained',
                      'resamples':2000,'blocks':2,'seed':1705,
                      'interpretation':'sensitivity only; repeated customers and 28-day synthetic episodes can span blocks',
                      'imbalance_contrasts':{name:dict(fixed_advantage=0.,tuned_advantage=0.,attenuation=0.,attenuation_interval_95=[0.,0.]) for name in (
                          'B_random_oversampling','B_numeric_smote','E_random_oversampling_1701','E_random_oversampling_1703','E_random_oversampling_1704')},
                      'daily_top_50_e_vs_b':dict(extra_fraud_detections=0.,interval_95=[0.,0.])}

    def replay(self, claim):
        f=self.fixture
        f.replay()
        report=json.loads(f.report.read_text())
        report['treatment_and_ablation_uncertainty']=claim
        f.report.write_text(json.dumps(report))
        return verify(f.predictions,f.report,f.freeze)

    def test_valid_and_legacy(self):
        self.assertTrue(self.replay(self.claim)['verified_block_uncertainty'])
        self.assertFalse(self.fixture.replay()['verified_block_uncertainty'])

    def test_reject_corrupt_claims(self):
        for field,value in [('seed',1706),('blocks',True),('resamples',2001),('interpretation','guaranteed'),('imbalance_contrasts',{}),('daily_top_50_e_vs_b',None)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                self.replay({**self.claim,field:value})
        for field,value in [('fixed_advantage',.1),('tuned_advantage',True),('attenuation',-.1),('attenuation_interval_95',[-.1,.1])]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                claim=deepcopy(self.claim);claim['imbalance_contrasts']['B_random_oversampling'][field]=value
                self.replay(claim)
        with self.assertRaises(ValueError):
            self.replay(None)

    def test_nonzero_and_undefined_resamples(self):
        from scripts.verify_handbook_predictions import _block_uncertainty
        # Seven-day blocks include a gap and a final partial block. Independent
        # direct row-level oracle for all masks and the same seeded block draws.
        rng=np.random.default_rng(91)
        days=np.repeat([140,141,154,160,169,182], 80)
        labels=rng.integers(0,2,len(days)); ids=np.arange(len(days))
        names=self.fixture.arms.keys()
        scores={name:rng.random(len(days)) for name in names}
        frozen={name:{'thresholds':{'fixed_0_50':.5,'validation_f1':.7}} for name in names}
        actual=_block_uncertainty(labels,days,ids,scores,frozen)
        blocks=(days-days[0])//7; n=int(blocks.max())+1
        draws=np.random.default_rng(1705).integers(n,size=(2000,n))
        groups=[np.flatnonzero(blocks==b) for b in range(n)]
        def contrast(rows):
            def f1(name,cut):
                y=labels[rows]; selected=scores[name][rows]>=cut
                denom=int(y.sum()+selected.sum())
                return 2*int((y.astype(bool)&selected).sum())/denom if denom else float('nan')
            a=f1('logistic-b-ros',.5)-f1('logistic-b',.5)
            b=f1('logistic-b-ros',.7)-f1('logistic-b',.7)
            return a-b
        sampled=np.array([contrast(np.concatenate([groups[b] for b in draw])) for draw in draws])
        valid=sampled[np.isfinite(sampled)]
        expected=np.quantile(valid,[.025,.975])
        item=actual['imbalance_contrasts']['B_random_oversampling']
        self.assertAlmostEqual(item['attenuation'],contrast(ids),places=12)
        np.testing.assert_allclose(item['attenuation_interval_95'],expected,rtol=0,atol=1e-12)
        # Daily top-50 ties resolved by increasing row identity.
        def found(name,block):
            return sum(int(labels[sorted(np.flatnonzero(days==day),key=lambda i:(-scores[name][i],i))[:50]].sum()) for day in np.unique(days[blocks==block]))
        diff=np.array([found('logistic-e',b)-found('logistic-b',b) for b in range(n)])
        self.assertEqual(actual['daily_top_50_e_vs_b']['extra_fraud_detections'],diff.sum())
        np.testing.assert_allclose(actual['daily_top_50_e_vs_b']['interval_95'],np.quantile(diff[draws].sum(axis=1),[.025,.975]))
        # Most blocks empty, only the last block has positives. Some resamples
        # have no F1 denominator; the frozen finite-draw rule withholds interval.
        tiny=np.array([0,1]); far=np.array([140,182]); zeros={name:np.zeros(2) for name in names}
        result=_block_uncertainty(tiny,far,np.arange(2),zeros,frozen)
        self.assertIsNone(result['imbalance_contrasts']['B_random_oversampling']['attenuation_interval_95'])
