from fractions import Fraction
from random import Random
from copy import deepcopy
import unittest
import numpy as np
from research_pipeline.handbook_random_replay import verify_random_review

class OracleTests(unittest.TestCase):
    def test_generated_day_groups(self):
        rng = Random(20261219)
        for _ in range(100):
            groups = [(n, rng.randrange(n+1)) for n in [rng.randint(1, 600) for _ in range(rng.randint(1, 12))]]
            days = np.repeat(np.arange(140, 140+len(groups))*1, [n for n,p in groups])
            labels = np.concatenate([np.array([1]*p+[0]*(n-p)) for n,p in groups])
            def oracle(k):
                caps = [min(n,k) if k is not None else n//200 for n,p in groups]
                n,p = map(sum,zip(*groups)); a=sum(caps)
                tp=sum(Fraction(c*f,m) for c,(m,f) in zip(caps,groups))
                return dict(eligible=n, positive_labels=p, alerts=a, expected_tp=float(tp),expected_fp=float(a-tp),expected_fn=float(p-tp),expected_tn=float(n-p-a+tp),expected_precision=float(tp/a) if a else None,expected_recall=float(tp/p) if p else None)
            report=dict(random_daily_capacity={str(k):oracle(k) for k in (25,50,100,200)},random_daily_0_5_percent=oracle(None))
            self.assertEqual(verify_random_review(report,labels,days),5)
            for family,key in [('random_daily_capacity','25'),('random_daily_capacity','200'),('random_daily_0_5_percent',None)]:
                broken=deepcopy(report); target=broken[family] if key is None else broken[family][key]; target['expected_tp']+=0.01
                with self.assertRaises(ValueError): verify_random_review(broken,labels,days)

if __name__=='__main__': unittest.main(verbosity=2)
