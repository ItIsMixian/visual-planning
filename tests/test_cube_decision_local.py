import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_cube_decision_local import analyze_rows, bank_metrics, inversion


def rows(p,e,d):
    return [dict(scene=17,candidate=f'c{i:03d}',step=h,
                 predicted_goal_cost=float(p[i]),actual_goal_cost=float(e[i]),
                 actual_distance_m=float(d[i]),endpoint_success=bool(d[i]<=.04))
            for i in range(len(p)) for h in (5,10,15,20,25)]


class DecisionLocalTests(unittest.TestCase):
    def test_same_shortlist_and_full_vs_local_regret(self):
        # The best physical/realized candidate is outside predicted top four.
        r=analyze_rows(rows([0,1,2,3,4],[5,4,3,2,0],[.2,.18,.16,.1,.01]),subset_size=0)
        s=r['horizons']['25']['shortlists']['4']
        self.assertEqual(s['e_success'],0)
        self.assertEqual(r['horizons']['25']['full']['e_success'],1)
        self.assertAlmostEqual(s['e_regret_m'],0)
        self.assertAlmostEqual(s['e_regret_full_bank_m'],.09)

    def test_constant_scores_and_mixed_ties(self):
        r=analyze_rows(rows([1]*4,[1]*4,[.01,.02,.1,.2]),subset_size=0)
        self.assertEqual(r['group'],'mixed_selection_tie')
        f=r['horizons']['25']['full']
        self.assertEqual(f['p_success'],.5)
        self.assertIsNone(f['predicted_vs_realized_spearman'])
        self.assertEqual(f['p_inversion'],0)
        self.assertEqual(f['p_pair_ties'],1)

    def test_common_bias_cannot_change_ranking(self):
        e=np.array([20.,21.,22.,23.]);d=np.array([.01,.02,.1,.2])
        a=bank_metrics(e,e,d);b=bank_metrics(e-10,e,d)
        self.assertEqual(a['p_success'],b['p_success'])
        self.assertEqual(b['p_selected_score_error'],-10)
        self.assertEqual(b['selected_minus_uniform_score_error'],0)
        self.assertEqual(b['candidate_score_error_std'],0)

    def test_spearman_matches_scipy_with_ties(self):
        p=np.array([1.,1.,3.,4.]);e=np.array([4.,3.,2.,1.]);d=np.array([.01,.03,.1,.2])
        a=bank_metrics(p,e,d)
        self.assertAlmostEqual(a['predicted_vs_realized_spearman'],spearmanr(p,e).statistic)
        self.assertEqual(inversion(p,d<=.04),(0.,0.))

    def test_subset_reproducible_and_order_invariant(self):
        rr=rows(np.arange(8),np.arange(8)[::-1],np.linspace(.01,.1,8))
        a=analyze_rows(rr,subset_size=4,subset_repeats=8)
        b=analyze_rows(rr[::-1],subset_size=4,subset_repeats=8)
        self.assertEqual(a,b)

    def test_no_coverage_is_not_a_scoring_failure(self):
        r=analyze_rows(rows([0,1],[1,0],[.1,.2]),subset_size=0)
        self.assertEqual(r['group'],'no_success_candidate')
        self.assertIsNone(r['horizons']['25']['full']['p_inversion'])

    def test_incomplete_and_duplicate_rejected(self):
        rr=rows([0,1],[1,0],[.1,.01])
        for bad in (rr[:-1],rr+[rr[0]]):
            with self.assertRaises(ValueError):analyze_rows(bad,subset_size=0)


if __name__=='__main__':unittest.main()
