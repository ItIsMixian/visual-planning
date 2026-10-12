"""Synthetic selection errors and ties must not become optimistic successes."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('depth_analysis',Path(__file__).parents[1]/'scripts/analyze_cube_attribution.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(name,p,a,d):
    return dict(scene=1,candidate=name,predicted_goal_cost=p,actual_goal_cost=a,
                actual_distance_m=d,prediction_error=1.,persistence_error=2.)


class DepthAnalysisTests(unittest.TestCase):
    def test_bad_optimism_and_good_pessimism(self):
        s=module.describe([row('bad',1,4,.1),row('good',3,2,.01)])
        self.assertEqual((s['predicted_success'],s['realized_success']),(0,1))
        pair=s['failed_selection_pairs'][0]
        self.assertEqual((pair['bad_cost_error'],pair['good_cost_error']),(-3,1))
        self.assertTrue(pair['realized_prefers_good'])

    def test_ties_average_and_no_solution_not_residual(self):
        s=module.describe([row('bad',1,1,.1),row('good',1,1,.01)])
        self.assertEqual((s['predicted_success'],s['realized_success']),(.5,.5))
        self.assertEqual(len(s['residual_candidates']),2)
        no=module.describe([row('a',1,2,.1),row('b',2,1,.2)])
        self.assertFalse(no['bank_success'])
        self.assertNotIn('residual_candidates',no)


if __name__=='__main__': unittest.main()
