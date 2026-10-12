import importlib.util
from pathlib import Path
import unittest
import numpy as np

def load(name):
    s=importlib.util.spec_from_file_location(name,Path(__file__).parents[1]/'scripts'/f'{name}.py')
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
metrics=load('analyze_cube_metrics');bias=load('analyze_cube_cost_bias')
capture=load('capture_cube_cem')

class ScoreTests(unittest.TestCase):
    def test_capture_sampling_independent_and_reproducible(self):
        np.random.seed(123);before=np.random.get_state()
        x=capture.sampling_indices(7)
        after=np.random.get_state()
        np.testing.assert_equal(before,after)
        self.assertEqual(x,capture.sampling_indices(7))
        self.assertNotEqual(x,capture.sampling_indices(8))
        self.assertEqual(len(x),30)
        self.assertTrue(all(len(set(pair))==2 and min(pair)>=0 and max(pair)<300 for pair in x))
    def test_norm_changes_l2_but_not_cosine(self):
        c=metrics.metric_costs([[10,0],[1,1]],[1,0])
        self.assertEqual(c['l2'].argmin(),1)
        self.assertEqual(c['cosine'].argmin(),0)
        np.testing.assert_allclose(c['l2'],[81,1])
        with self.assertRaises(ValueError):metrics.metric_costs([[0,0]],[1,0])

    def test_ties_do_not_use_physical_truth(self):
        r=metrics.selection(np.array([1,1,3]),np.array([.01,.09,.005]))
        self.assertEqual(r['success'],.5)
        self.assertAlmostEqual(r['regret_m'],.045)

    def test_bias_sign_and_pair_ties_episode_weighted(self):
        rows=[]
        for scene,items in [(0,[(0,3,False),(2,1,True)]),(1,[(1,1,False),(1,1,True),(1,1,True)])]:
            for k,(p,a,ok) in enumerate(items):
                rows.append(dict(scene=scene,step=25,candidate=f'perturb_{k}',predicted_goal_cost=p,actual_goal_cost=a,endpoint_success=ok))
        r=bias.summarize(rows)['25']['nonexpert']
        self.assertAlmostEqual(r['optimistic_fraction']['mean'],.25)
        self.assertAlmostEqual(r['mean_error']['mean'],-.5)
        self.assertAlmostEqual(r['predicted_bad_preferred']['mean'],.75)
        self.assertAlmostEqual(r['realized_bad_preferred']['mean'],.25)

if __name__=='__main__':unittest.main()
