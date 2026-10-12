import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('followup',Path(__file__).resolve().parents[1]/'scripts/analyze_cube_cem_followup.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class FollowupTest(unittest.TestCase):
    def test_tied_selection_and_transient_success_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); d=root/'scene-001/replay-01';d.mkdir(parents=True)
            (d/'result.json').write_text(json.dumps({'completed':True}))
            rows=[dict(candidate='bad',step=25,actual_distance_m=.05,endpoint_success=False,actual_goal_cost=1),
                  dict(candidate='good',step=25,actual_distance_m=.01,endpoint_success=True,actual_goal_cost=1)]
            (d/'measurements.json').write_text(json.dumps(rows))
            (d/'physical_states.json').write_text(json.dumps([[dict(candidate='bad',step=1,distance_m=.03),
                                                             dict(candidate='bad',step=25,distance_m=.05)],
                                                            [dict(candidate='good',step=25,distance_m=.01)]]))
            scenes=[dict(scene=1,coverage=True,predicted={'success':0},realized={'success':.5,'indices':[0,1]})]
            iterations=[{'scenes':[dict(predicted_cost=-t,realized_cost=t,distance_m=t,candidate_success=0)]} for t in range(30)]
            result=m.analyze({'groups':{'without_expert':{'25':{'scenes':scenes}}},'iteration_diagnostics':iterations},root)
            self.assertEqual(result['covered_only']['realized_success'],.5)
            selected=result['residuals'][0]['selected']
            self.assertEqual(len(selected),2)
            self.assertEqual(selected[0]['success_steps'],[1])
            self.assertEqual(result['search_progression']['predicted_cost']['late_minus_early']['mean'],-20)
            self.assertEqual(result['search_progression']['realized_cost']['late_minus_early']['ci95'],[20,20])


if __name__=='__main__':unittest.main()
