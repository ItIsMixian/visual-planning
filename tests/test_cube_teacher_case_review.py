import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_cube_teacher_forcing import review_case


class CaseReviewTests(unittest.TestCase):
    def test_arrival_is_not_endpoint_success_and_cost_geometry(self):
        rows=[];states=[]
        for name in ['bad','zero']:
            for t in range(1,26):
                d=.06 if name=='bad' and t>10 else .02
                states.append([dict(scene=1,candidate=name,step=t,cube_pos=[d,0,0],distance_m=d)])
                if t%5==0:
                    rows.append(dict(scene=1,candidate=name,step=t,actual_distance_m=d,
                        predicted_goal_cost=1 if name=='bad' else 2,
                        teacher_goal_cost=1 if name=='bad' else 2,
                        actual_goal_cost=4 if name=='bad' else 2,
                        teacher_prediction_error=1 if name=='bad' else 0))
        r=review_case(rows,states)
        self.assertEqual(r['selections']['teacher']['success'],0)
        self.assertEqual(r['selections']['realized']['success'],1)
        bad=r['candidates']['bad']
        self.assertTrue(bad['success_then_left'])
        self.assertEqual(bad['first_success_step'],1)
        self.assertEqual(bad['teacher_goal_cross_term'],-4)
        self.assertEqual(bad['real_goal_error_alignment_cosine'],-1)
        states[-1][0]['distance_m']=.03
        with self.assertRaises(AssertionError):review_case(rows,states)


if __name__=='__main__':unittest.main()
