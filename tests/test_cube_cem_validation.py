import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

s=importlib.util.spec_from_file_location('validator',Path(__file__).parents[1]/'scripts/validate_cube_cem_run.py')
v=importlib.util.module_from_spec(s);s.loader.exec_module(v)

class ValidationTests(unittest.TestCase):
    def test_accept_consistent_evidence_and_reject_false_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);release=p/'release';release.mkdir();root=p/'data'
            cap=root/'scene-001/capture-01';rep=root/'scene-001/replay-01'
            cap.mkdir(parents=True);rep.mkdir()
            put=lambda f,x:f.write_text(json.dumps(x))
            digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
            put(release/'release.json',{'files':{'one.py':'abc'}})
            protocol=p/'protocol.json';put(protocol,{'dev_scene_ids':[1],'all_scene_ids':[1],'candidates_per_scene':63})
            names=[f'cem_{i:02d}_{j}' for i in range(30) for j in range(2)]+['cem_final','zero','expert']
            cfg=dict(scene_ids=[1],scenes=[{'episode':12}],candidates=names,captured_costs=[[1.]*63],sampling_indices=[[0,1]]*30)
            put(cap/'config.json',cfg)
            for d in [cap,rep]:
                np.save(d/'candidate_actions.npy',np.zeros((1,63,25,5)))
                put(d/'runner_provenance.json',dict(code={'one.py':'abc'},protocol_sha256=digest(protocol),seconds=1))
                put(d/'result.json',dict(completed=True,seconds=1))
            np.savez(cap/'search_costs.npz',costs=np.ones((30,300)),indices=np.array([[0,1]]*30))
            put(rep/'config.json',dict(scene_ids=[1],bank_sha256=digest(cap/'candidate_actions.npy'),bank_config_sha256=digest(cap/'config.json')))
            states=[];rows=[]
            for name in names:
                for t in range(1,26):
                    d=.01 if name=='expert' else .1
                    states.append([dict(scene=1,candidate=name,step=t,distance_m=d)])
                    if t%5==0:rows.append(dict(scene=1,candidate=name,step=t,actual_distance_m=d,endpoint_success=d<=.04,success_by_step=d<=.04,predicted_goal_cost=1))
            put(rep/'physical_states.json',states);put(rep/'measurements.json',rows)
            self.assertTrue(v.validate(root,protocol,release,'dev')['passed'])
            rows[0]['success_by_step']=True;put(rep/'measurements.json',rows)
            with self.assertRaises(AssertionError):v.validate(root,protocol,release,'dev')
            rows[0]['success_by_step']=False;put(rep/'measurements.json',rows)
            bank=np.load(rep/'candidate_actions.npy');bank[0,0,0,0]=.1;np.save(rep/'candidate_actions.npy',bank)
            with self.assertRaises(AssertionError):v.validate(root,protocol,release,'dev')

if __name__=='__main__':unittest.main()
