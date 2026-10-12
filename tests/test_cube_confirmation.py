"""Independent synthetic checks of merging, selection and source provenance."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('h5py') and importlib.util.find_spec('hdf5plugin'),'HDF5 dependencies required')
class ConfirmationTests(unittest.TestCase):
    def test_virtual_merge_preserves_rows_and_filters_only_by_initial_distance(self):
        import h5py
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);collection=root/'collection';collection.mkdir()
            cfg=root/'protocol.json';cfg.write_text(json.dumps({'episodes':2,'selection':{'seed':20261009}}));sha=hashlib.sha256(cfg.read_bytes()).hexdigest()
            def data(path,slow):
                path.parent.mkdir(parents=True,exist_ok=True)
                with h5py.File(path,'w') as f:
                    f['ep_len']=[201];f['ep_offset']=[0];f['ep_idx']=np.zeros(201,int);f['step_idx']=np.arange(201)
                    f['action']=np.vstack([np.ones((200,5)),np.full((1,5),np.nan)])
                    pos=np.zeros((201,3));pos[:,0]=np.arange(201)*(.001 if slow else .01)
                    f['privileged_block_0_pos']=pos;f['qpos']=np.zeros((201,7));f['pixels']=np.full((201,2,2,3),13 if slow else 29,np.uint8)
            for i in range(2):
                folder=collection/f'episode-{i:04d}';data(folder/'trajectory.h5',i==0)
                (folder/'result.json').write_text(json.dumps({'completed':True,'protocol_sha256':sha}))
            data(root/'data/lewm/ogbench/cube_single_expert.h5',False)
            old=root/'runs/cube-cohort-300-001';old.mkdir(parents=True);(old/'selection.json').write_text(json.dumps({'scenes':[{'initial_goal_distance_m':.2}]}))
            baseline=root/'runs/cube-swm-standard-s2-001';baseline.mkdir(parents=True);(baseline/'scaler.json').write_text(json.dumps({'mean':[0]*5,'scale':[1]*5}))
            out=root/'prepared';script=Path(__file__).parents[1]/'scripts/prepare_cube_confirmation.py'
            subprocess.run([sys.executable,str(script),'--root',str(root),'--collection',str(collection),'--protocol',str(cfg),'--output',str(out)],check=True,capture_output=True)
            selected=json.loads((out/'selection.json').read_text());self.assertEqual(selected['all_scene_ids'],[1])
            with h5py.File(out/'fresh.h5') as f:
                self.assertTrue(f['pixels'].is_virtual);np.testing.assert_array_equal(f['ep_idx'][199:203],[0,0,1,1])
                self.assertEqual(int(f['pixels'][200,0,0,0]),13);self.assertEqual(int(f['pixels'][201,0,0,0]),29)
            self.assertEqual(json.loads((out/'distribution.json').read_text())['new']['initial_success'],1)


if __name__=='__main__':unittest.main()
