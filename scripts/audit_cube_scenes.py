"""Audit initial Cube task difficulty from the already fixed evaluation selection."""
import argparse
import json
from pathlib import Path


def audit(root, run):
    import hdf5plugin  # noqa: F401
    import h5py
    import numpy as np
    selection=json.loads((run/'selection.json').read_text())
    config=json.loads((run/'eval_config.json').read_text())
    records=[]
    with h5py.File(root/'data/lewm/ogbench/cube_single_expert.h5','r') as f:
        for i,row in enumerate(selection['eval_rows']):
            goal=row+config['goal_offset']
            assert f['ep_idx'][row] == f['ep_idx'][goal]
            distance=float(np.linalg.norm(f['privileged_block_0_pos'][row]-f['privileged_block_0_pos'][goal]))
            records.append(dict(scene=i,row=row,initial_goal_distance_m=distance,initially_within_4cm=distance<=.04))
    target=run/'initial_goal_audit.json'
    if target.exists():
        assert json.loads(target.read_text()) == records, 'Existing audit differs; preserve and investigate'
    else:
        target.write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(dict(scenes=len(records),initially_within_4cm=sum(r['initially_within_4cm'] for r in records))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    audit(args.root,args.run)
