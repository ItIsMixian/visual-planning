"""Extract the declared cross-round 62 from a legacy 63-candidate bank.

Only the separately appended expert is excluded. No CEM/actions are generated.
Original captures remain untouched and their hashes are retained.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from replay_cube_v2 import completed_stage,sha


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ('bank','selection','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    ids=json.loads(a.selection.read_text())['all_scene_ids']
    expected=[f'cem_{t:02d}_{j}' for t in range(30) for j in range(2)]+['cem_final','zero']
    records=[];scenes=[]
    for sid in ids:
        source=completed_stage(a.bank/f'scene-{sid:03d}','capture')
        cfg=json.loads((source/'config.json').read_text())
        assert cfg['candidates'] in (expected,expected+['expert'])
        acts=np.load(source/'candidate_actions.npy',allow_pickle=False)
        assert acts.shape==(1,len(cfg['candidates']),25,5)
        dest=a.output/f'scene-{sid:03d}'/'capture-001';dest.mkdir(parents=True)
        original=dict(config_sha256=sha(source/'config.json'),action_sha256=sha(source/'candidate_actions.npy'),source=str(source))
        cfg['candidates']=expected
        if 'captured_costs' in cfg:
            cfg['captured_costs']=np.asarray(cfg['captured_costs']).reshape(1,-1)[:,:62].tolist()
        cfg['v2_input_provenance']=original
        assert cfg['scene_ids']==[sid] and len(cfg['scenes'])==1
        record=cfg['scenes'][0]
        assert record.get('cohort_scene',record['scene'])==sid
        # Legacy193 captures store a local subset index as `scene`; the
        # immutable cohort ID is explicitly in `cohort_scene` and scene_ids.
        scenes.append(dict(record,scene=sid,capture_local_scene=record['scene']))
        (dest/'config.json').write_text(json.dumps(cfg,indent=2))
        np.save(dest/'candidate_actions.npy',acts[:,:62])
        np.testing.assert_array_equal(np.load(dest/'candidate_actions.npy'),acts[:,:62])
        (dest/'result.json').write_text('{"completed":true}')
        records.append(dict(scene=sid,**original,scoped_action_sha256=sha(dest/'candidate_actions.npy')))
    selection=json.loads(a.selection.read_text())
    selection.update(task='cube',scenes=scenes,protocol_sha256=sha(a.selection),
        scope='Original193 scene IDs and exact cross-round62 actions; appended expert excluded')
    assert len(scenes)==len(ids) and {s['scene'] for s in scenes}==set(ids)
    (a.output/'selection.json').write_text(json.dumps(selection,indent=2))
    (a.output/'result.json').write_text(json.dumps(dict(completed=True,scenes=len(ids),candidates=62,records=records),indent=2))


if __name__=='__main__':main()
