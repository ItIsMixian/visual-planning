"""Validate every scene, action, physical trace and captured/recomputed score."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def validate(root,protocol_path,release_path,phase):
    protocol=json.loads(protocol_path.read_text());manifest=json.loads((release_path/'release.json').read_text())
    expected={k:v for k,v in manifest['files'].items() if k.endswith('.py')}
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    ids=protocol['dev_scene_ids'] if phase=='dev' else protocol['all_scene_ids'];scenes=[]
    for i in ids:
        folder=root/f'scene-{i:03d}';chosen={}
        for stage in ['capture','replay']:
            matches=[p for p in folder.glob(stage+'-*') if p.is_dir() and (p/'result.json').exists() and json.loads((p/'result.json').read_text()).get('completed')]
            assert len(matches)==1,(i,stage,'missing or duplicate completed result')
            d=matches[0];meta=json.loads((d/'runner_provenance.json').read_text())
            assert meta['code']==expected and meta['protocol_sha256']==sha(protocol_path)
            chosen[stage]=d
        cap,rep=chosen['capture'],chosen['replay']
        cfg=json.loads((cap/'config.json').read_text());repcfg=json.loads((rep/'config.json').read_text())
        assert cfg['scene_ids']==[i] and repcfg['scene_ids']==[i]
        assert repcfg['bank_sha256']==sha(cap/'candidate_actions.npy') and repcfg['bank_config_sha256']==sha(cap/'config.json')
        count=protocol['candidates_per_scene']
        if protocol.get('candidate_mode')=='final':
            assert cfg.get('candidate_mode')=='final' and cfg.get('prior_capture_verified')
            assert cfg['candidates']==[f'final_{j:03d}' for j in range(300)]
        bank=np.load(cap/'candidate_actions.npy');assert bank.shape==(1,count,25,5) and np.isfinite(bank).all() and (abs(bank)<=1+1e-6).all()
        np.testing.assert_array_equal(bank,np.load(rep/'candidate_actions.npy'))
        with np.load(cap/'search_costs.npz') as z:
            assert z['costs'].shape==(30,300) and np.isfinite(z['costs']).all()
            np.testing.assert_array_equal(z['indices'],cfg['sampling_indices'])
        rows=json.loads((rep/'measurements.json').read_text());assert len(rows)==count*5
        assert {(r['candidate'],r['step']) for r in rows}=={(n,h) for n in cfg['candidates'] for h in [5,10,15,20,25]}
        states=[r for group in json.loads((rep/'physical_states.json').read_text()) for r in group]
        assert len(states)==count*25 and len({(r['candidate'],r['step']) for r in states})==count*25
        lookup={(r['candidate'],r['step']):r for r in states}
        for r in rows:
            s=lookup[r['candidate'],r['step']]
            assert r['scene']==i and s['scene']==i
            assert abs(r['actual_distance_m']-s['distance_m'])<1e-12
            assert r['endpoint_success']==(s['distance_m']<=.04)
            assert r['success_by_step']==any(lookup[r['candidate'],t]['distance_m']<=.04 for t in range(1,r['step']+1))
        final={r['candidate']:r for r in rows if r['step']==25}
        if 'expert' in final:assert final['expert']['endpoint_success'],(i,'expert reset/goal check failed')
        np.testing.assert_allclose([final[n]['predicted_goal_cost'] for n in cfg['candidates']],cfg['captured_costs'][0],rtol=2e-4,atol=.003)
        scenes.append(dict(scene=i,episode=cfg['scenes'][0]['episode'],capture_seconds=json.loads((cap/'result.json').read_text())['seconds'],
            replay_seconds=json.loads((rep/'runner_provenance.json').read_text())['seconds'],expert_distance_m=final['expert']['actual_distance_m'] if 'expert' in final else None))
    assert len({r['episode'] for r in scenes})==len(ids)
    return dict(passed=True,phase=phase,scene_count=len(ids),trajectories=len(ids)*count,physical_states=len(ids)*count*25,measurements=len(ids)*count*5,scenes=scenes,
        checks=['unique episodes','immutable release and protocol','raw action bounds and units','captured versus independent prediction scores','all physical endpoints and anytime flags','expert replays when included; prior search identity for final mode'])

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for k in ['input','protocol','release','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--phase',choices=['dev','full'],required=True);a=p.parse_args()
    result=validate(a.input,a.protocol,a.release,a.phase)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='scenes'},indent=2))
