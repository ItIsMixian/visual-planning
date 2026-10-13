"""The verifier must reject a changed bank label, and preserve episode clustering."""
import importlib.util,json,hashlib
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('jepa_summary',Path(__file__).parents[1]/'scripts/summarize_jepawms_diagnostics.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def fixture_bank(tmp_path):
    cfg={'task':'pusht','resampling_unit':'episode','cluster_key':'original_episode','scenes':[{'scene':0,'row':0,'original_episode':9},{'scene':1,'row':26,'original_episode':9}]}
    protocol=tmp_path/'protocol.json';protocol.write_text(json.dumps(cfg));run=tmp_path/'run';run.mkdir();bank=tmp_path/'bank'
    (run/'protocol_identity.json').write_text(json.dumps({'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),'scores':'PE'}))
    for scene in cfg['scenes']:
        sid=scene['scene'];d=run/f'scene-{sid:03d}';d.mkdir();src=bank/'worker-00'/d.name;src.mkdir(parents=True)
        np.save(src/'actions.npy',np.zeros((62,25,2),np.float32));success=np.zeros(62,bool);success[0]=True
        (src/'result.json').write_text(json.dumps({'physical':[[{'success':bool(x)}] for x in success]}))
        scores=np.repeat((np.arange(62)+1.)[:,None],5,axis=1)
        np.savez(d/'scores.npz',P=scores,E=scores,success=success)
        np.savez(d/'selected_features.npz',goal=np.zeros(1),P=np.ones(1),E=np.ones(1))
        (d/'result.json').write_text(json.dumps({'completed':True,'scene':sid,'row':scene['row'],'action_sha256':hashlib.sha256((src/'actions.npy').read_bytes()).hexdigest(),'selected':{'P':0,'E':0},'selected_success':{'P':True,'E':True}}))
    return protocol,run,bank

def test_cluster_and_label_verification(tmp_path):
    protocol,run,bank=fixture_bank(tmp_path);out=tmp_path/'summary'
    module.summarize(protocol,[run],bank,out)
    result=json.loads((out/'result.json').read_text());assert result['independent_clusters']==1;assert result['scenes']==2
    assert result['groups']['P_success']['fraction']==1
    p=bank/'worker-00/scene-001/result.json';d=json.loads(p.read_text());d['physical'][0][-1]['success']=False;p.write_text(json.dumps(d))
    with pytest.raises(AssertionError):module.summarize(protocol,[run],bank,tmp_path/'must_not_exist')

def test_cube_exact_tie_uses_frozen_fractional_rule(tmp_path):
    scientific=tmp_path/'scientific.json';scientific.write_text(json.dumps({'statistics':{'ties':'average exact minima'}}))
    cfg={'task':'cube','protocol_sha256':hashlib.sha256(scientific.read_bytes()).hexdigest(),'all_scene_ids':[0],'scenes':[{'scene':0,'row':0}]}
    protocol=tmp_path/'selection.json';protocol.write_text(json.dumps(cfg));run=tmp_path/'run';run.mkdir();bank=tmp_path/'bank';src=bank/'scene-000/replay-01';src.mkdir(parents=True)
    (run/'protocol_identity.json').write_text(json.dumps({'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),'scores':'PE'}))
    d=run/'scene-000';d.mkdir();np.save(src/'candidate_actions.npy',np.zeros((1,62,25,5),np.float32));(src/'result.json').write_text(json.dumps({'completed':True}))
    names=[str(i) for i in range(62)];success=np.zeros(62,bool);success[0]=True
    (src/'measurements.json').write_text(json.dumps([{'candidate':n,'step':25,'endpoint_success':bool(success[i])} for i,n in enumerate(names)]))
    ep=np.repeat((np.arange(62)+1.)[:,None],5,axis=1);pp=ep.copy();pp[1]=1
    np.savez(d/'scores.npz',P=pp,E=ep,success=success);np.savez(d/'selected_features.npz',goal=np.zeros(1),P=np.ones(1),E=np.ones(1))
    (d/'result.json').write_text(json.dumps({'completed':True,'scene':0,'row':0,'action_sha256':hashlib.sha256((src/'candidate_actions.npy').read_bytes()).hexdigest(),'selected':{'P':0,'E':0},'selected_success':{'P':True,'E':True},'candidates':names}))
    out=tmp_path/'summary';module.summarize(protocol,[run],bank,out,scientific);result=json.loads((out/'result.json').read_text())
    assert result['groups']['P_success']['fraction']==.5
    assert result['groups']['P_fail_E_success']['fraction']==.5
    assert result['paired']['E-P']['fraction']==.5

def test_missing_cluster_metadata_fails_closed_and_uses_frozen_override(tmp_path):
    protocol,run,bank=fixture_bank(tmp_path)
    cfg=json.loads(protocol.read_text());canonical=tmp_path/'canonical.json';canonical.write_text(json.dumps(cfg))
    cfg.pop('resampling_unit');protocol.write_text(json.dumps(cfg));identity=run/'protocol_identity.json';d=json.loads(identity.read_text());d['protocol_sha256']=hashlib.sha256(protocol.read_bytes()).hexdigest();identity.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='resampling_unit'):module.summarize(protocol,[run],bank,tmp_path/'wrong')
    out=tmp_path/'correct';module.summarize(protocol,[run],bank,out,canonical);result=json.loads((out/'result.json').read_text());assert result['independent_clusters']==1;assert result['resampling_unit']=='episode'
    changed=json.loads(canonical.read_text());changed['scenes'][0]['row']=99;canonical.write_text(json.dumps(changed))
    with pytest.raises(AssertionError):module.summarize(protocol,[run],bank,tmp_path/'changed',canonical)


def test_v2_checks_labels_against_new_physics_not_old_replay(tmp_path):
    protocol,run,bank=fixture_bank(tmp_path)
    scientific=tmp_path/'scientific.json';scientific.write_text('{}')
    cfg=json.loads(protocol.read_text());cfg.update(task='cube',protocol_sha256=hashlib.sha256(scientific.read_bytes()).hexdigest())
    protocol.write_text(json.dumps(cfg))
    v2=tmp_path/'v2';v2.mkdir();(v2/'protocol.json').write_text('{"version":2}')
    identity=json.loads((run/'protocol_identity.json').read_text())
    identity.update(protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),v2_protocol_sha256=hashlib.sha256((v2/'protocol.json').read_bytes()).hexdigest())
    (run/'protocol_identity.json').write_text(json.dumps(identity))
    for scene in cfg['scenes']:
        sid=scene['scene'];src=bank/'worker-00'/f'scene-{sid:03d}'
        capture=bank/f'scene-{sid:03d}'/'capture-01';capture.mkdir(parents=True)
        (capture/'candidate_actions.npy').write_bytes((src/'actions.npy').read_bytes())
        (capture/'result.json').write_text('{"completed":true}')
        dest=v2/'worker-0'/f'scene-{sid:03d}';dest.mkdir(parents=True)
        meta={'completed':True,'action_sha256':hashlib.sha256((src/'actions.npy').read_bytes()).hexdigest(),'candidates':[]}
        for k in range(62):
            success=k==0
            np.savez(dest/f'candidate-{k:03d}.npz',success=np.array([success]),cube_pos=np.array([[0.,0.,0.] if success else [1.,0.,0.]]),goal_pos=np.zeros(3))
            meta['candidates'].append({'index':k,'terminal_success':success})
        (dest/'result.json').write_text(json.dumps(meta))
    module.summarize(protocol,[run],bank,tmp_path/'good',scientific,v2)
    np.savez(v2/'worker-0/scene-000/candidate-000.npz',success=np.array([True]),cube_pos=np.array([[1.,0.,0.]]),goal_pos=np.zeros(3))
    with pytest.raises(AssertionError):module.summarize(protocol,[run],bank,tmp_path/'bad',scientific,v2)
