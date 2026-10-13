"""Fail-closed four-run Cube replay check. Does not inspect model scores."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from cube_replay_state import assert_bitwise_equal


def verify(roots):
    identities=[json.loads((r/'identity.json').read_text()) for r in roots]
    manifests=[json.loads((r/'result.json').read_text()) for r in roots]
    assert len(roots)==4 and all(x['completed'] for x in manifests)
    ids=sorted(manifests[0]['scenes']);ks=sorted(manifests[0]['candidates'])
    assert len(ids)==2 and ks==list(range(62))
    for j,(i,m) in enumerate(zip(identities,manifests)):
        assert sorted(m['scenes'])==ids and sorted(m['candidates'])==ks
        assert i['reset_rule']==identities[0]['reset_rule']
        assert i['source_hashes']==identities[0]['source_hashes']
        assert i['versions']==identities[0]['versions']
        assert not i['scoring']
    assert manifests[0]['candidates']==manifests[2]['candidates']
    assert manifests[1]['candidates']==manifests[3]['candidates']==manifests[0]['candidates'][::-1]
    digests=[]
    for sid in ids:
        for k in ks:
            rel=Path(f'scene-{sid:03d}')/f'candidate-{k:03d}.npz'
            with np.load(roots[0]/rel,allow_pickle=False) as z:
                base={name:z[name] for name in z.files}
            required={'qpos','qvel','ctrl','qacc','qacc_warmstart','proprio','pixels','integration_state'}
            assert required<=set(base)
            assert base['pixels'].shape==(25,224,224,3)
            assert base['proprio'].shape==(25,19)
            for j in range(1,4):
                with np.load(roots[j]/rel,allow_pickle=False) as z:
                    assert_bitwise_equal(base,{name:z[name] for name in z.files})
            digests.append(dict(scene=sid,candidate=k,arrays={name:hashlib.sha256(v.tobytes()).hexdigest() for name,v in base.items()}))
    return dict(passed=True,scenes=ids,candidates_per_scene=62,repeats=4,
                hosts=[i['host'] for i in identities],versions=identities[0]['versions'],
                source_hashes=identities[0]['source_hashes'],reset_rule=identities[0]['reset_rule'],
                checked_candidates=124,strict_bitwise=True,arrays=digests)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--runs',type=Path,nargs=4,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with a.output.open('x') as f:json.dump(verify(a.runs),f,indent=2)


if __name__=='__main__':main()
