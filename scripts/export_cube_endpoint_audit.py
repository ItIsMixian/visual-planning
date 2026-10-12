"""Validate paired endpoint semantics, quantify repeat drift, and export all64."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.stats import spearmanr


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,required=True)
    ap.add_argument('--runs',nargs='+',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();protocol=json.loads(a.protocol.read_text())
    entries={};audits=[]
    for item in protocol['scenes']:
        scene=item['scene'];name=f'scene-{scene:03d}'
        matches=[r/name for r in a.runs if (r/name/'replay/result.json').exists() and json.loads((r/name/'replay/result.json').read_text())['completed']]
        assert len(matches)==1,(scene,len(matches))
        folder=matches[0];rows=json.loads((folder/'replay/measurements.json').read_text());stops=json.loads((folder/'replay/first_success_measurements.json').read_text())
        states=[r for group in json.loads((folder/'replay/physical_states.json').read_text()) for r in group]
        names=[f'final_{i:03d}' for i in item['indices']]
        assert sorted(r['candidate'] for r in stops)==names
        index={(r['candidate'],r['step']):r for r in rows};assert set(index)=={(n,h) for n in names for h in [5,10,15,20,25]}
        for r in stops:
            trace=sorted([x for x in states if x['candidate']==r['candidate']],key=lambda x:x['step']);assert [x['step'] for x in trace]==list(range(1,26))
            expected=next((x for x in trace if x['distance_m']<=.04),trace[-1])
            assert r['stopping_step']==expected['step']
            np.testing.assert_allclose(r['actual_distance_m'],expected['distance_m'],rtol=0,atol=1e-10)
            if r['stopping_step']%5==0:np.testing.assert_allclose(r['actual_goal_cost'],index[r['candidate'],r['stopping_step']]['actual_goal_cost'],rtol=2e-4,atol=.003)
        oldpath=next((a.root/'runs/cube193-final-round-001'/name).glob('replay-*/measurements.json'))
        parent={(r['candidate'],r['step']):r for r in json.loads(oldpath.read_text())}
        diffs={k:max(abs(r[k]-parent[key][k]) for key,r in index.items()) for k in ['actual_distance_m','actual_goal_cost','predicted_goal_cost']}
        flips=sum((r['actual_distance_m']<=.04)!=(parent[key]['actual_distance_m']<=.04) for key,r in index.items())
        def rho(rr):
            c=np.array([r['actual_goal_cost'] for r in rr]);d=np.array([r['actual_distance_m'] for r in rr]);return 0 if np.ptp(c)==0 or np.ptp(d)==0 else float(spearmanr(c,d).statistic)
        delta=rho([index[n,25] for n in names])-rho([parent[n,25] for n in names])
        audit={'passed':True,'scene':scene,'candidates':len(names),'source_folder':str(folder),'validation':'Paired first-success/fixed25 endpoints from same physical replay; parent replay drift measured separately','parent_max_differences':diffs,'parent_success_label_flips':flips,'parent_rho_delta':delta}
        audits.append(audit);prefix=f'runs/cube-endpoint-combined-001/{name}'
        entries[prefix+'/paired_validation.json']=json.dumps(audit,indent=2).encode()
        for n in ['bank/config.json','replay/measurements.json','replay/first_success_measurements.json','replay/physical_states.json','replay/result.json']:
            entries[prefix+'/'+n]=(folder/n).read_bytes()
        if (folder/'verified.json').exists():entries[prefix+'/original_validation.json']=(folder/'verified.json').read_bytes()
    assert len(audits)==64
    total={'passed':True,'scenes':64,'candidates':64*62,'parent_label_flips':sum(r['parent_success_label_flips'] for r in audits),'parent_rho_delta_mean':float(np.mean([r['parent_rho_delta'] for r in audits])),'parent_max_differences':{k:max(r['parent_max_differences'][k] for r in audits) for k in audits[0]['parent_max_differences']},'note':'The initial strict-parent-value validation stopped3shards; failed logs preserved,14unstarted scenes completed separately. No outcome-based scene exclusion.'}
    entries['paired_audit.json']=json.dumps(total,indent=2).encode();entries['protocol.json']=a.protocol.read_bytes();entries['export_cube_endpoint_audit.py']=Path(__file__).read_bytes()
    for run in a.runs:
        for f in run.glob('slurm-*.log'):entries['logs/'+run.name+'/'+f.name]=f.read_bytes()
    manifest=[]
    with zipfile.ZipFile(a.output,'x',zipfile.ZIP_DEFLATED) as z:
        for n,raw in entries.items():z.writestr(n,raw);manifest.append({'name':n,'sha256':hashlib.sha256(raw).hexdigest()})
        z.writestr('manifest.json',json.dumps(manifest))
    print(json.dumps(total),flush=True);print('EXPORT_SHA256',hashlib.sha256(a.output.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':main()
