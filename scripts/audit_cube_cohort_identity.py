"""Audit namespaced episode identities without equating numeric IDs across files."""
import argparse,json,hashlib
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    base=Path('runs/cube-replay-v2-001');current=Path('runs/cube-score-intervention-002/cost-maps');specs=[('dev','development-evidence-001','cube-v2-development-jepa-002','cube-v2-development-002',193),('other','heldout-evidence-001','cube-v2-heldout-jepa-004','cube-v2-heldout-003',351)];cohorts={};hashes={}
    for name,evidence,scores,bank,n in specs:
        root=base/evidence/'runs';p=root/bank/'protocol.json';protocol=json.loads(p.read_text());hashes[p.as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest();records=[]
        for f in sorted((root/scores).glob('worker-*/scene-*/result.json')):
            m=json.loads(f.read_text());now=json.loads((current/(name+'_P')/f"scene-{m['scene']:03d}"/'result.json').read_text());assert m['completed'] and all(m[k]==now[k] for k in ['scene','row','action_sha256']);records.append({'scene':m['scene'],'episode':m['original_episode'],'dataset':protocol['dataset'],'row':m['row']});hashes[f.as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
        assert len(records)==n and len({r['episode'] for r in records})==n;cohorts[name]=records
    keys={name:{(r['dataset'],r['episode']) for r in rows} for name,rows in cohorts.items()};numeric={name:{r['episode'] for r in rows} for name,rows in cohorts.items()}
    gatepath=Path('runs/heldout-three-task-001/verification-0119/runs/heldout-cube-formal-gate-001/result.json');gate=json.loads(gatepath.read_text());hashes[gatepath.as_posix()]=hashlib.sha256(gatepath.read_bytes()).hexdigest()
    manifestpath=Path('runs/jepawms-intake-001/weights/cube/training_manifest.json');manifest=json.loads(manifestpath.read_text());hashes[manifestpath.as_posix()]=hashlib.sha256(manifestpath.read_bytes()).hexdigest()
    result=dict(completed=True,cohorts=cohorts,counts={k:len(v) for k,v in cohorts.items()},namespaced_id_overlap=sorted(keys['dev']&keys['other']),numeric_id_collisions_not_overlap=sorted(numeric['dev']&numeric['other']),historical_gate={'passed':gate['passed'],'reference_episodes':gate['reference_episodes'],'fresh_episodes':gate['pilot_episodes'],'exact_overlap':gate['exact_overlap'],'scope':'Historical initial-state/distribution gate, not rerun here; not full checkpoint membership proof'},training_manifest_content_hash_mode=manifest.get('content_hash_mode'),boundaries=['development source original expert HDF;351 source separately collected fresh HDF','different namespaces mean numeric episode equality is not evidence of shared trajectory','both cohorts already inspected extensively; neither is untouched confirmation','checkpoint per-episode membership not certified by this metadata audit','new independent confirmation requires prospectively locked method and fresh data, not rebranding these cohorts'],input_hashes=hashes)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['cohorts','input_hashes']},indent=2))


if __name__=='__main__':main()
