"""Export verified CEM evidence without checkpoints or large rendered frames."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ['root','run','release','output','validation']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();validation=json.loads(a.validation.read_text())
    assert validation['passed'] and validation['phase']=='full' and validation['scene_count']==193
    files=[]
    for i in [s['scene'] for s in validation['scenes']]:
        for stage in ['capture','replay']:
            matches=[d for d in (a.run/f'scene-{i:03d}').glob(stage+'-*') if d.is_dir() and (d/'result.json').exists() and json.loads((d/'result.json').read_text()).get('completed')]
            assert len(matches)==1;d=matches[0]
            files.extend(d.glob('*.json'));files.extend(d.glob('*.py'));files.append(d/'candidate_actions.npy')
            if stage=='capture':files.append(d/'search_costs.npz')
    files.extend(f for f in a.release.iterdir() if f.is_file())
    files.extend((root/'runs').glob('cube193-cem-*.json'))
    files.extend((root/'runs').glob('cube193-cem-*.sbatch'))
    files.extend((root/'runs').glob('cube193-cem-*.log'))
    files.extend((root/'runs/cube193-metrics-001').glob('*'))
    files.extend((root/'runs/cube193-cem-summary-001').glob('*'))
    files.extend(root/name for name in ['dispatch_cube_cem.py','validate_cube_cem_run.py','export_cube_cem_evidence.py','summarize_cube_cem_audit.py'])
    files=list(sorted(set(f.resolve() for f in files if f.is_file())))
    manifest=[]
    with zipfile.ZipFile(a.output,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:
            assert f.is_relative_to(root)
            name=f.relative_to(root).as_posix();raw=f.read_bytes()
            manifest.append(dict(name=name,size=len(raw),sha256=hashlib.sha256(raw).hexdigest()));z.writestr(name,raw)
        z.writestr('manifest.json',json.dumps(dict(verified_complete=True,scene_count=193,files=manifest),indent=2))
    print(json.dumps(dict(archive=str(a.output),bytes=a.output.stat().st_size,sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),files=len(files)),indent=2))

if __name__=='__main__':main()
