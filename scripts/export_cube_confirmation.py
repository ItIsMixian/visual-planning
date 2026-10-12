"""Export verified diagnostics and compact feature evidence without pixel duplication."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import numpy as np
    root=a.root.resolve();run=root/'runs/cube-fresh-diagnostic-001'
    summary=json.loads((root/'runs/cube-fresh-summary-001/summary.json').read_text());assert summary['complete']
    pose=json.loads((root/'runs/cube-fresh-pose-analysis-001/analysis.json').read_text());assert pose['complete']
    manifest=[]
    with zipfile.ZipFile(a.output,'x',zipfile.ZIP_DEFLATED) as z:
        def add(name,data):
            z.writestr(name,data);manifest.append({'path':name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
        for name in ['cube-fresh-prepared-001','cube-fresh-summary-001','cube-fresh-pose-analysis-001','cube-fresh-release-001','cube-fresh-pipeline-release-001','cube-fresh-pose-release-001']:
            for f in sorted((root/'runs'/name).rglob('*')):
                if f.is_file() and f.suffix in ['.json','.py','.log','.sbatch']:
                    add(str(f.relative_to(root)).replace('\\','/'),f.read_bytes())
        for scene in summary['records']:
            folder=run/f'scene-{scene["scene"]:03d}'
            for f in sorted(folder.rglob('*')):
                if f.is_file() and (f.suffix in ['.json','.log','.npy'] or f.name in ['predicted_features.npz','search_costs.npz']):
                    add(str(f.relative_to(root)).replace('\\','/'),f.read_bytes())
            for f in sorted(folder.glob('replay-*/*_actual.npz')):
                with np.load(f,allow_pickle=False) as data:
                    features=data['features'];buf=io.BytesIO();np.savez_compressed(buf,features=features)
                name=str(f.relative_to(root)).replace('\\','/').replace('_actual.npz','_features_only.npz')
                add(name,buf.getvalue())
        add('export_provenance.json',json.dumps({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'pixel_arrays':'Retained on HPC; exported features preserve the exact tensors used in scoring.'},indent=2).encode())
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps({'file':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'files':len(manifest),'bytes':a.output.stat().st_size}),flush=True)


if __name__=='__main__':main()
