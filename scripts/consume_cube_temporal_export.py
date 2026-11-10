"""Verify downloaded parts, stage horizon data, and run the fixed local analysis."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--downloads',type=Path,required=True)
    a=ap.parse_args();r=a.run;receipt=json.loads((r/'remote-proof/release/archive-receipt.json').read_text())
    verified=set();deadline=time.monotonic()+1200
    while len(verified)<len(receipt['parts']):
        assert time.monotonic()<deadline,'Timed out waiting for downloaded parts'
        for part in receipt['parts']:
            name=part['name'];assert Path(name).name==name;p=a.downloads/name
            if name not in verified and p.exists() and p.stat().st_size==part['bytes']:
                assert sha(p)==part['sha256'],name;verified.add(name);print('VERIFIED PART',name,flush=True)
        if len(verified)<len(receipt['parts']):time.sleep(2)
    archive=r/'temporal-export.zip'
    with archive.open('xb') as dest:
        for part in receipt['parts']:
            with (a.downloads/part['name']).open('rb') as f:
                for b in iter(lambda:f.read(8*1024*1024),b''):dest.write(b)
    assert sha(archive)==receipt['archive_sha256']
    out=r/'export';out.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all((out/n).resolve().is_relative_to(out.resolve()) for n in z.namelist())
        z.extractall(out)
    cfg=json.loads((r/'protocol.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['completed'] and manifest['scenes']==193 and manifest['protocol_sha256']==sha(r/'protocol.json')
    assert set(map(int,manifest['files']))==set(cfg['scene_ids'])
    for sid,h in manifest['files'].items():assert sha(out/f'scene-{int(sid):03d}'/'paired.npz')==h
    print('ALL EXPORT FILES VERIFIED',flush=True)
    scripts=Path(__file__).parent
    def run(name,args):subprocess.run([sys.executable,str(scripts/name)]+list(map(str,args)),check=True)
    run('prepare_cube_temporal_readouts.py',['--data',out,'--protocol',r/'protocol.json','--output',r/'prepared'])
    run('run_cube_temporal_readouts.py',['--prepared',r/'prepared','--output',r/'fits'])
    run('audit_cube_temporal_readouts.py',['--prepared',r/'prepared','--fits',r/'fits','--output',r/'independent-audit.json'])
    state=json.loads((r/'state.json').read_text());state.update(status='completed_pending_document',all_export_hashes_verified=True,independent_audit='independent-audit.json',curves='fits/curves.json',gpu_hours=0,sealed_access=False)
    (r/'state.json').write_text(json.dumps(state,indent=2));print('LOCAL TEMPORAL ANALYSIS COMPLETE',flush=True)


if __name__=='__main__':main()
