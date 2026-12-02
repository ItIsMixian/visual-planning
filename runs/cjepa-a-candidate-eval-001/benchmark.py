from pathlib import Path
import os,sys,time,shutil,json,hashlib,subprocess
from datetime import datetime,timezone
p=Path(__file__).resolve().parent
base=p.parent;formal=base/'cjepa-no-proprio-formal-001'
pub=p/'published.ckpt';a=formal/'A/final-state.pt'
def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
        return h.hexdigest()
def save(n,data):
    with (p/n).open('x') as f:json.dump(data,f,indent=2)
def main():
    t0=time.monotonic()
    assert json.loads((formal/'A/completed.json').read_text())=={'epoch':30,'job':'49543'}
    archive=json.loads((p/'identity.json').read_text())
    assert sha(p/'protocol.json')==archive['protocol']['shared_protocol_sha256']
    assert sha(p/'cjepa_protocol.json')==archive['protocol']['cjepa_protocol_sha256']
    for k in ['actions.npy','replay_pixels.npz','result.json']:
        for i in range(300):
            n=f'scene-{i:03d}/'+k
            assert sha(p/'bank'/n)==archive['inputs'][n]
    expected=(p/'formal-verification.txt').read_text().splitlines()
    config_sha=next(line.split()[0] for line in expected if line.endswith('A/configuration.yaml'))
    weight_sha=next(line.split()[0] for line in expected if line.endswith('A/final-state.pt'))
    assert sha(a)==weight_sha and sha(formal/'A/configuration.yaml')==config_sha
    import torch
    assert 'A100' in torch.cuda.get_device_name()
    pilot=[0,100,200];rest=[i for i in range(300) if i not in pilot]
    common=[sys.executable,'-u',str(p/'diagnose_cjepa_shared_bank.py'),'--root',str(p),'--protocol',str(p/'protocol.json'),'--cjepa_protocol',str(p/'cjepa_protocol.json'),'--bank',str(p/'bank'),'--repo',str(base/'cjepa-no-proprio-preflight-001/upstream'),'--data-h5',str(p/'input.h5'),'--published-checkpoint',str(pub),'--encoder-device','cuda']
    def run(arm,label,ids):
        dst=p/(arm+'-'+label);args=common+['--output',str(dst),'--scene-ids',','.join(map(str,ids))]
        if arm=='published':args+=['--reference-dir',str(p/'reference')]
        else:args+=['--weights',str(a),'--weights-sha256',weight_sha]
        start=time.monotonic()
        subprocess.run(args,check=True)
        dt=time.monotonic()-start
        times=[json.loads(f.read_text())['seconds'] for f in sorted(dst.glob('scene-*/result.json'))]
        assert len(times)==len(ids)
        return dt,sum(times)/len(times)
    elapsed,speed=run('published','pilot',pilot)
    overhead=max(0,elapsed-3*speed)
    estimate=time.monotonic()-t0+3*overhead+597*speed
    save('published-timing.json',dict(seconds=elapsed,seconds_per_scene=speed,projected_total=estimate,remaining_work='297 published + 300 A',job=os.environ['SLURM_JOB_ID']))
    if estimate>3600:
        save('stop.json',dict(reason='projected_over_one_A100_hour',seconds=estimate));return
    run('published','remaining',rest)
    elapsed,speed=run('A','pilot',pilot)
    estimate=time.monotonic()-t0+max(0,elapsed-3*speed)+297*speed
    save('A-timing.json',dict(seconds=elapsed,seconds_per_scene=speed,projected_total=estimate))
    if estimate>3600:
        save('stop.json',dict(reason='A_projected_over_one_A100_hour',seconds=estimate));return
    run('A','remaining',rest)
    save('endpoint-complete.json',dict(status='success',seconds=time.monotonic()-t0,job=os.environ['SLURM_JOB_ID'],weights_sha256=weight_sha,config_sha256=config_sha))
if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        save('failure.json',dict(status='failed',traceback=traceback.format_exc()));raise

