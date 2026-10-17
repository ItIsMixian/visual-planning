"""Read-only audit of selected development CV versus nested estimates."""
import argparse,json,hashlib
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['run','output','protocol']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(exist_ok=False,parents=True);rows=[];hashes={}
    for method in ['decision','top2']:
        fitpath=a.run/f'{method}-fit-001/result.json';transferpath=a.run/f'{method}-transfer-001/result.json';protocolpath=a.run/f'{method}-protocol.json'
        fit=json.loads(fitpath.read_text());transfer=json.loads(transferpath.read_text());config=json.loads(protocolpath.read_text());grid=config['grid']
        assert fit['protocol_sha256']==hashlib.sha256(protocolpath.read_bytes()).hexdigest()==transfer['protocol_sha256']
        frozen=a.run/f'{method}-fit-001/frozen-model.json';assert transfer['frozen_sha256']==hashlib.sha256(frozen.read_bytes()).hexdigest()
        for f in [fitpath,transferpath,protocolpath,frozen]:hashes[str(f.relative_to(a.run))]=hashlib.sha256(f.read_bytes()).hexdigest()
        for head,r in fit['heads'].items():
            scores=r.get('final_cv',r.get('final_cv_success_mean'));idx=grid.index(r['selected']);assert scores[idx]==max(scores)
            nested=r['performance']['success_sum'];selected=scores[idx]*193
            rows.append(dict(method=method,head=head,selected=r['selected'],selected_dev_cv_success=round(selected,10),nested_dev_success=nested,selected_minus_nested=round(selected-nested,10),other_success=transfer['heads'][head]['performance']['success_sum'],outer_choices=[x['selected'] for x in r['outer_fits']],outer_training_counts=[x['fit']['informative_scenes'] for x in r['outer_fits']]))
    result=dict(completed=True,protocol=json.loads(a.protocol.read_text()),protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),inputs=hashes,rows=rows)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
