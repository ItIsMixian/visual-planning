"""Collect existing stage results without fitting, selection, or new inference."""
import argparse,json,hashlib,datetime
from pathlib import Path


SPECS=[('residual','001'),('nonlinear','001'),('fullmap','002'),('channel','001'),('decision','001'),('top2','001'),('top2-lowdim','001')]


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(exist_ok=False,parents=True);rows=[];sources={}
    def read(path):
        sources[str(path.relative_to(a.run))]=hashlib.sha256(path.read_bytes()).hexdigest();return json.loads(path.read_text())
    for method,version in SPECS:
        fit=read(a.run/f'{method}-fit-{version}/result.json');other=read(a.run/f'{method}-transfer-{version}/result.json');assert fit['completed'] and other['completed']
        for head in ['goal64','control64']:
            f=fit['heads'][head];t=other['heads'][head];dev=f['nested_oof']['corrected_full'] if 'nested_oof' in f else f['performance'];transfer=t.get('corrected_full',t.get('performance'))
            rows.append(dict(method=method,head=head,kind='prediction_only_learned',development_nested=dev,other351=transfer,selection='development only; outer CV reports full selection procedure',interpretation='exploratory previously inspected cohorts; conditional intervals'))
    top=read(a.run/'top2-lowdim-transfer-001/result.json');fit=read(a.run/'top2-lowdim-fit-001/result.json')
    rows.append(dict(method='fixed_second',kind='untrained_reference',development=fit['heads']['goal64']['fixed_second'],other351=top['heads']['goal64']['fixed_second']))
    oracle=read(a.run/'oracle-costs-001/result.json')
    rows.append(dict(method='true_goal_cost_replacement',kind='privileged_future_diagnostic',development=oracle['cohorts']['dev']['summary']['true_goal'],other351=oracle['cohorts']['other']['summary']['true_goal']))
    identity=read(a.run/'cohort-identity-audit-001/result.json');coverage=read(a.run/'coverage-margin-001/result.json');shortlist=read(a.run/'topk-001/result.json')
    result=dict(completed=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Interim research consolidation; not the authorization deadline closeout',baseline={'development':72,'other351':130},rows=rows,coverage={k:v['overall'] for k,v in coverage['results'].items()},shortlist={k:v['success_sum']['P_full'] for k,v in shortlist['results'].items()},identity_boundaries=identity['boundaries'],decision='Retain original scorer; no learned method has established reliable transferable gain',remaining=['No untouched prospective confirmation','No new closed-loop/CEM evaluation','No new world-model training','No deployable verifier for oracle shortlist gains'],gpu_hours_used=0,input_hashes=sources)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({'rows':len(rows),'decision':result['decision'],'gpu_hours':0},indent=2))


if __name__=='__main__':main()
