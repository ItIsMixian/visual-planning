"""Coverage-conditioned descriptive audit of frozen native-cost margin bins."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from analyze_cube_calibration_overlap import margin


def aggregate(rows):
    n=len(rows);covered=sum(r['successful_candidates']>0 for r in rows);success=sum(r['success'] for r in rows)
    return dict(n=n,covered=covered,native_success=success,coverage_rate=covered/n if n else None,success_given_coverage=success/covered if covered else None,random_expected_success=sum(r['successful_candidates']/62 for r in rows),mean_successful_candidates_given_coverage=sum(r['successful_candidates'] for r in rows)/covered if covered else None)


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['run','protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();c=json.loads(a.protocol.read_text());bins=a.run/'overlap-001/frozen-margin-bins.json';cuts=json.loads(bins.read_text())['cuts'];a.output.mkdir(exist_ok=False,parents=True);results={};hashes={}
    for cohort,n in [('dev',193),('other',351)]:
        rows=[]
        for f in sorted((a.run/'cost-maps'/(cohort+'_P')).glob('scene-*/cost-map.npz')):
            with np.load(f) as z:
                cost=z['cost_map'].mean((1,2));labels=z['success'];m=margin(cost)
                rows.append(dict(scene=int(f.parent.name.split('-')[1]),bin=int(np.searchsorted(cuts,m,side='right')),margin=m,successful_candidates=int(labels.sum()),success=float(labels[cost==cost.min()].mean())))
            hashes[str(f.relative_to(a.run))]=hashlib.sha256(f.read_bytes()).hexdigest()
        assert len(rows)==n
        strata=[aggregate([r for r in rows if r['bin']==b]) for b in range(4)];assert sum(s['covered'] for s in strata)==aggregate(rows)['covered']
        results[cohort]=dict(overall=aggregate(rows),strata=strata,rows=rows)
    (a.output/'result.json').write_text(json.dumps(dict(completed=True,protocol=c,protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),bins_sha256=hashlib.sha256(bins.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inputs=hashes,results=results),indent=2))
    print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in results.items()},indent=2))


if __name__=='__main__':main()
