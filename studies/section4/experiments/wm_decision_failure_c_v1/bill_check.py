"""Recompute the report's paired outcomes without importing the experiment code.
Use --worktrees for the private archive and --render for the paired CPU directory.
All reported differences are in proportions. No inputs are modified.
"""
import argparse, csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

def require(x, msg):
    if not x:
        raise ValueError(msg)

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def unique(rows, fields):
    result = {}
    for r in rows:
        key = tuple(r[f] for f in fields)
        require(key not in result and all(str(v).strip() for v in key), "duplicate/empty key")
        result[key] = r
    return result

def paired(a,b):
    require(set(a)==set(b) and len(a)>0, "unmatched arms")
    return np.array([int(b[k])-int(a[k]) for k in sorted(a)])

def binary(x):
    require(str(x) in ("True","False","0","1"),"invalid binary")
    return int(str(x) in ("True","1"))

def exact(f,b):
    n=f+b
    return min(1.,2*sum(math.comb(n,i) for i in range(min(f,b)+1))/(2**n))

def holm(ps):
    result={}
    ceiling=0.
    for i,k in enumerate(sorted(ps,key=ps.get)):
        ceiling=max(ceiling,min(1.,(len(ps)-i)*ps[k]))
        result[k]=ceiling
    return result

def ci(d,seed,n=20000):
    draws=np.random.default_rng(seed).integers(0,len(d),size=(n,len(d)))
    return np.quantile(np.asarray(d)[draws].mean(1),[.025,.975]).tolist()

def readcsv(p):
    with p.open(encoding="utf-8-sig",newline="") as src:
        return list(csv.DictReader(src))

def win(score):
    require(np.isfinite(score).all(),"nonfinite score")
    return int(np.argmin(score))

def cube(g):
    rows=readcsv(g/"candidate_scores_v2/confirmation/per_candidate_metrics.csv")
    index=unique(rows,["parent_key","candidate_index"])
    keys=sorted({k for k,i in index})
    require(len(keys)==20 and set(index)=={(k,str(i)) for k in keys for i in range(320)},"candidate keys")
    for label in ("fixed25_success","ever_success"):
        for natural in (False,True):
            totals=[]
            for k in keys:
                r=[index[k,str(i)] for i in range(320)]
                mask=np.array([not natural or x["source"]=="natural_cem_final_round" for x in r])
                require(mask.sum()==(300 if natural else 320),"pool size")
                y=np.array([binary(x[label]) for x in r])
                with np.load(g/"candidate_replay_v3/confirmation"/(k+".npz")) as data:
                    require(np.array_equal(y,data[label]),"replay disagrees")
                y=y[mask]
                item=[int(y.max())]
                for name in ("E1","E2","E3","E4","E6"):
                    a=np.array([float(x[name]) for x in r])[mask]
                    item.append(int(y[win(a)]))
                    if not natural:
                        item.append(int(1+(a<a[y==1].min()).sum()))
                totals.append(item)
            arr=np.array(totals)
            print("Cube",label,"natural" if natural else "mixed", "coverage then E1 E2 E3 E4 E6",arr.sum(0).tolist() if natural else arr[:,[0,1,3,5,7,9]].sum(0).tolist())
            if not natural:
                print("best ranks",arr[:,2::2].mean(0).tolist())

def execution(x):
    root=x/"runs/pusht_top1_mean_disentangle_v1"
    rank=x/"runs/pusht_first25_rank_attribution_v1"
    base=x/"reports/pusht_top1_mean_disentangle_v1"
    manifest=base/"confirmation_scene_manifest_v1.json"
    lock=read(base/"frozen_confirmation_protocol_v1.json")
    require(hashlib.sha256(manifest.read_bytes()).hexdigest()==lock["scene_manifest_sha256"],"manifest changed")
    scenes=read(manifest)["scenes"]
    require(len(scenes)==len(unique(scenes,["original_demo_id"]))==40,"confirmation units")
    for confirm in (False,True):
        pvals={}
        for m in ["native_lewm","dino_wm","jepa_wm"]:
            if confirm:
                name=m.split("_")[0]
                rec=[]
                for i,s in enumerate(scenes):
                    folder=root/("confirmation_execution_"+name+"_v1")
                    if i>=20 and name!="native":
                        folder=rank/("confirmation_execution_"+name+"_tail20_v1")
                    r=read(folder/("scene_%03d.json"%i))
                    require((r["scene_id"],r["scene_index"],r["model"])==(s["scene_id"],i,m),"execution alignment")
                    rec.append([binary(r["groups"][a]["full_success"]) for a in ["N1","NM","F1","FM"]])
                seed=lock["statistics"]["paired_bootstrap_seed"]
            else:
                rs=sorted(readcsv(base/("analysis_"+m)/"per_scene.csv"),key=lambda r:int(r["scene_index"]))
                require(len(unique(rs,["scene_id"]))==len(rs)==100,"main units")
                rec=[[binary(r[a+"_success"]) for a in ["N1","NM","F1","FM"]] for r in rs]
                seed=20261206
            y=np.array(rec)
            d=y[:,2]-y[:,0]
            f,b=int((d>0).sum()),int((d<0).sum())
            pvals[m]=exact(f,b)
            print("Execution",len(y),m,y.sum(0).tolist(),f,b,ci(d,seed),pvals[m])
        print("Holm",holm(pvals))

def history(x):
    base=x/"runs/wm_history_drift_causal_v1"
    for folder in ["agent_b/confirm_native_v5","agent_c/confirm_dino_v2"]:
        arms=defaultdict(dict)
        for seed in [42,43,44]:
            rs=readcsv(base/folder/("seed%d"%seed)/"historical_interventions.csv")
            unique(rs,["original_demo_id","scene_id","condition"])
            for r in rs:
                key=int(r["original_demo_id"]),seed
                col=arms[r["condition"]]
                require(key not in col,"repeated demo and seed")
                col[key]=binary(r["selected_success"])
        ps={}
        for after,before in [("RESET_4","SHAM_4"),("ONE_STEP","FREE")]:
            d=paired(arms[before],arms[after])
            require(len(d)==255 and len(set(k[0] for k in arms[after]))==85,"history coverage")
            means=d.reshape(85,3).mean(1)
            signs=np.random.default_rng(20261127).choice([-1.,1.],size=(5000,85))
            p=(1+int((np.abs((signs*means).mean(1))>=abs(means.mean())-1e-15).sum()))/5001
            ps[after]=p
            print(folder,after,sum(arms[before].values()),sum(arms[after].values()),int((d>0).sum()),int((d<0).sum()),ci(means,20261126,5000),p)
        print("Holm",holm(ps))

def rendering(z):
    for prefix in ("pair","softpair"):
        files=sorted(z.glob(prefix+"_*.npz"))
        require(len(files)==20,"incomplete rendering")
        rows=[]
        for file in files:
            with np.load(file) as d:
                a,b=d["old"][:,0],d["new"][:,0]
                require(a.shape==b.shape==(320,),"bad shape")
                i,j=win(a),win(b)
                rows.append([int(i!=j),spearmanr(a,b)[0],len(set(np.argsort(a,kind="stable")[:10])&set(np.argsort(b,kind="stable")[:10])),int(d["fixed"][i]),int(d["fixed"][j]),int(d["ever"][i]),int(d["ever"][j])])
        arr=np.array(rows)
        print(prefix,"switches",arr[:,0].sum(),"rho,top10",arr[:,1:3].mean(0),"terminal,ever",arr[:,3:].sum(0))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--worktrees",type=Path,required=True)
    parser.add_argument("--render",type=Path,required=True)
    args=parser.parse_args()
    x=args.worktrees/"wm_history_drift_causal_v1"
    execution(x)
    history(x)
    cube(args.worktrees/"wm_decision_failure_c_v1/runs/wm_decision_failure_c_v1")
    rendering(args.render)

