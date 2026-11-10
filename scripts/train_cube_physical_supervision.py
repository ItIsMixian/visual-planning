"""Matched predictor-only controls with a training-only frozen physical readout."""
import argparse
import copy
import json
import time
import os
import uuid
from pathlib import Path
import numpy as np
import torch
from cube_physical_training import build_model,PhysicalHead,FeatureCache,losses,state_hash,schedule,sha,frozen_modules,enable_predictor_training
from run_cube_physical_gpu_job import write_json


def save_predictor(model,path):
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temp);os.replace(temp,path)


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','cache','output']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--deadline',type=float,required=True,help='Absolute Unix deadline inside GPU allocation')
    a=ap.parse_args();assert torch.cuda.is_available() and torch.cuda.device_count()==1
    a.output.mkdir(exist_ok=True,parents=True);cfg=json.loads((a.run/'protocol.json').read_text());split=json.loads((a.run/'split.json').read_text())
    if (a.output/'selection.json').exists():
        assert json.loads((a.output/'selection.json').read_text())['protocol_sha256']==sha(a.run/'protocol.json');return
    assert set(split['train_episode_ids']).isdisjoint(split['evaluation_episode_ids'])
    assert json.loads((a.cache/'identity.json').read_text())['complete']
    wm,original=build_model(a.root,'cuda');head=PhysicalHead(a.run/'training-head/readout.npz').to('cuda');cache=FeatureCache(a.cache)
    assert original['model'].get('rollout_cfg',{}).get('rollout_steps')==2
    assert all(original['loss'].get(k,0)==wm.model.cfgs_loss[k] for k in ['cos_loss_weight','l1_loss_weight','l2_loss_weight','smooth_l1_loss_weight'])
    assert original['loss'].get('proprio_loss',True)==wm.model.proprio_loss
    predictor=wm.model.predictor;enable_predictor_training(wm);modules=frozen_modules(wm)
    original_state={k:v.detach().cpu().clone() for k,v in predictor.state_dict().items()}
    frozen={k:state_hash(v) for k,v in modules.items()}
    rows,pairs,hs,prefixes=schedule(split['train_scene_ids']);assert set(rows.flatten()).issubset(split['train_scene_ids'])
    if (a.output/'schedule.npz').exists():
        with np.load(a.output/'schedule.npz') as z:
            for k,v in [('scene',rows),('pairs',pairs),('window_start',hs),('rollout_prefix',prefixes)]:np.testing.assert_array_equal(z[k],v)
    else:
        temp=a.output/('schedule-'+uuid.uuid4().hex+'.npz');np.savez_compressed(temp,scene=rows,pairs=pairs,window_start=hs,rollout_prefix=prefixes);os.replace(temp,a.output/'schedule.npz')
    wm.eval();ratios=[]
    for i in range(0 if (a.output/'physical-weight.json').exists() else 8):
        assert time.time()<a.deadline
        batch=cache.batch(rows[i,:2],pairs[i,:2],int(hs[i]),'cuda');base,phys,pv=losses(wm,head,batch,int(prefixes[i]))
        gb=torch.autograd.grad(base,pv,retain_graph=True)[0].norm();gp=torch.autograd.grad(phys,pv)[0].norm()
        assert torch.isfinite(gb) and torch.isfinite(gp) and gp>0
        ratios.append(float(.1*gb/gp.clamp_min(1e-12)))
    if (a.output/'physical-weight.json').exists():weight=json.loads((a.output/'physical-weight.json').read_text())['weight']
    else:
        weight=float(np.clip(np.median(ratios),1e-4,10))
        write_json(a.output/'physical-weight.json',{'weight':weight,'ratios':ratios,'training_only':True,'clipped':weight!=float(np.median(ratios))})
    opt_cfg=cfg['optimizer']
    assert cfg['sampler']['effective_pairs']==8 and cfg['sampler']['micro_pairs']==2 and cfg['sampler']['accumulation']==4
    def optimizer():return torch.optim.AdamW(predictor.parameters(),lr=opt_cfg['lr'],weight_decay=opt_cfg['weight_decay'],betas=tuple(opt_cfg['betas']))
    def update(opt,i,w):
        opt.zero_grad(set_to_none=True);totals=np.zeros(2)
        for lo in range(0,8,2):
            b=cache.batch(rows[i,lo:lo+2],pairs[i,lo:lo+2],int(hs[i]),'cuda')
            base,physical,_=losses(wm,head,b,int(prefixes[i]));loss=(base+w*physical)/4
            assert torch.isfinite(loss);loss.backward();totals+=[float(base.detach())/4,float(physical.detach())/4]
        norm=torch.nn.utils.clip_grad_norm_(predictor.parameters(),opt_cfg['clip_grad_norm']);assert torch.isfinite(norm);opt.step()
        return totals.tolist()
    timing={}
    for arm,w in ([] if (a.output/'timing.json').exists() else [('control',0.),('physical',weight)]):
        predictor.load_state_dict(original_state);predictor.train();torch.manual_seed(20261110);torch.cuda.manual_seed_all(20261110);opt=optimizer()
        for i in range(2):update(opt,i,w)
        torch.cuda.synchronize();start=time.monotonic()
        for i in range(2,6):update(opt,i,w)
        torch.cuda.synchronize();timing[arm]=(time.monotonic()-start)/4;del opt
    if (a.output/'timing.json').exists():steps=json.loads((a.output/'timing.json').read_text())['steps']
    else:
        steps=min(2000,int(5400/max(timing.values())));assert steps>=200,'Insufficient matched step budget'
        write_json(a.output/'timing.json',{'seconds_per_step':timing,'steps':steps,'selection_used_model_outcomes':False})
    for arm,w in [('control',0.),('physical',weight)]:
        predictor.load_state_dict(original_state);predictor.train();torch.manual_seed(20261110);torch.cuda.manual_seed_all(20261110);opt=optimizer()
        dest=a.output/arm;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():continue
        started=time.monotonic();completed=0;prior_seconds=0.
        if (dest/'resume.pt').exists():
            resume=torch.load(dest/'resume.pt',map_location='cuda',weights_only=False)
            assert resume['protocol_sha256']==sha(a.run/'protocol.json')
            predictor.load_state_dict(resume['predictor']);opt.load_state_dict(resume['optimizer']);completed=resume['step'];prior_seconds=resume['seconds']
            torch.set_rng_state(resume['cpu_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in resume['cuda_rng']]);del resume
        with (dest/('train-'+uuid.uuid4().hex+'.jsonl')).open('x') as log:
            for i in range(completed,steps):
                if time.time()>a.deadline-900 or prior_seconds+time.monotonic()-started>5400:break
                values=update(opt,i,w);completed=i+1
                if completed%100==0 or completed==steps:
                    assert all(state_hash(modules[k])==v for k,v in frozen.items())
                    assert all(p.grad is None for module in modules.values() for p in module.parameters())
                    save_predictor(predictor,dest/f'predictor-step-{completed:04d}.pt')
                    payload={'predictor':predictor.state_dict(),'optimizer':opt.state_dict(),'step':completed,'seconds':prior_seconds+time.monotonic()-started,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'protocol_sha256':sha(a.run/'protocol.json')}
                    temp=dest/('resume.tmp-'+uuid.uuid4().hex);torch.save(payload,temp);os.replace(temp,dest/'resume.pt')
                    row={'step':completed,'base_loss':values[0],'physical_loss':values[1],'elapsed_seconds':prior_seconds+time.monotonic()-started};log.write(json.dumps(row)+'\n');log.flush();print(arm,row,flush=True)
        write_json(dest/'result.json',{'completed_steps':completed,'weight':w,'seconds':prior_seconds+time.monotonic()-started,'frozen_modules_unchanged':True});del opt
    common=sorted(set(p.name for p in (a.output/'control').glob('predictor-step-*.pt'))&set(p.name for p in (a.output/'physical').glob('predictor-step-*.pt')))
    assert common and int(common[-1].split('-')[-1].split('.')[0])>=200
    selection={'checkpoint':common[-1],'selection':'largest common completed prefix; no evaluation result used','planned_steps':steps,'physical_weight':weight,'base_predictor_sha256':state_hash_from_dict(original_state),'head_sha256':sha(a.run/'training-head/readout.npz'),'protocol_sha256':sha(a.run/'protocol.json')}
    write_json(a.output/'selection.json',selection);print('TRAINING COMPLETE',selection,flush=True)


def state_hash_from_dict(values):
    import hashlib
    h=hashlib.sha256()
    for k,v in sorted(values.items()):h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


if __name__=='__main__':main()
