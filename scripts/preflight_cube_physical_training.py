"""CPU-only native-loss and frozen-module gradient acceptance checks."""
import argparse
import json
from pathlib import Path
import torch
from cube_physical_training import build_model,PhysicalHead,FeatureCache,losses,state_hash,sha,frozen_modules,enable_predictor_training


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','cache','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();wm,cfg=build_model(a.root,'cpu');head=PhysicalHead(a.run/'training-head/readout.npz');cache=FeatureCache(a.cache)
    original_loss=cfg.get('loss',{})
    original_rollout=cfg.get('model',{}).get('rollout_cfg',{})
    assert original_rollout.get('rollout_steps')==2 and original_rollout['do_sequential_rollout'] and not original_rollout['do_parallel_rollout'] and original_rollout['rollout_stop_gradient']
    assert all(original_loss.get(k,0)==wm.model.cfgs_loss[k] for k in ['cos_loss_weight','l1_loss_weight','l2_loss_weight','smooth_l1_loss_weight'])
    assert original_loss.get('proprio_loss',True)==wm.model.proprio_loss
    split=json.loads((a.run/'split.json').read_text());sids=split['train_scene_ids'][:2]
    assert set(split['train_episode_ids']).isdisjoint(split['evaluation_episode_ids'])
    enable_predictor_training(wm);wm.eval();modules=frozen_modules(wm)
    frozen={name:state_hash(module) for name,module in modules.items()};before=state_hash(wm.model.predictor)
    batch=cache.batch(sids,[[0,1],[2,3]],0,'cpu')
    base,physical,pv=losses(wm,head,batch)
    af=wm.model.encode_act(batch['actions']);v,_,p=wm.model.forward_pred(batch['visual'],af,batch['proprio'])
    teacher=(v[:,:-1]-batch['visual'][:,1:]).square().mean()+(p[:,:-1]-batch['proprio'][:,1:]).square().mean()
    history=torch.cat([batch['visual'][:,:1],v[:,:1]],1).detach();prop_history=torch.cat([batch['proprio'][:,:1],p[:,:1]],1).detach()
    second,_,second_prop=wm.model.forward_pred(history,af[:,:2],prop_history)
    roll=(second[:,-1]-batch['visual'][:,2]).square().mean()+(second_prop[:,-1]-batch['proprio'][:,2]).square().mean()
    manual=teacher/3+roll/2
    torch.testing.assert_close(base,manual,rtol=1e-6,atol=1e-7)
    gp=torch.autograd.grad(physical,pv,retain_graph=True)[0]
    assert torch.isfinite(gp).all() and gp.norm()>0
    assert not any(v.requires_grad for v in head.buffers())
    optimizer=torch.optim.AdamW(wm.model.predictor.parameters(),lr=1e-5,weight_decay=.01)
    (base+.1*physical).backward()
    assert all(p.grad is None for module in modules.values() for p in module.parameters())
    norm=torch.nn.utils.clip_grad_norm_(wm.model.predictor.parameters(),1.0);assert torch.isfinite(norm)
    optimizer.step();assert state_hash(wm.model.predictor)!=before
    assert all(state_hash(modules[k])==v for k,v in frozen.items())
    result={'passed':True,'device':'cpu','original_loss_config':original_loss,'original_rollout_config':original_rollout,'native_loss_matches_manual_L2':True,'physical_gradient_norm':float(gp.norm()),'predictor_gradient_norm':float(norm),'frozen_modules_unchanged':True,'head_frozen':True,'base_loss':float(base.detach()),'physical_loss':float(physical.detach()),'checkpoint_file_sha256':sha(a.root/'runs/jepawms-hf-assets-001/cube/inference.pt')}
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
