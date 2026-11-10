"""CPU-only native-loss and frozen-module gradient acceptance checks."""
import argparse
import json
from pathlib import Path
import torch
from cube_physical_training import build_model,PhysicalHead,FeatureCache,losses,state_hash,sha


def main():
    ap=argparse.ArgumentParser(__doc__)
    for k in ['root','run','cache','output']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();wm,cfg=build_model(a.root,'cpu');head=PhysicalHead(a.run/'training-head/readout.npz');cache=FeatureCache(a.cache)
    original_loss=cfg.get('loss',{})
    original_rollout=cfg.get('model',{}).get('rollout_cfg',{})
    assert original_rollout.get('rollout_steps',0)==0,'Original rollout objective requires explicit matching before proceeding'
    assert all(original_loss.get(k,0)==wm.model.cfgs_loss[k] for k in ['cos_loss_weight','l1_loss_weight','l2_loss_weight','smooth_l1_loss_weight'])
    assert original_loss.get('proprio_loss',False)==wm.model.proprio_loss
    split=json.loads((a.run/'split.json').read_text());sids=split['train_scene_ids'][:2]
    assert set(split['train_episode_ids']).isdisjoint(split['evaluation_episode_ids'])
    wm.model.predictor.requires_grad_(True);wm.eval()
    frozen={name:state_hash(getattr(wm.model,name)) for name in ['encoder','action_encoder','proprio_encoder']};before=state_hash(wm.model.predictor)
    batch=cache.batch(sids,[[0,1],[2,3]],2,'cpu')
    base,physical,pv=losses(wm,head,batch)
    af=wm.model.encode_act(batch['actions']);v,_,p=wm.model.forward_pred(batch['visual'],af,batch['proprio'])
    manual=(v[:,-1]-batch['target_visual']).square().mean()+(p[:,-1]-batch['target_proprio']).square().mean()
    torch.testing.assert_close(base,manual,rtol=1e-6,atol=1e-7)
    gp=torch.autograd.grad(physical,pv,retain_graph=True)[0]
    assert torch.isfinite(gp).all() and gp.norm()>0
    assert not any(v.requires_grad for v in head.buffers())
    optimizer=torch.optim.AdamW(wm.model.predictor.parameters(),lr=1e-5,weight_decay=.01)
    (base+.1*physical).backward()
    assert all(p.grad is None for name in frozen for p in getattr(wm.model,name).parameters())
    norm=torch.nn.utils.clip_grad_norm_(wm.model.predictor.parameters(),1.0);assert torch.isfinite(norm)
    optimizer.step();assert state_hash(wm.model.predictor)!=before
    assert all(state_hash(getattr(wm.model,k))==v for k,v in frozen.items())
    result={'passed':True,'device':'cpu','original_loss_config':original_loss,'original_rollout_config':original_rollout,'native_loss_matches_manual_L2':True,'physical_gradient_norm':float(gp.norm()),'predictor_gradient_norm':float(norm),'frozen_modules_unchanged':True,'head_frozen':True,'base_loss':float(base.detach()),'physical_loss':float(physical.detach()),'checkpoint_file_sha256':sha(a.root/'runs/jepawms-hf-assets-001/cube/inference.pt')}
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
