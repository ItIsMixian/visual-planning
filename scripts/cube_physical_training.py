"""Explicit predictor-only fine-tuning adapter for the pinned Cube checkpoint."""
import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def state_hash(module):
    h=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def frozen_modules(wm):
    result={}
    for name in ['encoder','action_encoder','proprio_encoder']:
        module=getattr(wm.model,name,None)
        if module is not None:result[name]=module
    for name in ['action_encoder','proprio_encoder']:
        module=getattr(wm.model.predictor,name,None)
        if module is not None:result['predictor.'+name]=module
    return result


def enable_predictor_training(wm):
    wm.eval().requires_grad_(False);wm.model.predictor.requires_grad_(True)
    for module in frozen_modules(wm).values():module.eval().requires_grad_(False)


def build_model(root,device):
    import yaml
    import hdf5plugin
    source=root/'runs/jepawms-source-intake-001/source/49b87f6f4a8c620a509e51069676be24eb110338'
    sys.path.insert(0,str(source));os.environ['JEPAWM_DINOV2_REPO']=str(root/'runs/jepawms-dinov2-source-001')
    torch.hub.set_dir(str(root/'runs/jepawms-hf-assets-001/torch_hub'))
    weights=root/'runs/jepawms-hf-assets-001/cube'
    assert sha(weights/'inference.pt')=='fba3029f65ea8c73af7aab32888436be8d55d2af85cf8f7ed1c84b56ab3a1c2c'
    assert sha(weights/'params-pretrain.yaml')=='2d6fe9241882061b357bfaa9ea110e002d6f5cfedda61b675c93a8d193239f85'
    cfg=yaml.safe_load((weights/'params-pretrain.yaml').read_text());torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from app.vjepa_wm.modelcustom.stablewm_pointmaze_cost import build_stablewm_pointmaze_cost
    native=build_stablewm_pointmaze_cost(checkpoint_dir=weights,checkpoint='inference.pt',training_config=cfg,source_h5=root/'data/lewm/ogbench/cube_single_expert.h5',arm='vanilla_stepmatched',owner='vanilla',candidate_chunk_size=4,device=device,strict_checkpoint=True)
    wm=native.model;wm.eval().requires_grad_(False)
    assert wm.model.cfgs_loss['l2_loss_weight']==1
    assert all(wm.model.cfgs_loss[k]==0 for k in ['cos_loss_weight','l1_loss_weight','smooth_l1_loss_weight'])
    assert wm.model.proprio_loss
    return wm,cfg


class PhysicalHead(torch.nn.Module):
    def __init__(self,path):
        super().__init__()
        with np.load(path) as z:
            for name in ['mean','scale','weights','ymean']:
                self.register_buffer(name,torch.from_numpy(z[name].copy()).float())

    def forward(self,visual):
        x=visual[:,-1,0]
        x=x.reshape(len(x),2,8,2,8,384).mean((2,4)).reshape(len(x),1536)
        return ((x-self.mean)/self.scale)@self.weights+self.ymean

    def delta_loss(self,visual,xyz):
        b,t=visual.shape[:2]
        pred=self(visual.reshape(b*t,1,*visual.shape[2:])).reshape(b//2,2,t,3)
        target=xyz.reshape(b//2,2,t,3)
        return ((pred[:,0]-pred[:,1])-(target[:,0]-target[:,1])).square().mean()/(.04**2)


class FeatureCache:
    def __init__(self,root):self.root=root;self.loaded=OrderedDict()
    def scene(self,sid):
        if sid not in self.loaded:
            folder=self.root/f'scene-{sid:03d}'
            self.loaded[sid]={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ['E','proprio','initial_visual','initial_proprio','goal','actions','xyz']}
            if len(self.loaded)>64:self.loaded.popitem(last=False)
        self.loaded.move_to_end(sid)
        return self.loaded[sid]

    def batch(self,sids,pairs,h,device):
        assert h in (0,1)
        values={k:[] for k in ['visual','proprio','actions','xyz']}
        for sid,pair in zip(sids,pairs):
            z=self.scene(int(sid))
            for candidate in pair:
                v=np.concatenate([z['initial_visual'][None],z['E'][candidate]],axis=0)[h:h+4]
                p=np.concatenate([z['initial_proprio'][None],z['proprio'][candidate]],axis=0)[h:h+4]
                for key,val in [('visual',v),('proprio',p),('actions',z['actions'][candidate,h:h+4]),('xyz',z['xyz'][candidate,h:h+3])]:values[key].append(val)
        return {k:torch.from_numpy(np.stack(v)).to(device=device,dtype=torch.float32) for k,v in values.items()}


def losses(wm,head,batch,prefix=0):
    af=wm.model.encode_act(batch['actions'])
    pv,_,pp=wm.model.forward_pred(batch['visual'],af,batch['proprio'])
    teacher=wm.model.compute_loss(pv,pp,batch['visual'],batch['proprio'],shift=1)['loss']/3
    _,rollout,rv,_=wm.model.rollout(video_features=batch['visual'],pred_video_features=pv,proprio_features=batch['proprio'],pred_proprio_features=pp,action_features=af,action_noise=0.,loss_weight=1.,rollout_steps=1,rollout_stop_gradient=True,ctxt_window=3,mode='sequential',t=int(prefix))
    physical=head.delta_loss(pv[:,:-1],batch['xyz'])/3+head.delta_loss(rv[:,-1:],batch['xyz'][:,int(prefix)+1:int(prefix)+2])/2
    return teacher+rollout,physical,pv


def schedule(scene_ids,steps=2000):
    rng=np.random.default_rng(20261110)
    rows=rng.choice(np.array(scene_ids),size=(steps,8));h=rng.integers(0,2,steps);prefix=rng.integers(0,2,steps);pairs=np.empty((steps,8,2),dtype=np.int64)
    for i in range(steps):
        for j in range(8):pairs[i,j]=rng.choice(62,2,replace=False)
    return rows,pairs,h,prefix
