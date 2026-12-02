"""Explicit namespace bridge for the pinned official C-JEPA object checkpoint.

The published checkpoint predates its repository's custom_models -> src move.
Vendor code is not modified; restricted PyTorch loading remains enabled.
"""
import importlib
import hashlib
import json
from pathlib import Path
import pickletools
import pickle
import types
import subprocess
import importlib.metadata
import sys
import zipfile


CHECKPOINT_SHA = '8991f56c5cb8d9844287308917cdc56409e03d2826ffbbd09071922971562294'


def planning_info(images, proprio, actions, scene_id, step):
    """Native B,N,T input contract; images/proprio contain start and goal."""
    import torch
    n=len(actions)
    return {'pixels':images[:1,None,None].expand(1,n,1,-1,-1,-1).clone(),
            'goal':images[1:,None,None].expand(1,n,1,-1,-1,-1).clone(),
            'proprio':proprio[:1,None,None].expand(1,n,1,-1).clone(),
            'goal_proprio':proprio[1:,None,None].expand(1,n,1,-1).clone(),
            'action':actions[:,:1][None].clone(),
            'id':torch.full((1,n,1),scene_id,dtype=torch.long),
            'step_idx':torch.full((1,n,1),step,dtype=torch.long)}


def load_cjepa(root, save, *, published_checkpoint=None, weights=None, weights_sha256=None, repo=None):
    import torch
    checkpoint=published_checkpoint or root/'checkpoints/cjepa/pusht_videosaur_1_epoch_30_object.ckpt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==CHECKPOINT_SHA
    repo=repo or root/'repos/cjepa'
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    assert commit=='412337d0210bf98cee2ca90c3586ab2ea7ca519e'
    sys.path.insert(0,str(repo))
    maps={
        'custom_models.cjepa_predictor':'src.cjepa_predictor',
        'custom_models.dinowm_causal_AP_node':'src.world_models.dinowm_causal_AP_node',
        # The published project retains this Conv1d embedder in its own model file.
        'stable_worldmodel.wm.dinowm':'src.world_models.dinowm_causal_AP_node',
    }
    with zipfile.ZipFile(checkpoint) as z:
        raw=z.read(next(n for n in z.namelist() if n.endswith('/data.pkl')))
    globals_=sorted(set(arg for op,arg,pos in pickletools.genops(raw) if op.name=='GLOBAL'))
    save('pickle_globals.json',globals_)
    safe=[];resolved={}
    for entry in globals_:
        module,name=entry.split(' ',1)
        if module=='stable_worldmodel.wm.dinowm':assert name=='Embedder'
        target=maps.get(module,module)
        if module.startswith('videosaur.videosaur.'):
            target='src.third_party.'+module
        if module=='__builtin__':
            target='builtins';name={'long':'int'}.get(name,name)
        allowed=(module in maps or module in ['__builtin__','collections','typing'] or
                 module.startswith(('torch.','torchvision.','transformers.','omegaconf.','lightning.','stable_pretraining.','stable_worldmodel.wm.','videosaur.videosaur.modules.')) or module=='torch')
        assert allowed,('Unexpected checkpoint namespace',entry)
        obj=getattr(importlib.import_module(target),name)
        resolved[tuple(entry.split(' ',1))]=obj
        safe.append((obj,entry.replace(' ','.')))
        if module=='__builtin__':
            safe.append((obj,'builtins.'+name));resolved[('builtins',name)]=obj
    mode='torch_weights_only'
    try:
        with torch.serialization.safe_globals(safe):
            container=torch.load(checkpoint,map_location='cpu',weights_only=True)
    except pickle.UnpicklingError as error:
        # New PyTorch rejects SETITEM on even explicitly allowlisted defaultdict
        # training metadata. Retain that metadata through an exact global map;
        # never fall back to unrestricted Python class resolution.
        if "got <class 'collections.defaultdict'>" not in str(error):raise
        class GlobalWhitelistUnpickler(pickle.Unpickler):
            def find_class(self,module,name):
                if (module,name) not in resolved:
                    raise pickle.UnpicklingError(f'Non-allowlisted global: {module}.{name}')
                return resolved[module,name]
        bridge=types.ModuleType('cjepa_explicit_global_whitelist')
        bridge.Unpickler=GlobalWhitelistUnpickler
        bridge.load=lambda stream,**kw:GlobalWhitelistUnpickler(stream,**kw).load()
        bridge.loads=lambda data,**kw:GlobalWhitelistUnpickler(__import__('io').BytesIO(data),**kw).load()
        mode='legacy_defaultdict_with_explicit_global_whitelist'
        container=torch.load(checkpoint,map_location='cpu',weights_only=False,pickle_module=bridge)
    model=container.model
    assert type(model).__name__=='CausalWM_AP',type(model)
    assert isinstance(model,torch.nn.Module),type(model)
    # Serialized Transformer objects carry version-specific config attributes.
    # Reconstruct DINOv2 from its complete config/state, with a strict key match,
    # instead of patching missing runtime attributes one by one.
    from transformers import Dinov2Config,Dinov2Model
    rebuilt=[]
    for parent in list(model.modules()):
        for name,child in list(parent.named_children()):
            if type(child).__name__!='Dinov2Model':continue
            values=child.config.to_dict()
            # Newer configs store a `dtype` object; 4.40 understands torch_dtype.
            values.pop('dtype',None)
            values['torch_dtype']='float32'
            values=json.loads(json.dumps(values,default=str))
            values['output_attentions']=vars(child.config).get('_output_attentions',False)
            config=Dinov2Config.from_dict(values)
            config._attn_implementation_internal='eager'
            fresh=Dinov2Model(config)
            original=child.state_dict();match=fresh.load_state_dict(original,strict=True)
            for key,value in fresh.state_dict().items():
                torch.testing.assert_close(value,original[key],rtol=0,atol=0)
            import os
            if os.getenv('CJEPA_ARCHIVE_POSITION')=='1':
                from cjepa_legacy_position import interpolate_pos_encoding
                fresh.embeddings.config=config
                fresh.embeddings.interpolate_pos_encoding=types.MethodType(interpolate_pos_encoding,fresh.embeddings)
            parent._modules[name]=fresh
            rebuilt.append(dict(child=name,keys=len(original),missing=match.missing_keys,unexpected=match.unexpected_keys,
                                attention='CPU eager attention; exact state tensors retained',config=json.loads(json.dumps(config.to_dict(),default=str))))
    assert len(rebuilt)==1,('Expected one frozen DINOv2 backbone',len(rebuilt))
    save('backbone_reconstruction.json',rebuilt)
    if weights is not None:
        actual_hash=hashlib.sha256(weights.read_bytes()).hexdigest()
        if actual_hash!=weights_sha256:raise ValueError('Retrained weights hash mismatch')
        state=torch.load(weights,map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
        for name,tensor in model.state_dict().items():
            torch.testing.assert_close(tensor,state[name],atol=0,rtol=0)
        save('retrained-weights.json',dict(sha256=actual_hash,tensors=len(state),file=str(weights)))
    model.eval().requires_grad_(False)
    model.device='cpu'
    # Verify the migrated embedder's complete inference operation directly.
    with torch.inference_mode():
        for encoder in [model.action_encoder,model.proprio_encoder]:
            x=torch.zeros(2,3,encoder.patch_embed.in_channels)
            expected=torch.nn.functional.conv1d(x.transpose(1,2),encoder.patch_embed.weight,
                encoder.patch_embed.bias,stride=encoder.patch_embed.stride).transpose(1,2)
            torch.testing.assert_close(encoder(x),expected,rtol=0,atol=0)
    versions={}
    for package in ['torch','torchvision','transformers','stable-pretraining','stable-worldmodel']:
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            module=importlib.import_module(package.replace('-','_'))
            where=Path(module.__file__).resolve().parent
            versions[package]='git:'+subprocess.check_output(['git','-C',str(where),'rev-parse','HEAD'],text=True).strip()
    save('model_contract.json',dict(checkpoint_sha256=CHECKPOINT_SHA,
        container_type=type(container).__module__+'.'+type(container).__name__,unwrap='container.model',
        source_commit=commit,source_status=subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True),
        namespace_map=maps,
        versions=versions,
        type=type(model).__module__+'.'+type(model).__name__,
        modules={k:type(v).__module__+'.'+type(v).__name__ for k,v in model.named_children()},
        scalar_attributes={k:v for k,v in vars(model).items() if isinstance(v,(int,float,str,bool))},
        parameters=sum(p.numel() for p in model.parameters()),restricted_load=True,load_mode=mode))
    return model


if __name__=='__main__':
    import argparse,os,traceback
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        model=load_cjepa(a.root,lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2)))
        print((a.output/'model_contract.json').read_text(),flush=True)
    except Exception:
        (a.output/'failure.txt').write_text(traceback.format_exc());raise
