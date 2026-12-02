import argparse,json,sys,hashlib
from pathlib import Path
import h5py,numpy as np,torch
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2
from cjepa_model_adapter import load_cjepa,planning_info
ap=argparse.ArgumentParser()
for k in ['root','inputs','repo','published','output']:ap.add_argument('--'+k,type=Path,required=True)
a=ap.parse_args();a.output.mkdir(exist_ok=False);torch.set_num_threads(4);torch.manual_seed(42)
def save(n,r):(a.output/n).write_text(json.dumps(r,indent=2,default=str))
m=load_cjepa(a.root,save,repo=a.repo,published_checkpoint=a.published)
s=json.loads((a.inputs/'protocol.json').read_text()); row=s['scenes'][0]['row']
raw=np.load(a.inputs/'bank/scene-000/actions.npy')
act=torch.from_numpy(((raw-np.array(s['action_mean']))/np.array(s['action_scale'])).reshape(62,5,10)).float()
with h5py.File(a.inputs/'input.h5') as f:
 pix=np.stack([f['pixels'][row],f['pixels'][row+25]]);sc=StandardScaler().fit(f['proprio'][:])
 pp=torch.from_numpy(sc.transform(np.stack([f['proprio'][row],f['proprio'][row+25]]))).float()
tr=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225]),v2.Resize(196),v2.CenterCrop(196)])
img=tr(torch.from_numpy(pix).permute(0,3,1,2))
vals={'raw':pix,'pixels':img.numpy(),'proprio':pp.numpy(),'actions':act.numpy()}
def hook(name,field=None):
 def capture(module,args,out):
    x=out if field is None else out[field]
    if name not in vals:vals[name]=x.detach().cpu().numpy().copy()
 return capture
backbone=next(module for module in m.modules() if type(module).__name__=='Dinov2Model')
backbone.embeddings.patch_embeddings.register_forward_hook(hook('patch_projection'))
backbone.embeddings.register_forward_hook(hook('tokens_plus_position'))
m.encoder.register_forward_hook(hook('encoder','features'))
m.initializer.register_forward_hook(hook('slot_seed'))
m.slot_attention.register_forward_hook(hook('slots','state'))
with torch.inference_mode():
 torch.manual_seed(42);data=planning_info(img,pp,act,0,row);cost=m.get_cost(data,act[None])
 vals.update(goal=data['pixels_goal_embed'][0,0,0].numpy(),step1=data['predicted_embedding'][0,:,1,:-1].numpy(),cost=cost.numpy().reshape(-1))
ref=np.load(a.inputs/'reference/scene-000.npz')['P'][:,-1]
save('result.json',{'native_max_abs':float(abs(vals['cost']-ref).max()),'matches':bool(np.allclose(vals['cost'],ref,rtol=2e-4,atol=2e-4))})
np.savez_compressed(a.output/'probe.npz',**vals)
print((a.output/'result.json').read_text())
