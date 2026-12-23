import os,sys,json,csv,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from paths import guarded_write,LEWM_POLICY,DATASET
assert os.environ['CUDA_VISIBLE_DEVICES']==''
root=Path(__file__).resolve().parents[2]
g=Path(sys.argv[1]).resolve()
mode=sys.argv[2]
def path(k):
    return root/(mode+'_'+k+'.npz')
def write(k,**a):
    with guarded_write(path(k),'create').open('xb') as f: np.savez_compressed(f,**a)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text())
parents=[p for p in get(g/'parents_v8/parent_manifest_v8_scored_confirmation.json')['parents'] if p['split']=='confirmation']
assert len(parents)==20
if mode in ('mesa','soft'):
    import replay_candidate_pools as r
    import mujoco
    direct={(d['task_id'],d['episode_id']):d for d in map(json.loads,(g/'direct_bank_v2/episodes.jsonl').read_text().splitlines())}
    env=r.get_env()
    v=r.get_visual_env()
    print('renderer',mujoco.__version__,os.environ['GALLIUM_DRIVER'],v.unwrapped._model.vis.quality.offsamples)
    for p in parents:
        k=p['parent_key']
        if path(k).exists():continue
        actions=np.asarray(direct[p['task_id'],p['episode_id']]['actions'],dtype=np.float32)
        archive=np.load(g/'candidate_replay_v3/confirmation'/(k+'.npz'))
        imgs=[]
        for j in range(2):
            r.reset_and_prefix(env,p,actions)
            im,seg=r.copy_state_and_render(env,v)
            imgs.append(im)
            for name,x in [('qpos',env.unwrapped._data.qpos),('qvel',env.unwrapped._data.qvel),('target',env.unwrapped._data.mocap_pos),('state',r.state_37d(env))]:
                assert np.array_equal(x,archive['prefix_'+name]),name
        assert np.array_equal(*imgs)
        write(k,img=im,seg=seg)
        print(k,float(np.mean(im!=archive['prefix_image'])))
    sys.exit()
import score_candidate_pools as s
import torch
from scipy.stats import spearmanr
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(0)
stats=s.compute_action_stats(DATASET)
scaler=s.FixedScaler(stats['mean'],stats['std'])
dev=torch.device('cpu')
model=s.make_model(LEWM_POLICY,dev,generator=None,generator_stats={},prior=None,prior_stats={},lowdim_keys=[]).eval().lewm
xf=s.image_transform(224,torch.bfloat16)
checkpoint=h(LEWM_POLICY)
print('version',torch.__version__,checkpoint)
def encode(im):
    return model.encode({'pixels':s.transform_pixels(im.copy(),xf,torch.bfloat16)[None,None]})['emb']
@torch.inference_mode()
def score(im,goal,actions):
    e=encode(im)
    result=[]
    for start,end in [(0,300),(300,320)]:
        for j in range(start,end,16):
            a=actions[:,j:min(j+16,end)]
            info={'pixels':torch.empty(1,a.shape[1],1,1),'emb':e[:,None].expand(1,a.shape[1],-1,-1),'goal_emb':goal}
            model.rollout(info,a)
            err=info['predicted_emb'][0,:,-1].float()-goal[0,-1].float()
            result.append(torch.stack([err.square().sum(-1),err.square().bfloat16().sum(-1).float()],1))
    return torch.cat(result).numpy()
for p in parents:
    k=p['parent_key']
    if path(k).exists():continue
    rp=g/'candidate_replay_v3/confirmation'/(k+'.npz')
    pp=g/'candidate_pools_v2/confirmation'/(k+'.npz')
    receipt=get(rp.with_suffix('.json'))
    assert h(rp)==receipt['replay_sha256_after_write'] and h(pp)==receipt['pool_sha256']
    assert get(pp.with_suffix('.json'))['model_checkpoint_sha256']==checkpoint
    re=np.load(rp)
    pool=np.load(pp)
    assert np.array_equal(pool['predicted_cost'],re['predicted_cost'])
    orig=re['prefix_image']
    assert np.array_equal(orig,np.asarray(Image.open(pp.with_name(k+'_current.png'))))
    import time
    for i in range(120):
        if (root/('mesa_'+k+'.npz')).is_file():break
        time.sleep(1)
    mes=np.load(root/('mesa_'+k+'.npz'))['img']
    actions=torch.as_tensor(((pool['actions']-scaler.mean)/scaler.std).astype('float32').reshape(1,320,5,25),dtype=torch.bfloat16)
    with torch.inference_mode():
        goal=encode(re['goal_image'])
        a=score(orig,goal,actions)
        b=score(mes,goal,actions)
        if k==parents[0]['parent_key']:assert np.array_equal(a,score(orig,goal,actions))
    write(k,old=a,new=b,gpu=pool['predicted_cost'],ever=re['ever_success'],fixed=re['fixed25_success'])
    print('done',k,int(a[:,0].argmin()),int(b[:,0].argmin()))

