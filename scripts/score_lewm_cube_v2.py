"""Recompute LeWM P/T/E on v2 images using the existing verified forecaster."""
import argparse,json,os,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from cube_v2_bank import load_scene
from replay_cube_v2 import completed_stage,sha
from probe_cube_teacher_forcing import forecast


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ('root','bank','v2-bank','dataset','selection','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--batch',type=int,default=16)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import torch,hdf5plugin,h5py
    from torchvision.transforms import v2
    from cube_model_adapter import load_cube_model
    torch.set_num_threads(4);torch.manual_seed(42)
    save=lambda name,obj:(a.output/name).write_text(json.dumps(obj,indent=2))
    model,cfg=load_cube_model(a.root,save)
    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True),
        v2.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),v2.Resize(224)])
    def encode(x):
        return torch.cat([model.encode({'pixels':transform(torch.from_numpy(x[i:i+a.batch].copy()).permute(0,3,1,2))[:,None]})['emb'][:,-1]
                          for i in range(0,len(x),a.batch)])
    ids=json.loads(a.selection.read_text())['all_scene_ids'][a.shard::a.shards]
    assert (a.v2_bank/'protocol.json').exists(), 'v2 replay protocol must be frozen before scoring'
    save('protocol_identity.json',dict(protocol_sha256=sha(a.selection),scores='PTE',model='LeWM official',
        v2_protocol_sha256=sha(a.v2_bank/'protocol.json'),v2_bank=str(a.v2_bank),scene_ids=ids,
        script_sha256=sha(__file__),forecast_sha256=sha(Path(__file__).with_name('probe_cube_teacher_forcing.py'))))
    with h5py.File(a.dataset,'r',swmr=True) as f,torch.inference_mode():
        for sid in ids:
            start=time.monotonic();capture=completed_stage(a.bank/f'scene-{sid:03d}','capture')
            bc=json.loads((capture/'config.json').read_text());s=bc['scenes'][0];row=s['row']
            frames,props,success=load_scene(a.v2_bank,sid,capture)
            initial=encode(f['pixels'][row][None]).expand(62,-1).clone()
            goal=encode(f['pixels'][row+25][None])
            actual=encode(frames.reshape(-1,224,224,3)).reshape(62,5,-1)
            bank=np.load(capture/'candidate_actions.npy',allow_pickle=False)[0,:62]
            norm=(bank-np.asarray(bc['scaler']['mean']))/np.asarray(bc['scaler']['scale'])
            actions=torch.from_numpy(norm.reshape(62,5,25)).float()
            predicted={}
            for key,teacher in [('P',False),('T',True)]:
                predicted[key]=torch.cat([forecast(model,initial[i:i+a.batch],actual[i:i+a.batch],actions[i:i+a.batch],cfg['predictor']['num_frames'],teacher)
                                         for i in range(0,62,a.batch)])
            torch.testing.assert_close(predicted['P'][:,0],predicted['T'][:,0],atol=0,rtol=0)
            score={k:((v-goal)**2).sum(-1).numpy() for k,v in dict(predicted,E=actual).items()}
            # P must reproduce the native cost on unchanged initial inputs and
            # candidate actions; physics v2 cannot alter this free prediction.
            if 'captured_costs' in bc:
                np.testing.assert_allclose(score['P'][:,-1],np.asarray(bc['captured_costs']).reshape(-1)[:62],rtol=2e-4,atol=.003)
            errors={k+'_mse':((v-actual)**2).mean(-1).numpy() for k,v in predicted.items()}
            dest=a.output/f'scene-{sid:03d}';dest.mkdir()
            np.savez_compressed(dest/'scores.npz',**score,**errors,success=success)
            selected={k:int(v[:,-1].argmin()) for k,v in score.items()}
            all_features=dict(predicted,E=actual)
            np.savez_compressed(dest/'selected_features.npz',goal=goal[0].numpy(),
                **{k:all_features[k][index,-1].numpy() for k,index in selected.items()})
            result=dict(completed=True,scene=sid,row=row,original_episode=s['episode'],coverage=bool(success.any()),
                selected=selected,selected_success={k:bool(success[v]) for k,v in selected.items()},
                candidates=bc['candidates'][:62],action_sha256=sha(capture/'candidate_actions.npy'),first_step_P_T_equal=True,
                seconds=time.monotonic()-start)
            (dest/'result.json').write_text(json.dumps(result,indent=2));print('COMPLETE',sid,flush=True)
    save('result.json',dict(completed=True,scenes=len(ids)))


if __name__=='__main__':main()
