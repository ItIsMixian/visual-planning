"""CPU-only adapter to the user's pinned JEPA-WMs vanilla inference wrapper.

No source/vendor changes. A 25-step raw action sequence becomes five ordered
5-action blocks. Initial history is one frame, then grows to the native limit3.
Goal cost follows this checkpoint's existing visual-only StableWM adapter.
"""
import os,sys,json,hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


class JepaAdapter:
    def __init__(self,source,weights,training_data,checkpoint='jepa-latest.pth.tar',threads=4):
        import torch,yaml
        torch.set_num_threads(threads);torch.manual_seed(42)
        sys.path.insert(0,str(Path(source).resolve()))
        from app.vjepa_wm.modelcustom.stablewm_pointmaze_cost import build_stablewm_pointmaze_cost
        self.torch=torch;self.cfg=yaml.safe_load((Path(weights)/'params-pretrain.yaml').read_text())
        custom=self.cfg['data']['custom'];assert custom['frameskip']==5 and custom['num_hist']==3
        assert self.cfg['model']['visual_encoder']['enc_version']=='dinov2_vits14'
        self.native=build_stablewm_pointmaze_cost(checkpoint_dir=weights,checkpoint=checkpoint,
            training_config=self.cfg,source_h5=training_data,arm='vanilla_stepmatched',owner='vanilla',
            candidate_chunk_size=4,device='cpu',strict_checkpoint=True)
        self.wm=self.native.model;self.wm.eval().requires_grad_(False)
        self.provenance=dict(checkpoint_sha256=file_sha(Path(weights)/checkpoint),
            config_sha256=file_sha(Path(weights)/'params-pretrain.yaml'),training_data=str(training_data),
            frameskip=5,history_limit=3,initial_history=1,goal_cost='visual squared L2 sum, native checkpoint adapter',
            note='P predicts visual and proprio history; T supplies both real histories; E scores actual visual features')

    def encode(self,pixels,proprio=None):
        t=self.torch
        from tensordict import TensorDict
        x=t.as_tensor(pixels).permute(0,3,1,2)[:,None]
        with t.inference_mode():
            if proprio is None:return self.wm.encode(x)[:,0]
            z=self.wm.encode(TensorDict({'visual':x,'proprio':t.as_tensor(proprio,dtype=t.float32)[:,None]}))
            return z['visual'][:,0],z['proprio'][:,0]

    def score(self,initial_pixels,initial_proprio,goal_pixels,future_pixels,future_proprio,raw_actions,native_check=False):
        import numpy as np
        from tensordict import TensorDict
        t=self.torch;n=len(raw_actions)
        assert raw_actions.shape[1]==25 and future_pixels.shape[:2]==(n,5)
        with t.inference_mode():
            iv,ip=self.encode(initial_pixels[None],initial_proprio[None]);goal=self.encode(goal_pixels[None])
            if future_proprio is None:
                ev=self.encode(future_pixels.reshape(-1,*future_pixels.shape[2:]));ep=None
            else:
                ev,ep=self.encode(future_pixels.reshape(-1,*future_pixels.shape[2:]),future_proprio.reshape(-1,future_proprio.shape[-1]))
                ep=ep.reshape(n,5,*ep.shape[1:])
            ev=ev.reshape(n,5,*ev.shape[1:])
            actions=self.wm.preprocessor.normalize_actions(t.as_tensor(raw_actions,dtype=t.float32)).reshape(n,5,-1)
            context=TensorDict({'visual':iv[:,None].expand(n,1,*iv.shape[1:]),'proprio':ip[:,None].expand(n,1,*ip.shape[1:])})
            p=self.wm.unroll(context,actions.transpose(0,1))['visual'][1:].transpose(0,1)
            af=self.wm.model.encode_act(actions);teachers=[]
            for h in range(5) if ep is not None else []:
                lo=max(0,h+1-3)
                v=t.cat([context['visual'],ev[:,:h]],dim=1)[:,lo:h+1]
                q=t.cat([context['proprio'],ep[:,:h]],dim=1)[:,lo:h+1]
                prediction,_,_=self.wm.model.forward_pred(v,af[:,lo:h+1],q)
                teachers.append(prediction[:,-1])
            features={'P':p,'E':ev}
            if teachers:
                teacher=t.stack(teachers,dim=1)
                t.testing.assert_close(p[:,0],teacher[:,0],rtol=0,atol=0)
                features['T']=teacher
            scores={k:(v-goal[:,None]).float().square().flatten(2).sum(2).numpy() for k,v in features.items()}
            assert all(np.isfinite(v).all() for v in scores.values())
            if native_check:
                x=t.as_tensor(initial_pixels).permute(2,0,1)[None,None]
                g=t.as_tensor(goal_pixels).permute(2,0,1)[None,None]
                prop=t.as_tensor(initial_proprio,dtype=t.float32)[None,None]
                info={'pixels':x[:,None].expand(1,n,*x.shape[1:]),'goal':g[:,None].expand(1,n,*g.shape[1:]),
                      'proprio':prop[:,None].expand(1,n,*prop.shape[1:])}
                native=self.native.get_cost(info,actions[None]).numpy()[0]
                np.testing.assert_allclose(scores['P'][:,-1],native,rtol=2e-5,atol=2e-3)
            errors={k:((v-ev).float().square().flatten(2).mean(2)).numpy() for k,v in features.items() if k!='E'}
            witness={'goal':goal[0].numpy()}
            for k,v in features.items():
                i=int(scores[k][:,-1].argmin());witness[k]=v[i,-1].numpy();witness[k+'_index']=i
            return scores,errors,witness
