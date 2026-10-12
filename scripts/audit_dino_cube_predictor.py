"""CPU qualification of the pinned third-party Cube predictor, no encoder eval."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(4);torch.manual_seed(42)
    sys.path.insert(0,str(a.source.resolve()))
    from models.vit import ViTPredictor, Transformer, Attention, FeedForward
    from models.proprio import ProprioceptiveEmbedding
    url='https://huggingface.co/fafraob/point-cloud-ogb-cube/resolve/ebf42b0905f83634a5bfa5f721fca7b8c70f355a/dino-wm/checkpoints/model_latest.pth'
    path=a.output/'model_latest.pth'
    with urllib.request.urlopen(url,timeout=90) as response,path.open('xb') as f:
        while chunk:=response.read(1024*1024):f.write(chunk)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='f1c103a876becd0041bbecc41503260fc9ab4d34ec8877f30d5014cf3e63e325'
    # Restricted load: only reviewed predictor types and standard nn layers.
    allowed=[set,ViTPredictor,Transformer,Attention,FeedForward,ProprioceptiveEmbedding,
             torch.nn.GELU,torch.nn.Softmax,torch.nn.ModuleList,torch.nn.Sequential,
             torch.nn.Conv1d,torch.nn.Dropout,torch.nn.Linear,torch.nn.LayerNorm]
    with torch.serialization.safe_globals(allowed):
        payload=torch.load(path,map_location='cpu',weights_only=True)
    model=payload['predictor'].eval().requires_grad_(False)
    action=payload['action_encoder'].eval().requires_grad_(False)
    prop=payload['proprio_encoder'].eval().requires_grad_(False)
    assert action.in_chans==25 and prop.in_chans==1
    assert tuple(model.pos_embedding.shape)==(1,588,404)
    tests=[]
    with torch.inference_mode():
        for history in [1,2,3]:
            x=torch.randn(1,history*196,404)
            start=time.monotonic();out=model(x)
            assert out.shape==x.shape and torch.isfinite(out).all()
            tests.append(dict(history=history,shape=list(out.shape),seconds=time.monotonic()-start))
        assert action(torch.zeros(1,5,25)).shape==(1,5,10)
        assert prop(torch.zeros(1,5,1)).shape==(1,5,10)
    result=dict(passed=True,scope='Predictor loading and tensor contract only; encoder/preprocessing and planning not yet qualified',
        keys=list(payload),epoch=payload.get('epoch'),sha256=sha,url=url,torch=torch.__version__,
        predictor_shape=list(model.pos_embedding.shape),tests=tests,
        source_hashes={n:hashlib.sha256((a.source/'models'/n).read_bytes()).hexdigest() for n in ['vit.py','proprio.py']},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
