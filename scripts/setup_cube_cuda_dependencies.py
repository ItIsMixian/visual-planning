"""Add project dependencies beside the shared CUDA image without replacing its Torch."""
import argparse
import importlib.metadata as md
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    import torch
    assert torch.version.cuda is not None,'Run inside the official shared CUDA PyTorch container'
    assert not a.output.exists();subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(a.output)],check=True)
    constraints=a.output/'preserve-shared.txt';constraints.write_text('\n'.join(n+'=='+md.version(n) for n in ['torch','torchvision','numpy','scipy'])+'\n')
    python=a.output/'bin/python'
    subprocess.run([str(python),'-m','pip','install','--constraint',str(constraints),'h5py','hdf5plugin','tensordict','timm','einops','decord','pandas','lpips'],check=True)
    with (a.output/'packages.txt').open('w') as f:subprocess.run([str(python),'-m','pip','freeze'],stdout=f,check=True)
    subprocess.run([str(python),'-c','import torch,h5py,hdf5plugin,tensordict,timm,einops,decord,pandas,lpips;print(torch.__version__,torch.version.cuda)'],check=True)
    (a.output/'setup.json').write_text(json.dumps({'completed':True,'shared_torch':torch.__version__,'shared_cuda':torch.version.cuda,'python':sys.version},indent=2))


if __name__=='__main__':main()
