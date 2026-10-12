"""Fetch pinned public model/data assets and verify every LFS checksum."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__)
    for n in ['root','metadata','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import requests
    records=[]
    def download(meta,name,target,kind='model'):
        item=next(x for x in meta['siblings'] if x['rfilename']==name)
        sha=item.get('lfs',{}).get('sha256');prefix='datasets/' if kind=='dataset' else ''
        url=f'https://huggingface.co/{prefix}{meta["id"]}/resolve/{meta["sha"]}/{name}'
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha:assert digest(target)==sha,('Existing asset mismatch',str(target))
            else:
                data=target.read_bytes();assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==item['blobId']
        else:
            part=a.output/(target.name+'.partial')
            with requests.get(url,stream=True,timeout=90) as r:
                r.raise_for_status()
                with part.open('xb') as f:
                    for chunk in r.iter_content(4*1024*1024):f.write(chunk)
            assert part.stat().st_size==item['size']
            if sha:assert digest(part)==sha
            else:
                data=part.read_bytes();assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==item['blobId']
            shutil.move(str(part),str(target))
        records.append({'source':url,'file':str(target),'bytes':target.stat().st_size,'sha256':digest(target)})
        (a.output/'verified.json').write_text(json.dumps(records,indent=2));print('VERIFIED',target,flush=True)
    for task in ['pusht','tworooms']:
        m=json.loads((a.metadata/f'lewm-{task}-models.json').read_text())
        for name in ['weights.pt','config.json']:download(m,name,a.root/f'checkpoints/lewm/hf_{task}'/name)
    m=json.loads((a.metadata/'lewm-tworooms-datasets.json').read_text());archive=a.root/'data/lewm/tworoom.tar.zst'
    download(m,'tworoom.tar.zst',archive,'dataset')
    target=a.root/'data/lewm/tworoom.h5'
    if not target.exists():
        process=subprocess.Popen(['unzstd','-c',str(archive)],stdout=subprocess.PIPE)
        members=[];payloads=[]
        with tarfile.open(fileobj=process.stdout,mode='r|') as tf:
            for entry in tf:
                members.append({'name':entry.name,'bytes':entry.size})
                if entry.isfile() and entry.name.endswith('.h5'):
                    payload=a.output/f'payload-{len(payloads)}.h5'
                    with tf.extractfile(entry) as src,payload.open('xb') as dst:shutil.copyfileobj(src,dst,4*1024*1024)
                    assert payload.stat().st_size==entry.size;payloads.append(payload)
        assert process.wait()==0
        (a.output/'archive_members.json').write_text(json.dumps(members,indent=2))
        assert len(payloads)==1,'Expected one dataset; inspect archive before mapping'
        shutil.move(str(payloads[0]),str(target))
        assert target.exists()
    m=json.loads((a.metadata/'cjepa-hf-metadata.json').read_text())
    for name in ['pusht_videosaur_model.ckpt','cjepa-ckpts/pusht_videosaur_1_epoch_30_object.ckpt']:
        download(m,name,a.root/'checkpoints/cjepa'/Path(name).name)
    rev=json.loads((a.metadata/'cjepa-source.json').read_text())['commit'];repo=a.root/'repos/cjepa'
    if not repo.exists():
        subprocess.run(['git','clone','--filter=blob:none','https://github.com/galilai-group/cjepa.git',str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'checkout',rev],check=True)
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==rev
    (a.output/'result.json').write_text(json.dumps({'completed':True,'assets':len(records),'cjepa_commit':rev},indent=2))


if __name__=='__main__':main()
