"""Package only original inputs needed for identical inference in the second account."""
import json,io,zipfile,hashlib
from pathlib import Path
import h5py,hdf5plugin,numpy as np
base=Path.cwd();runs=base/'runs'
out=runs/'cjepa-eval-input-transfer-001';out.mkdir(exist_ok=False)
proto=runs/'pusht-lewm-protocol-001/protocol.json';cfg=json.loads(proto.read_text())
def sha(p):
    with p.open('rb') as f:
        t=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):t.update(b)
        return t.hexdigest()
ref=next((runs/'cjepa-pusht-diagnostic-001').glob('node-*/worker-*/protocol_identity.json'))
ident=json.loads(ref.read_text())
assert sha(proto)==ident['shared_protocol_sha256']
record=dict(protocol=ident,inputs={})
with h5py.File(cfg['dataset']) as src,h5py.File(out/'input.h5','x') as dst:
    images=src['pixels'];w=dst.create_dataset('pixels',shape=images.shape,dtype=images.dtype,chunks=(1,*images.shape[1:]),compression='gzip')
    rows=sorted({s['row']+offset for s in cfg['scenes'] for offset in [0,25]})
    for row in rows:w[row]=images[row]
    dst.create_dataset('proprio',data=src['proprio'][:],compression='gzip')
    dst.create_dataset('available_pixel_rows',data=rows)
with zipfile.ZipFile(out/'bank.zip','x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    z.write(out/'input.h5','input.h5');z.write(proto,'protocol.json')
    for s in cfg['scenes']:
        sid=s['scene'];sub=f'scene-{sid:03d}'
        source,=(runs/'lewm-pusht-diagnostic-002').glob('node-*/worker-*/'+sub)
        archived,=(runs/'cjepa-pusht-diagnostic-001').glob('node-*/worker-*/'+sub)
        assert sha(source/'actions.npy')==sha(archived/'actions.npy')
        for name in ['actions.npy','replay_pixels.npz','result.json']:
            file=source/name;z.write(file,'bank/'+sub+'/'+name);record['inputs'][sub+'/'+name]=sha(file)
        with np.load(source/'features.npz') as v:
            buf=io.BytesIO();np.savez_compressed(buf,states=v['states'],goal_state=v['goal_state']);z.writestr('bank/'+sub+'/features.npz',buf.getvalue())
        with np.load(archived/'features.npz') as v:
            buf=io.BytesIO();np.savez_compressed(buf,**{k:v[k+'_cost'] for k in 'PTE'});z.writestr('reference/'+sub+'.npz',buf.getvalue())
    z.writestr('identity.json',json.dumps(record))
print('TRANSFER_READY',sha(out/'bank.zip'),(out/'bank.zip').stat().st_size,flush=True)
