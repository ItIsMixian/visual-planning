"""Export only the three outcome switches, as a lossless six-column RGB mosaic."""
from pathlib import Path
import numpy as np,sys,json,hashlib,io,base64
from PIL import Image
z,g=map(Path,sys.argv[1:3])
cases=[('t01_ep031',164,13),('t02_ep061',220,54),('t02_ep064',135,149)]
summary=json.loads((z/'matched_summary.json').read_text())
assert {s['k'] for s in summary if sum(s['cpu']['ever'][2:]+s['cpu']['fixed'][2:])}=={c[0] for c in cases}
images=[]
for k,a,b in cases:
    data=np.load(g/'candidate_replay_v3/confirmation'/(k+'.npz'))
    scores=np.load(z/('pair_'+k+'.npz'))
    assert a==scores['old'][:,0].argmin() and b==scores['new'][:,0].argmin()
    u=data['prefix_image']
    v=np.load(z/('mesa_'+k+'.npz'))['img']
    err=np.abs(u.astype(int)-v).max(2)
    assert err.max()<=31
    heat=np.interp(err,[0,1,4,16,31],[0,0.17,0.42,0.75,1])
    colors=np.array([[12,23,48],[90,49,115],[204,69,75],[255,171,64],[255,253,191]])
    diff=np.stack([np.interp(heat,[0,0.17,0.42,0.75,1],c) for c in colors.T],axis=-1).round().astype(np.uint8)
    for i in [a,b]:
        assert data['completed_fixed25'][i]
        assert data['fixed25_success'][i]==scores['fixed'][i]
    images.append(np.concatenate([u,v,diff,data['goal_image'],data['endpoint_pixels'][a],data['endpoint_pixels'][b]],axis=1))
    print('FIGMETRIC',k,a,b,'rank_before_after',*[int(1+np.sum(scores[arm][:,0]<scores[arm][j,0])) for arm,j in [('old',b),('new',a)]], 'success',int(scores['fixed'][a]),int(scores['fixed'][b]),'max',err.max())
im=np.concatenate(images)
assert im.shape==(192,384,3)
out=io.BytesIO()
Image.fromarray(im).save(out,format='PNG')
print('BILLIMAGESTART',hashlib.sha256(out.getvalue()).hexdigest())
print(base64.encodebytes(out.getvalue()).decode().replace(chr(10),''),flush=True)
print('BILLIMAGEEND')

