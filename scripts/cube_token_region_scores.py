"""Spatial cost controls on full-image contextual JEPA tokens; no re-encoding."""
import numpy as np


def patch_weights(box, image_size=224, grid=16):
    x0,y0,x1,y1=box
    if not (0<=x0<x1<=image_size and 0<=y0<y1<=image_size):raise ValueError('Invalid box')
    edges=np.linspace(0,image_size,grid+1)
    wx=np.maximum(0,np.minimum(edges[1:],x1)-np.maximum(edges[:-1],x0))
    wy=np.maximum(0,np.minimum(edges[1:],y1)-np.maximum(edges[:-1],y0))
    return wy[:,None]*wx[None,:]/(image_size/grid)**2


def region_costs(features, box, control):
    f=np.asarray(features)
    if f.shape!=(63,1,16,16,384):raise ValueError(f'Unexpected tokens: {f.shape}')
    cost=np.square(f[1:,0].astype(np.float64)-f[0,0].astype(np.float64)).sum(-1)
    w=patch_weights(box);v=patch_weights(control)
    if not np.isclose(w.sum(),v.sum()):raise ValueError('Unmatched area')
    result={'full':cost.mean((1,2))}
    for label,weights in [('goal',w),('control',v)]:
        result['keep_'+label]=(cost*weights).sum((1,2))/weights.sum()
        result['erase_'+label]=(cost*(1-weights)).sum((1,2))/(1-weights).sum()
    return result,cost
