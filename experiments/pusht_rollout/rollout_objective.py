import torch
def objective(model,batch,mode,sigma):
    info=model.encode(batch)
    emb,act=info['emb'],info['act_emb']
    ctx=emb[:,:3]
    if mode in ('teacher','noise'):
        if mode=='noise':ctx=ctx+sigma*torch.randn_like(ctx)
        pred=model.predict(ctx,act[:,:3])
        loss=(pred-emb[:,1:4]).square().mean()
        return loss,emb,[loss]
    assert mode=='rollout' and emb.shape[1]==8
    losses=[]
    for h in range(5):
        pred=model.predict(ctx,act[:,h:h+3])[:,-1:]
        losses.append((pred-emb[:,3+h:4+h]).square().mean())
        ctx=torch.cat((ctx[:,1:],pred),dim=1)
    return torch.stack(losses).mean(),emb,losses
