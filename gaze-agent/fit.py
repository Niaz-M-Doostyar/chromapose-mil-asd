"""Participant-disjoint prediction of human session summaries. Run after prepare.py."""
import time
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from geometry import matched,project

def weights(ids):
    _,inv,c=np.unique(ids,return_inverse=True,return_counts=True)
    return 1/c[inv]

def scale(x,tr):
    axes=tuple(range(x.ndim-1))
    return np.clip((x-x[tr].mean(axes))/np.maximum(x[tr].std(axes),1e-5),-6,6).astype(np.float32)

class Network(nn.Module):
    def __init__(self,dim,temporal):
        super().__init__()
        self.temporal=temporal
        if temporal:
            self.token=nn.Linear(128,32)
            self.position=nn.Parameter(torch.randn(1,32,32)*.03)
            self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,.15,'gelu',batch_first=True,norm_first=True),2,enable_nested_tensor=False)
            self.pool=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,1))
            self.map=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,16),nn.GELU(),nn.Dropout(.20))
        self.head=nn.Sequential(nn.Linear(dim+(16 if temporal else 0),48),nn.GELU(),nn.Dropout(.15),nn.Linear(48,24),nn.GELU(),nn.Linear(24,3))
    def forward(self,x,s,offset):
        if self.temporal:
            t=self.encoder(self.token(s)+self.position)
            z=self.map((self.pool(t).softmax(1)*t).sum(1))
            x=torch.cat((x,z),dim=-1)
        return torch.softmax(self.head(x)+offset,-1)[:,:2]

def train(features,video,prior,y,ids,tr,te,pairs,lamb,seed,epochs=22):
    torch.manual_seed(seed)
    net=Network(features.shape[1],video is not None)
    optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,epochs,eta_min=.0003)
    x=torch.tensor(features)
    s=None if video is None else torch.tensor(video)
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
    off=tensor(np.log(prior))
    yy=tensor(y)
    subjects=np.unique(ids[tr])
    pos={k:np.where(ids==k)[0] for k in subjects}
    pp=pairs[np.isin(pairs[:,0],tr)]
    assert np.isin(pp[:,1],tr).all()
    frac=len(np.unique(ids[pp[:,0]]))/len(subjects)
    rng=np.random.default_rng(seed)
    for epoch in range(epochs):
        net.train()
        for group in np.array_split(rng.permutation(subjects),int(np.ceil(len(subjects)/24))):
            ix=np.concatenate([pos[k] for k in group])
            optim.zero_grad(set_to_none=True)
            pred=net(x[ix],None if s is None else s[ix],off[ix])
            err=pred-yy[ix]
            obj=(err.square().sum(1)*tensor(weights(ids[ix]))).sum()/len(group)
            if lamb:
                lookup=np.full(len(y),-1);lookup[ix]=np.arange(len(ix))
                a=lookup[pp];a=a[a[:,0]>=0]
                if len(a):
                    dif=err[a[:,1]]-err[a[:,0]]
                    obj=obj+lamb*(dif.square().sum(1)*tensor(weights(ids[ix[a[:,0]]]))).sum()/(frac*len(group))
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optim.step()
        sched.step()
    net.eval()
    with torch.no_grad():return net(x[te],None if s is None else s[te],off[te]).numpy().astype(float)

def fit(d,video,tr,te,k):
    ids=d['ids']; y=d['y'];raw=d['x']
    assert not set(ids[tr])&set(ids[te])
    w=weights(ids[tr]);w/=w.mean()
    context=np.c_[d['age'][:,None]==[6,9,12,18,24,36],d['role'][:,None]==['Parent','Examiner','Parent1','Parent2']].astype(float)
    tab=np.c_[context,d['m'][:,:8]]
    pred={'Mean':np.tile(np.average(y[tr],axis=0,weights=w),(len(te),1))}
    for name,b,a in [('Context',context,10),('Gaze',raw,10),('Ridge',tab,10),('Pooled',np.c_[context,video['pool']],1500),('FusionRidge',np.c_[tab,video['pool']],1500)]:
        features=scale(b,tr).astype(float)
        pred[name]=project(Ridge(alpha=a).fit(features[tr],y[tr],sample_weight=w).predict(features[te]))
    pred['Trees']=ExtraTreesRegressor(n_estimators=180,min_samples_leaf=5,max_features=1.,random_state=1267,n_jobs=1).fit(tab[tr],y[tr],sample_weight=w).predict(tab[te])
    seq=scale(video['x'],tr)
    pairs=matched(d)
    prior=np.c_[raw+.025,np.maximum(1-raw.sum(1),0)+.08]
    base=np.tile([.25,.6,.15],(len(y),1))
    for name,x,s,off,lamb in [('MLP',tab,None,prior,0),('MLPchange',tab,None,prior,1),('Video',context,seq,base,0),('Fusion',tab,seq,prior,0),('FusionChange',tab,seq,prior,1)]:
        feats=scale(x,tr)
        t=time.time()
        runs=[]
        for seed in (516,902):
            res=train(feats,s,off,y,ids,tr,te,pairs,lamb,seed)
            runs.append(res)
            pred[name+'_'+str(seed)]=res
        pred[name]=np.mean(runs,axis=0)
        print(k,name,round(time.time()-t,1),flush=True)
    return pred

def run():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    d=dict(np.load('private/base.npz'))
    v=dict(np.load('private/sequence.npz'))
    assert np.all(v['length']>0)
    res={}
    for k,mask in enumerate([d['fold']==k for k in range(5)]+[d['held']]):
        tr=np.flatnonzero(~mask);te=np.flatnonzero(mask)
        with threadpool_limits(limits=1,user_api='blas'):pred=fit(d,v,tr,te,k)
        for name,z in pred.items():
            assert np.isfinite(z).all() and z.min()>=-1e-8 and z.sum(-1).max()<=1.000001
            if k<5:res.setdefault(name,np.full_like(d['y'],np.nan))[te]=z
        if k==4:
            assert all(np.isfinite(t).all() for t in res.values())
            np.savez('private/cv.npz',**res)
        if k==5:np.savez('private/held.npz',**{name:z for name,z in pred.items()})
if __name__=='__main__':run()
