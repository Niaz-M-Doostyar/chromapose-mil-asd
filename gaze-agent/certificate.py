"""A simultaneous guarantee against all feasible references for two-coordinate trajectories."""
import numpy as np
from geometry import excess,matched,project,loss,delta,common
EPS=1e-10

def certificate(a):
    s=a.sum(-1)
    high=s>1+EPS
    e=np.where(high,s-1,0)
    h=e.max(-1)
    low=np.where(high,e,np.inf).min(-1)
    c=np.where(high,0,s).max(-1)
    ok=(h==0)|(h<=2*(low-c)+EPS)
    # Equal reductions at all excessive visits when the guarantee exists.
    # Otherwise cap each reduction at its safe limit. The fallback protects levels only.
    shift=np.minimum(h[...,None],2*e)
    return ok,a-shift[...,None]/2

vertices=np.array([[0,0],[1,0],[0,1.]])
hexagon=(vertices[:,None]-vertices).reshape(-1,2)
def worst(x,z,V):
    d=x-z
    return (d*(d-2*x)).sum(-1)+2*(d@V.T).max(-1)
def check(x,z,ok):
    assert np.min(z)>-EPS and np.max(z.sum(-1))<=1+EPS
    assert worst(x,z,vertices).max()<=EPS
    a,b=np.triu_indices(x.shape[1],1)
    harm=worst(x[:,b]-x[:,a],z[:,b]-z[:,a],hexagon).max(1)
    assert np.all(harm[ok]<3*EPS)
    return harm

def run():
    import pandas as pd
    from analyse import boot,interval,mean_by
    d=dict(np.load('private/base.npz'));ids=d['ids']
    ij=matched(d)
    results=[];cases=[];gains=[];tracks=[]
    for key,p in [('12-24',ij[(d['age'][ij]==[12,24]).all(1)]),('all',ij)]:
        x,y=d['x'][p],d['y'][p]
        ok,z=certificate(x)
        check(x,z,ok)
        count=(excess(x)>EPS).sum(1)
        g=ids[p[:,0]]
        q=project(x)
        for label,mask in [('No excess',count==0),('One',count==1),('Two',count==2),('Excess',count>0),('Combined',count>=0)]:
            if not mask.any():continue
            u=g[mask];n=len(np.unique(u))
            prob=mean_by((~ok[mask])*1.,u)
            results.append([key,label,mask.sum(),n,ok[mask].sum(),(~ok[mask]).sum(),*interval(prob,boot(n))])
            for v in [True,False]:
                sel=mask&(ok==v)
                if not sel.any():continue
                r=(loss(delta(x),delta(y))-loss(delta(q),delta(y)))[sel]
                cases.append([key,label,int(v),sel.sum(),(r<-EPS).sum(),(r>EPS).sum()])
        for name,w in [('Raw',x),('Nearest',q),('Capped',z),('CertificateOnly',np.where(ok[:,None,None],z,x)),('Shared',common(x)[0])]:
            # CertificateOnly abstains on uncertifiable rows and keeps their original, possibly infeasible values.
            harm=worst(delta(x),delta(w),hexagon)
            change=loss(delta(w),delta(y))*10000
            val=loss(w,y)*10000
            g1=(loss(delta(x),delta(y))*10000-change)
            avg=lambda a:mean_by(a,g).mean()
            gains.append([key,name,avg(val.mean(1)),avg(change),avg(harm*10000),(harm>EPS).sum(),(g1< -EPS).sum(),(g1>EPS).sum(),((loss(x,y)*10000-val)<-EPS).sum(),*interval(mean_by(g1,g),boot(len(set(g))))])
    for k in range(2,7):
        sets=[np.flatnonzero((ids==i)&(d['role']==r)) for i,r in sorted(set(zip(ids,d['role'])))]
        indices=[ii for ii in sets if len(ii)==k]
        if not indices:continue
        x=d['x'][np.array(indices)]
        ok,z=certificate(x)
        check(x,z,ok)
        need=(excess(x)>EPS).any(1)
        tracks.append([k,len(x),need.sum(),(need&ok).sum(),(~ok).sum()])
    for f,data,h in [('certificates',results,'endpoint group pairs children possible impossible frequency lo hi'),('certificate_observed',cases,'endpoint group guaranteed pairs worse better'),('bounds',gains,'endpoint model level change worst_change possible_harm worse better endpoint_worse gain lo hi'),('trajectories',tracks,'visits tracks with_excess correctable impossible')]:
        pd.DataFrame(data,columns=h.split()).to_csv('tables/'+f+'.csv',index=False)

if __name__=='__main__':run()
