"""Aggregate estimates only. All inference conditions on released outputs and fitted models."""
from pathlib import Path
import numpy as np
import pandas as pd
from geometry import *
from threadpoolctl import threadpool_limits

def mean_by(a,g):
    keys,inv,c=np.unique(g,return_inverse=True,return_counts=True)
    v=np.zeros((len(keys),)+a.shape[1:])
    np.add.at(v,inv,a)
    return v/c.reshape((-1,)+(1,)*(a.ndim-1))

def boot(n):
    rng=np.random.default_rng(13751)
    return rng.multinomial(n,[1/n]*n,size=20000)/n

def interval(a,b):
    return np.array([a.mean(),*np.percentile(b@a,[2.5,97.5])])

def point(m):
    return np.round(m,3)

def models(d,kind):
    raw=d['x']
    out={'Raw':raw,'Projection':project(raw),'Proportional':prop(raw)}
    pred=dict(np.load('private/'+kind+'.npz'))
    if kind=='held':
        for name,z in pred.items():
            zz=np.full_like(raw,np.nan)
            zz[d['held']]=z
            out[name]=zz
    else:out.update(pred)
    out['Human']=d['y']
    return out

def run():
    d=dict(np.load('private/base.npz'))
    x,y,ids,age,role,held,asd=(d[k] for k in ['x','y','ids','age','role','held','outcome'])
    ij=matched(d)
    assert set(ids[~held]).isdisjoint(ids[held])
    e=excess(x)
    q=project(x)
    assert np.max(np.abs((q[:,0]-q[:,1])-(x[:,0]-x[:,1])))<1e-12
    assert np.all(np.abs((loss(x,y)-loss(q,y))-(e*e/2+e*(1-y.sum(1))))<1e-12)
    assert np.all(np.abs((loss(delta(x[ij]),delta(y[ij]))-loss(delta(q[ij]),delta(y[ij])))-identity(x[ij],y[ij])[1])<1e-12)
    print('ever',len(np.unique(ids[e>1e-10])),'positive median',np.median(e[e>1e-10]),'all reference paired max',y.sum(-1).max())
    rows=[]
    for k,c in [('all',np.zeros(len(x))),('age',age),('role',role),('held',held),('asd36',asd)]:
        for v in np.unique(c):
            mask=c==v
            rows.append([k,v,mask.sum(),len(np.unique(ids[mask])),(e[mask]>1e-10).sum(),(e[mask]>.05+1e-10).sum(),100*e[mask].mean(),100*e[mask].max(),*100*x[mask].mean(0),*100*y[mask].mean(0)])
    pd.DataFrame(rows,columns='by value sessions children above above5 excess_pp max_pp raw_face raw_obj human_face human_obj'.split()).to_csv('tables/audit.csv',index=False)
    stats=[];adv=[];problem=[];couple=[];strata=[];cohort=[];pairs=[]
    # Equal weighting over children for all performance comparisons.
    for typ,ok in [('cv',np.ones(len(ids),bool)),('held',held)]:
        mods=models(d,typ)
        for endpoint,ind in [('session',np.flatnonzero(ok)),('12-24',ij[(ok[ij[:,0]]) & (age[ij]==[12,24]).all(1)]),('all',ij[ok[ij[:,0]]])]:
            pair=ind.ndim==2
            i=ind[:,0] if pair else ind
            g=ids[i]
            key,ix=np.unique(g,return_index=True)
            n=len(key); b=boot(n)
            def avg(a):return mean_by(a,g)
            def target(a):return (delta(a[ind]) if pair else a[ind])*100
            true=target(y)
            err={m:target(a)-true for m,a in mods.items()}
            scores={m:avg((a*a).sum(-1)) for m,a in err.items()}
            for m,a in err.items():
                risk=scores[m]
                mean=avg(a+true).mean(0)
                bias=avg(a).mean(0)
                mae=avg(abs(a)).mean(0)
                main=avg((a.sum(1)**2)/2).mean()
                other=avg(((a[:,0]-a[:,1])**2)/2).mean()
                assert abs(main+other-risk.mean())<1e-7
                # Direction errors require a nonzero true difference; omit ties in target.
                if pair:
                    nz=np.abs(true[:,0])>1e-8
                    wrong=true[:,0]*(true[:,0]+a[:,0])< -1e-8
                    signwrong=wrong.sum()
                    signn=nz.sum()
                    signzero=(nz&(abs(true[:,0]+a[:,0])<1e-8)).sum()
                else:signwrong=signn=signzero=0
                stats.append([typ,endpoint,m,len(g),n,*interval(risk,b),main,other,*mean,*bias,*mae,signwrong,signn,signzero,*interval(avg(a[:,0]),b),*interval(avg(a[:,1]),b)])
                if m=='Human':continue
                for ref in ['Raw','Projection','Proportional','Gaze','Ridge','Trees','MLP','Fusion','Video','Pooled']:
                    diff=scores[ref]-risk
                    adv.append([typ,endpoint,m,ref,*interval(diff,b),100*diff.mean()/scores[ref].mean(),(diff>1e-8).sum(),(diff< -1e-8).sum()])
                if typ=='cv' and '_' not in m:
                    A=asd[i[ix]]
                    for level in [0,1]:
                        v=A==level
                        strata.append([endpoint,m,level,v.sum(),risk[v].mean(),*avg(a+true)[v].mean(0),*avg(true)[v].mean(0),*avg(a)[v].mean(0),*avg(abs(a))[v].mean(0)])
                    if pair:
                        # Exact design variance for a simple random human audit given fixed auxiliary measurements.
                        t=avg(true);r=avg(a)
                        for j,c in enumerate(['face','object']):
                            bv=t[:,j].var(ddof=1)
                            rv=r[:,j].var(ddof=1)
                            for h in sorted(set([5,10,20,40,n//2,n])):
                                if h>n:continue
                                cohort.append([endpoint,m,c,n,h,bv,rv,r[:,j].mean(),np.sqrt(bv*(1/h-1/n)),np.sqrt(rv*(1/h-1/n)),rv/bv])
            if pair:
                xx,yy=x[ind],y[ind]
                shared,possible=common(xx)
                for m,z in [('Raw',xx),('Projection',project(xx)),('Proportional',prop(xx)),('Shared',shared)]+[('Joint'+str(k),coupled(xx,k)) for k in (.25,1,4,16)]:
                    dist=loss(delta(z),delta(yy))*10000
                    val=loss(z,yy)*10000
                    dif=loss(delta(xx),delta(yy))*10000-dist
                    if m.startswith('Joint'):
                        lam=float(m[5:])
                        assert np.min((loss(xx,yy)*10000-val).sum(1)+lam*dif)>-1e-6
                    couple.append([typ,endpoint,m,len(g),n,possible.sum(),avg(val.mean(1)).mean(),avg(dist).mean(),*interval(avg(dif),b),(dif>1e-8).sum(),(dif< -1e-8).sum(),(val>loss(xx,yy)*10000+1e-8).sum(),*interval(avg((dif< -1e-8)*1.),b)])
                if typ=='cv':
                    a0=delta(excess(xx))
                    a1=delta(1-yy.sum(-1)-np.maximum(1-xx.sum(-1),0))
                    gain=identity(xx,yy)[1]
                    assert np.all((gain< -1e-12)==(a0*a1<-.5*a0**2-1e-12))
                    problem.extend([[endpoint,label,mask.sum(),(gain[mask]>1e-12).sum(),(gain[mask]<-1e-12).sum(),(abs(gain[mask])<=1e-12).sum(),gain[mask].mean()*1e4] for label,mask in [('any',np.ones(len(g),bool))]+[(str(z),(excess(xx)>1e-10).sum(1)==z) for z in range(3)] if mask.sum()])
                    for col,name in [(role[i],'role'),(age[i]*100+age[ind[:,1]],'age')]:
                        for val in np.unique(col):
                            m=col==val
                            if m.sum()<5:continue
                            aa=lambda x:mean_by(x[m],g[m]).mean()
                            pairs.append([endpoint,name,val,m.sum(),len(set(g[m])),aa(true[:,0]),aa(target(x)[:,0]),aa(gain*1e4),(gain[m]<-1e-12).sum(),aa(err['Raw'][:,0]),aa(err['Ridge'][:,0]),aa(err['FusionChange'][:,0])])
    for f,data,header in [
        ('scores',stats,'split endpoint model rows children mse lo hi total_axis contrast_axis face object bias_f bias_o mae_f mae_o opposite nz tied face_bias face_lo face_hi object_bias object_lo object_hi'),
        ('differences',adv,'split endpoint model baseline reduction lo hi pct improved worse'),
        ('geometry',couple,'split endpoint model rows children feasible level change reduction lo hi better worse endpoint_worse harm harm_lo harm_hi'),
        ('reversals',problem,'endpoint over pairs better worse ties mean_reduction'),
        ('strata',strata,'endpoint model asd_36 children mse face object ref_face ref_obj bias_f bias_o mae_f mae_o'),
        ('audits',cohort,'endpoint model coordinate N audited variance residual_variance bias manual_se adjusted_se ratio'),
        ('pairs',pairs,'endpoint type value rows children reference face_auto projection_gain worse raw_bias ridge_bias fusionchange_bias')]:
        pd.DataFrame(data,columns=header.split()).to_csv('tables/'+f+'.csv',index=False)
    print(pd.DataFrame(stats).query('index >= 0').iloc[:50,[0,1,2,5,8,9,10,11,12,13]].round(2).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
