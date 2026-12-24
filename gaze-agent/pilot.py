"""Extension after the five-fold results. No 12–24 matched child in the pilot training set."""
from fit import *
import pandas as pd
from analyse import mean_by,interval,boot
from geometry import delta,loss,prop

def run():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    d=dict(np.load('private/base.npz'));v=dict(np.load('private/sequence.npz'))
    pairs=matched(d)
    p=pairs[(d['age'][pairs]==[12,24]).all(1)]
    g=d['ids'][p[:,0]]
    valid=np.isin(d['ids'],g)
    tr=np.flatnonzero(~valid);te=np.flatnonzero(valid)
    print('fit/test',len(tr),len(te),len(np.unique(d['ids'][tr])),len(np.unique(d['ids'][te])))
    pred=fit(d,v,tr,te,'pilot')
    keys=['Raw','Projection','Proportional']
    mods=dict(zip(keys,[d['x'],project(d['x']),prop(d['x'])]))
    for name,z in pred.items():
        result=np.full_like(d['x'],np.nan)
        result[te]=z
        mods[name]=result
    true=delta(d['y'][p])*100
    ref=mean_by(true,g);N=len(ref)
    base=loss(delta(d['x'][p])*100,true)
    rows=[];samples=[];roles=[]
    b=boot(N)
    for name,a in mods.items():
        target=delta(a[p])*100
        mse=loss(target,true)
        err=mean_by(target,g)-ref
        rows.append([name,mean_by(mse,g).mean(),*interval(mean_by(base-mse,g),b),*err.mean(0),*mean_by(abs(target-true),g).mean(0)])
        for code in sorted(set(d['role'][p[:,0]])):
            keep=d['role'][p[:,0]]==code
            roles.append([name,code,keep.sum(),*true[keep].mean(0),*target[keep].mean(0),*(target-true)[keep].mean(0),mse[keep].mean()])
        for j,c in enumerate(['face','object']):
            bv=ref[:,j].var(ddof=1)
            rv=err[:,j].var(ddof=1)
            for h in [5,10,20,40,60,81]:
                # Exact design quantities for sampling without replacement.
                samples.append([name,c,N,h,bv,rv,err[:,j].mean(),np.sqrt(bv*(1/h-1/N)),np.sqrt(rv*(1/h-1/N)),rv/bv,1/((rv/bv)*(1/h-1/N)+1/N)])
    pd.DataFrame(rows,columns='model mse gain lo hi bias_f bias_o mae_f mae_o'.split()).to_csv('tables/pilot.csv',index=False)
    pd.DataFrame(samples,columns='model coordinate n audited var_y var_err bias manual_se adjusted_se ratio manual_equivalent'.split()).to_csv('tables/pilot_audit.csv',index=False)
    pd.DataFrame(roles,columns='model role n ref_f ref_o face object bias_f bias_o mse'.split()).to_csv('tables/pilot_roles.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):run()
