"""Independent optimisation and counting checks against all matched pairs."""
from test_geometry import solver
from certificate import certificate
from geometry import *
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits

def run():
    d=dict(np.load('private/base.npz')); x=d['x']; y=d['y']
    p=matched(d)
    target=(d['age'][p]==[12,24]).all(1)
    ok,z=certificate(x[p])
    vals=[]
    for k,u in enumerate(x[p]):
        val=solver(u)
        vals.append(val)
        if k%250==0:print(k,flush=True)
    rows=[]
    for group,sel in [('12-24',target),('all',np.ones(len(p),bool))]:
        t=np.array(vals)[sel];v=ok[sel]
        rows.append([group,len(t),v.sum(),(t<=1e-9).sum(),((t<=1e-9)!=v).sum(),t[v].max(),t[~v].min()])
    tab=pd.DataFrame(rows,columns='set pairs algebraic numerical disagreement maximum_feasible minimum_infeasible'.split())
    print(tab.to_string(index=False));tab.to_csv('tables/verification.csv',index=False)
    assert tab.disagreement.sum()==0
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
