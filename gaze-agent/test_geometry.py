"""Independent small convex feasibility check based on vertices, not the closed-form criterion."""
import numpy as np
from scipy.optimize import minimize
from certificate import vertices,hexagon,certificate,check
from geometry import *

def solver(x,trial=0):
    # Minimise an upper bound on all excess losses with unrestricted endpoint coordinates.
    def constraints(a,jac=False):
        z=a[:-1].reshape(-1,2)
        vals=[];grads=[]
        for j in range(len(x)):
            for v in vertices:
                g=np.zeros_like(z);g[j]=-2*(z[j]-v)
                vals.append(a[-1]+loss(x[j],v)-loss(z[j],v));grads.append(np.r_[g.ravel(),1])
            for i in range(j):
                for v in hexagon:
                    g=np.zeros_like(z)
                    g[j]=-2*(z[j]-z[i]-v);g[i]=-g[j]
                    vals.append(a[-1]+loss(x[j]-x[i],v)-loss(z[j]-z[i],v));grads.append(np.r_[g.ravel(),1])
            g=np.zeros_like(z);g[j]=-1
            vals.append(1-z[j].sum());grads.append(np.r_[g.ravel(),0])
        return np.array(grads if jac else vals)
    init=np.r_[project(x).ravel(),2.]
    if trial>0:
        init=np.r_[np.full(x.size,[.25,.2,.3][trial-1]),1.8]
    ans=minimize(lambda a:a[-1],init,jac=lambda a:np.eye(1,len(a),len(a)-1)[0],bounds=[(0,1)]*x.size+[(None,None)],constraints={'type':'ineq','fun':constraints,'jac':lambda a:constraints(a,True)},method='SLSQP',options={'ftol':1e-11 if trial<2 else 1e-10,'maxiter':500})
    if not ans.success and trial<3:return solver(x,trial+1)
    assert ans.success and constraints(ans.x).min()>-1e-7,ans.message
    return ans.fun

def test():
    rng=np.random.default_rng(6709)
    examples=np.array([[[.7,.6],[.9,.7]],[[.8,.6],[.1,.1]],[[.8,.6],[.12,.09]],[[.4,.6],[.9,.7]],[[1.,1.],[.2,.1]],[[1.,0.],[0.,1.]]])
    for n in [2,3,5]:
        a=rng.uniform(0,1,(10000,n,2))
        if n==2:a=np.concatenate([examples,a])
        ok,z=certificate(a)
        check(a,z,ok)
        y=project(rng.normal(.4,.35,a.shape))
        q=project(a)
        np.testing.assert_allclose(loss(a,y)-loss(q,y),excess(a)**2/2+excess(a)*(1-y.sum(-1)),atol=2e-15)
        if n==2:
            np.testing.assert_allclose(loss(delta(a),delta(y))-loss(delta(q),delta(y)),identity(a,y)[1],atol=3e-15)
            zz,can=common(a)
            np.testing.assert_allclose(delta(zz[can]),delta(a[can]),atol=1e-14)
            assert np.all(zz>=-1e-12) and np.max(zz.sum(-1))<1+1e-12
        take={2:106,3:50,5:20}[n]
        for i in range(take):
            val=solver(a[i])
            assert bool(val<1e-7)==bool(ok[i]),(n,i,val,a[i],ok[i])
        print(n,'visits',len(a),'direct tests',take,'numerical tests',sum(ok[:take]),'feasible',flush=True)
    print('All geometry checks passed.')
if __name__=='__main__':test()
