"""Two-coordinate measurements in fractional units. Loss is summed over coordinates."""
import numpy as np

def project(x):
    z=np.maximum(x,0.)
    f=np.clip((1+x[...,0]-x[...,1])/2,0.,1.)
    return np.where((z.sum(-1)>1)[...,None],np.stack((f,1-f),-1),z)

def excess(x):return np.maximum(x.sum(-1)-1,0.)
def prop(x):return x/np.maximum(x.sum(-1,keepdims=True),1)
def loss(a,b):return ((a-b)**2).sum(-1)
def delta(z):return z[:,1]-z[:,0]

def matched(d):
    ids=d['ids']
    i,j=np.where((ids[:,None]==ids)&(d['role'][:,None]==d['role'])&(d['age'][:,None]<d['age']))
    return np.column_stack((i,j))

def common(x):
    """Closest common shift into the triangle, fallback to separate projection."""
    cap=x.min(1)
    e=excess(x).max(1)
    ok=e<=cap.sum(1)+1e-13
    a=np.clip(.5*e,np.maximum(0,e-cap[:,1]),cap[:,0])
    z=x-np.stack((a,e-a),1)[:,None,:]
    return np.where(ok[:,None,None],z,project(x)),ok

def coupled(x,weight):
    assert weight>=0
    alpha=weight/(1+weight)
    z=project(x)
    for it in range(4000):
        u=project(x[:,0]+alpha*(z[:,1]-x[:,1]))
        v=project(x[:,1]+alpha*(u-x[:,0]))
        old=z
        z=np.stack((u,v),1)
        if np.max(np.abs(z-old))<1e-13:return z
    raise ArithmeticError('projection did not converge')

def identity(x,y):
    e=excess(x)
    r=1-y.sum(-1)
    t=np.maximum(1-x.sum(-1),0.)
    return e**2/2+e*r, delta(e)**2/2+delta(e)*(delta(r)-delta(t))
