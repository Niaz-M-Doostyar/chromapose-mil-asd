"""Data-free demonstration of units and time allocation. Every row below is artificial."""
from geometry import *
from certificate import certificate,check
from registry import registry
def main():
    g=np.array([0,0,1])
    roles=np.array(['Examiner','Parent1','Examiner'])
    x=np.array([[[.60,.50],[.60,.60]],[[.21,.63],[.28,.66]],[[.44,.61],[.40,.78]]])
    y=np.array([[[.45,.45],[.45,.55]],[[.28,.57],[.30,.68]],[[.26,.54],[.32,.60]]])
    # Add a second caregiver code so all four scopes of the real registry exist.
    g=np.r_[g,1];roles=np.r_[roles,np.array(['Parent2'])]
    x=np.concatenate((x,x[1:2]));y=np.concatenate((y,y[1:2]))
    a=registry((g,roles,x,y,project(x)),'asd',False).set_index('call')
    assert a.loc['A1','value']==a.loc['B1','value']==2
    assert a.loc['A0','value']==2 and a.loc['B0','value']==4
    print('Examiner counts coincide at 2. Pooled counts separate into 2 children and 4 comparisons.')
    ok,z=certificate(x);check(x,z,ok)
    gain=loss(delta(x),delta(y))-loss(delta(project(x)),delta(y))
    np.testing.assert_allclose(gain[0],-.005)
    np.testing.assert_allclose(delta(z)[0],delta(x)[0],atol=1e-12)
    print('First comparison. Nearest projection raises change loss by 0.005. Protected shift preserves change.')
if __name__=='__main__':main()
