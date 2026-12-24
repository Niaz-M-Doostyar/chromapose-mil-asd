"""Black-box program tests. Counterfactual designs contain no real observations."""
from registry import *
from itertools import combinations

def stress(study):
    # The assay intentionally relaxes design constraints. Never interpret as study results.
    # Duplicate all roles within person, and permit multiple label channels to overlap.
    g,r,x,y,v=fixture(314,'asd')
    g=np.repeat(g,2)
    r=np.repeat(r,2)
    x=np.repeat(x,2,axis=0)
    y=np.repeat(y,2,axis=0)
    if study=='asd':return g,r,x,y,np.repeat(v,2,axis=0)
    # Both blocks exceed the budget by similar amounts. Correction is possible.
    r=np.repeat('All',len(g))
    x[:,0]=[.64,.46]
    x[:,1]=[.52,.65]
    # Totals 1.10 and 1.17 give different nearest shifts but a safe common shift.
    return g,r,x,y,None
def keys(f):
    return {r.call:(r.unit,round(float(r.value),2)) for r in f.itertuples()}
def run():
    info=[];summary=[]
    actual=pd.read_csv('tables/registry.csv')
    sig={}
    for study,by in actual.groupby('study'):
        valid=keys(by)
        native=[keys(registry(fixture(i,study),study,False)) for i in range(17,29)]
        extra=keys(registry(stress(study),study,False))
        assert len(valid)==len(extra) and valid.keys()==extra.keys()
        for k in valid:
            sig[study,k]=[valid[k]]+[f[k] for f in native]+[extra[k]]
        for k,l in combinations(sorted(valid),2):
            a=sig[study,k];b=sig[study,l]
            if a[0][0]!=b[0][0]:continue
            assert a!=b,(study,k,l)
            info.append([study,k,l,int(a[0]==b[0]),int(a[:-1]==b[:-1]),int(a==b),int(a[-1]==b[-1]),next(i for i in range(len(a)) if a[i]!=b[i])])
    table=pd.DataFrame(info,columns='study call1 call2 observed_equal native_equal combined_equal stress_only_equal first_distinction'.split())
    table.to_csv('tables/witnesses.csv',index=False)
    print(table.groupby('study').sum(numeric_only=True).to_string())
    y=pd.read_csv('tables/extension_trace.csv')
    for (name,s),a in pd.concat([y,y[y.set.str.startswith('unseen')].assign(set='primary')]).groupby(['model','set']):
        if s=='unsupported':continue
        num=counter=final=0
        for r in a.itertuples():
            if r.call==r.gold:continue
            source='tokyo' if s=='transfer' else 'asd'
            if (source,r.call) not in sig:continue
            u=sig[source,r.gold];v=sig[source,r.call]
            num+=int(u[0]==v[0]);counter+=int(u[:-1]==v[:-1]);final+=int(u==v)
        assert num==a.numeric.sum()-a.correct.sum()
        summary.append([name,s,len(a),a.correct.sum(),num,counter,final])
    pd.DataFrame(summary,columns='model set n correct hidden native_hidden combined_hidden'.split()).to_csv('tables/witness_errors.csv',index=False)
    # Native duplicates are structural. No claim that one arbitrary test suffices outside this library.
    assert len(table)==456 and sum(table.observed_equal)==8 and sum(table.native_equal)==6 and sum(table.combined_equal)==0
if __name__=='__main__':run()
