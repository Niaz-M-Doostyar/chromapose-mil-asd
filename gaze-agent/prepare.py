"""Read only the official archives and retain a private, non-redistributable analysis cache."""
from pathlib import Path
import argparse, hashlib, io, tarfile
import numpy as np
import pandas as pd

SHA={'metadata':'d6e9bf9b56a49679deb0d0fd029bc3c85191243e946f829502fb4f9b277c722d',
     'i3d_rgb':'3c9d28fd602254e69338e8b35d4bd29cb0d760aabb48a04a5a7ea0edd6376f98'}
def archive(root,k):
    f=root/(k+'.tar.gz')
    with open(f,'rb') as z: assert hashlib.file_digest(z,'sha256').hexdigest()==SHA[k]
    return f

def metadata(root):
    path=archive(root,'metadata')
    with tarfile.open(path) as t:
        m={item.name.lstrip('./'):t.extractfile(item).read() for item in t if item.isfile()}
    def read(k):return pd.read_csv(io.BytesIO(m[k]))
    def agg(k):
        rows=pd.concat([read('aggregate/hj_'+part+'_'+k+'_Aggregated.csv').assign(source=part) for part in ['asdtrain','test']])
        assert rows.filename.is_unique
        return rows.set_index('filename').sort_index()
    g=agg('G')
    b=agg('FOSV')
    assert len(g)==1675 and g.sub_id.nunique()==289 and len(b)==1600 and b.sub_id.nunique()==281
    ref=g.loc[b.index]
    cols=['sub_id','source','visit','gender','asd_longitudinal']
    assert ref[cols].equals(b[cols])
    assert b.groupby('sub_id').source.nunique().max()==1
    keys=b.index.map(lambda x:Path(x).stem)
    assert keys.is_unique
    role=np.array([x.split('_')[-1] for x in keys])
    assert all(x==str(w)+'_'+str(a)+'_'+str(r) for x,w,a,r in zip(keys,b.sub_id,b.visit,role))
    labels=read('labels/subject_labels.csv')
    assert labels.groupby('sub_id').asd_36.nunique().max()==1
    status=labels.groupby('sub_id').asd_36.first()
    assert len(status)==318 and (status=='ASD').sum()==44
    final=b.sub_id.map(status).map({'ASD':1,'Not ASD':0})
    assert final.notna().all()
    for df in (g,b):
        for col in ['lookface','lookobject']:
            x=df[col+'_prop']
            assert x.between(0,1).all()
            np.testing.assert_allclose(180*x,df['total_'+col+'_dur'],atol=1e-9)
    pair=['lookface_prop','lookobject_prop']
    assert (g[pair].sum(axis=1)<=1+1e-10).all()
    assert (b[pair].sum(axis=1)>1+1e-10).sum()==916
    # Check the hybrid files without using any hybrid as a model input.
    fields=['lookface','lookobject','smile','vocal','social_smile','social_vocal']
    extra=[k+'_'+s for k in fields for s in ('prop','rate')]
    ids=np.unique(b.sub_id,return_inverse=True)[1].ravel()
    assert not pd.DataFrame({'id':ids,'role':role,'visit':b.visit.values}).duplicated().any()
    nc=len(np.unique(ids))
    fold=np.random.default_rng(4481).permutation(nc)[ids]%5
    for k in range(5):assert set(ids[fold==k]).isdisjoint(ids[fold!=k])
    stats=[]
    for name in ('G','F','O','S','V','FS','FV','FOSV'):
        a=agg(name)
        r=a[pair].sum(axis=1).to_numpy()-1
        stats.append([name,len(a),a.sub_id.nunique(),(r>1e-10).sum(),(r>.05+1e-10).sum(),np.maximum(r,0).mean(),r.max()])
    pd.DataFrame(stats,columns='panel sessions children over over_5pp positive_part max_signed'.split()).to_csv('tables/panels.csv',index=False)
    membership=[]
    for k in range(10):
        prefix=f'data_splits/standard_filenames/fold{k}/'
        def subjects(file):
            return {Path(item.strip()).stem.split('_')[0] for item in m[prefix+file+'.txt'].decode().strip().splitlines() if item.strip()}
        upstream=subjects(f'behaviortrain_fold{k}')
        for j in range(10):
            fit=subjects(f'asdtrain_fold{k}_subfold{j}')
            test=subjects(f'test_fold{k}_subfold{j}')
            assert not fit&test and not upstream&(fit|test)
            membership.append([k,j,len(upstream),len(fit),len(test),len(upstream & set(b.sub_id)),len((fit|test)&set(b.sub_id)),len(test&set(b[b.source=='test'].sub_id)),len(fit&set(b[b.source=='asdtrain'].sub_id))])
    pd.DataFrame(membership,columns='outer inner stage1 train test stage1_overlap stage2_overlap test_match train_match'.split()).to_csv('tables/membership.csv',index=False)
    print('partition intersections',pd.DataFrame(membership).iloc[:,2:].agg(['min','max']).to_numpy(),flush=True)
    values=dict(y=ref[pair].to_numpy(),x=b[pair].to_numpy(),m=b[extra].to_numpy(),ids=ids,role=role,age=b.visit.to_numpy(),fold=fold,held=b.source.to_numpy()=='test',outcome=final.values.astype(int))
    return keys,values

def run(root):
    Path('private').mkdir(exist_ok=True);Path('tables').mkdir(exist_ok=True)
    keys,vals=metadata(root)
    np.savez('private/base.npz',**vals)
    target={k:i for i,k in enumerate(keys)}
    # Fixed random projections. No PCA, labelled data or fitted statistics are used here.
    rng=np.random.default_rng(317)
    w=rng.standard_normal((1024,128)).astype(np.float32)/np.sqrt(np.float32(1024))
    enc=np.zeros((len(keys),32,128),np.float32)
    pool=np.zeros((len(keys),2048),np.float32)
    lens=np.zeros(len(keys),int)
    seen=set()
    with tarfile.open(archive(root,'i3d_rgb'),'r|gz') as z:
        for f in z:
            if not f.isfile() or not f.name.endswith('.npy'):continue
            key=Path(f.name).stem
            assert key not in seen
            seen.add(key)
            if key not in target:continue
            a=np.load(io.BytesIO(z.extractfile(f).read()),allow_pickle=False)
            if a.size==0:continue
            assert a.ndim==2 and a.shape[1]==1024 and np.isfinite(a).all()
            i=target[key]
            lens[i]=len(a)
            assert len(a)>=32
            bins=np.array_split(a.astype(np.float32),32)
            enc[i]=np.array([b.mean(0) for b in bins])@w
            pool[i]=np.r_[a.mean(0),a.std(0)]
            if len(seen)%200==0:print('inspected',len(seen),flush=True)
    assert len(seen)==1874
    print('Matched',sum(lens>0),'empty or missing',sum(lens==0),'windows',lens.sum(),flush=True)
    assert np.isfinite(enc).all() and np.isfinite(pool).all()
    np.savez('private/sequence.npz',x=enc,pool=pool,length=lens)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):run(p.parse_args().root)
