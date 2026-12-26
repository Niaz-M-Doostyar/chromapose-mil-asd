"""Reconstruct the original contrasts directly from source tables in a separate implementation."""
import hashlib,sys,tarfile
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path('tables')
B=20000


def data_asd(root):
    path=root/'metadata.tar.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='d6e9bf9b56a49679deb0d0fd029bc3c85191243e946f829502fb4f9b277c722d'
    with tarfile.open(path) as a:
        def panel(code):
            fs=[m for m in a.getmembers() if m.isfile() and '/aggregate/hj_' in '/'+m.name
                and m.name.endswith('_'+code+'_Aggregated.csv')]
            assert len(fs)==2
            d=pd.concat([pd.read_csv(a.extractfile(m)) for m in fs],ignore_index=True)
            cols=['filename','sub_id','visit','total_lookface_dur','total_lookobject_dur']
            assert d.filename.is_unique
            return d[cols]
        obs=panel('G')
        raw=panel('FOSV')
    keys=['filename','sub_id','visit']
    a=obs.merge(raw,how='outer',on=keys,suffixes=('_ref','_device'),indicator=True,validate='1:1')
    assert not (a._merge=='right_only').any()
    a['role']=[Path(k).stem.rsplit('_',1)[1] for k in a.filename]
    assert not a.duplicated(['sub_id','role','visit']).any()
    for part in ['face','object']:
        for source in ['ref','device']:
            a[part+'_'+source]=a['total_look'+part+'_dur_'+source]*(100/180)
    both=a[a._merge=='both']
    def pairs(d):
        return d[d.visit==12].merge(d[d.visit==24],on=['sub_id','role'],suffixes=('_12','_24'),
                                   validate='1:1')
    g=pairs(a)
    p=pairs(both)
    sizes=p.groupby('sub_id').size()
    assert sizes.max()==3
    p['n']=p.sub_id.map(sizes)
    loss=[]
    for group,df in [('human, all visits',a),('both, all visits',both),
                     ('human 12',a[a.visit==12]),('both 12',both[both.visit==12]),
                     ('human 24',a[a.visit==24]),('both 24',both[both.visit==24]),
                     ('both 12, child retained',both[(both.visit==12)&both.sub_id.isin(p.sub_id)]),
                     ('both 12, child absent',both[(both.visit==12)&~both.sub_id.isin(p.sub_id)])]:
        m=df.groupby('sub_id')[['face_ref','object_ref']].mean()
        loss.append(dict(stage=group,n_children=len(m),records=len(df),
                         human_face=m.face_ref.mean(),human_object=m.object_ref.mean()))
    for label,df in [('matched human',g),('matched both',p)]:
        loss.append(dict(stage=label,n_children=df.sub_id.nunique(),records=len(df)))
    flow=pd.DataFrame(loss)
    print(flow.round(3).to_string(index=False))
    flow.to_csv(OUT/'paired_flow.csv',index=False)
    return p


def check_tokyo(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='4b23c2c06a70d51fab5013f8059f11f4a7271b784aa2475407140a4717b31a40'
    ids='child_hashed_id'
    names=['human_annotation','icatcher_annotation','owlet_annotation','ar_annotation']
    d=pd.read_csv(path,usecols=[ids,'duration_time','trial','phase']+names)
    x=d[(d.phase=='trial')&(d.duration_time>0)&d.trial.between(1,12)&d[ids].notna()]
    x=x[x.human_annotation.isin(['left','right','away','center'])].copy()
    assert len(x)==256504 and x[ids].nunique()==24
    x['late']=x.trial>6
    vals={}
    for col in names:
        assert x[col].isin(['left','right','away','center']).all()
        data=x.pivot_table(index=[ids,'late'],columns=col,values='duration_time',aggfunc='sum',
                           fill_value=0)
        percentages=100*data.div(data.sum(axis=1),axis=0)
        vals[col]=percentages.xs(True,level=1)[['left','right']]-percentages.xs(False,level=1)[['left','right']]
        assert vals[col].shape==(24,2) and vals[col].notna().all().all()
    return vals


def metrics(study,scope,channel,group,ref,device,weight='person'):
    z=pd.DataFrame(dict(person=np.asarray(group),ref=np.asarray(ref,float),machine=np.asarray(device,float)))
    item=z.groupby('person').agg(ref=('ref','mean'),machine=('machine','mean'),n=('ref','size'))
    n=len(item)
    y=item.ref.to_numpy()
    a=item.machine.to_numpy()
    # Resample participants with all their observations, including under the record target.
    weights=np.ones(n) if weight=='person' else item.n.to_numpy()
    rng=np.random.default_rng(13751)
    draws=rng.multinomial(n,[1/n]*n,size=B)
    vals=np.stack([y,a,a-y,np.abs(a-y)],axis=1)
    point=np.average(vals,axis=0,weights=weights)
    boot=(draws@(vals*weights[:,None]))/(draws@weights)[:,None]
    low,high=np.quantile(boot,[.025,.975],axis=0)
    loo=(weights.sum()*point[2]-weights*(a-y))/(weights.sum()-weights)
    results=dict(study=study,scope=scope,channel=channel,weight=weight,people=n,comparisons=len(z),
                 median_difference=np.median(a-y),minimum_omit=loo.min(),maximum_omit=loo.max(),
                 different_sign=int(((y*a < 0)&(np.abs(y)>1e-10)&(np.abs(a)>1e-10)).sum()),
                 zero_in_either=int(((np.abs(y)<=1e-10)|(np.abs(a)<=1e-10)).sum()))
    for i,k in enumerate(['reference','automated','bias','mae']):
        results[k]=point[i]
        results[k+'_low']=low[i]
        results[k+'_high']=high[i]
    return results


def run(asd_root,tokyo):
    p=data_asd(asd_root)
    results=[]
    scopes=[('all',p,'person'),('all',p,'record'),('complete',p[p.n==3],'person')]
    scopes+=[(k,g,'person') for k,g in p.groupby('role')]
    for label,g,w in scopes:
        for ch in ['face','object']:
            change=lambda k:g[ch+'_'+k+'_24']-g[ch+'_'+k+'_12']
            results.append(metrics('ASD-FEAT',label,ch,g.sub_id,change('ref'),change('device'),w))
    tk=check_tokyo(tokyo)
    for k in ['icatcher','owlet','ar']:
        for ch in ['left','right']:
            a=tk['human_annotation'][ch]
            results.append(metrics('Tokyo',k,ch,a.index,a,tk[k+'_annotation'][ch]))
    df=pd.DataFrame(results)
    r=pd.read_csv(OUT/'registry.csv').set_index(['study','call'])
    for study,group in [('asd','ASD-FEAT'),('tokyo','Tokyo')]:
        for code,scope in enumerate(['all','Examiner','Parent1','Parent2'] if study=='asd' else ['icatcher']):
            t=df[(df.study==group)&(df.scope==scope)&(df.weight=='person')]
            vv=np.array([v for _,row in t.iterrows() for v in [row.reference,row.automated]])
            rr=np.array([r.loc[study,c+str(code)]['value'] for c in 'FGIJ'])
            np.testing.assert_allclose(vv,rr,atol=1e-9,rtol=0)
    df.to_csv(OUT/'paired_sensitivity.csv',index=False,float_format='%.10f')
    print(df[['scope','channel','weight','people','reference','automated','bias','bias_low','bias_high','mae',
              'minimum_omit','maximum_omit','different_sign','zero_in_either']].round(2).to_string(index=False))
    print('Independent duration joins reproduced 20 registered source estimates.')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
