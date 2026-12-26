"""Audit Figshare 7073087 v1 and compute aggregate render-space measurements.

Run with a path to the archive files Images.rar and Metadata.rar. On macOS,
bsdtar streams only the listed files. No images or row-level data are written.
"""
from pathlib import Path
import hashlib,io,json,sys,subprocess
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path('tables')
SHA={'Images':'6135e72af70196e3c7dc9c4182caeffbcf1bbc0038b399d9caa99ec07bd7858b',
     'Metadata':'d2fdc28a0fc218234ff63ea5260e612a5cd4fb2a97611b63f8392e2967cf67be'}
THRESHOLDS=(1,8,32)
CT=(slice(15,45),slice(20,60))
B=20000


def check(root,kind):
    import shutil
    p=root/(kind+'.rar')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA[kind]
    tar=shutil.which('bsdtar') or 'tar'
    names=subprocess.check_output([tar,'-tf',str(p)],text=True).splitlines()
    files=[f for f in names if f.endswith(('.png','.csv','.json'))]
    assert len(set(files))==len(files)
    assert all(f.startswith(kind+'/') and '..' not in f for f in files)
    buf=subprocess.check_output([tar,'-xOf',str(p)]+files)
    if kind=='Metadata':
        return {k.split('/')[-1]:subprocess.check_output([tar,'-xOf',str(p),k]) for k in files}
    # All archive members are lossless PNGs. Parse the end of each PNG by chunk length.
    offset=0
    data={}
    for k in files:
        pos=offset
        assert buf[pos:pos+8]==b'\x89PNG\r\n\x1a\n'
        pos+=8
        while True:
            assert pos+12<=len(buf)
            n=int.from_bytes(buf[pos:pos+4],'big')
            label=buf[pos+4:pos+8]
            pos+=12+n
            if label==b'IEND':
                break
        data[k.split('/')[-1]]=buf[offset:pos]
        if (root/k).is_file():
            assert data[k.split('/')[-1]]==(root/k).read_bytes()
        offset=pos
    assert offset==len(buf) and len(data)==len(files)
    return data


def inventory(root):
    metadata=check(root,'Metadata')
    images=check(root,'Images')
    csv=lambda f:pd.read_csv(io.BytesIO(metadata[f+'.csv']))
    p=csv('Metadata_Participants')
    assert p.ParticipantID.is_unique
    classes=p.set_index('ParticipantID').Class.to_dict()
    records=[]
    js=json.loads(metadata['data.json'])
    for k in ['TC','TS']:
        links=csv('Metadata_'+k)
        cj=js[k+'Images']
        assert links.Filename.is_unique and len(links)==len(cj)
        assert dict(zip(links.Filename,links.ParticipantID))=={v['File']:int(v['ParticipantID']) for v in cj}
        for f,i in zip(links.Filename,links.ParticipantID):
            assert f.startswith(k) and int(Path(f).stem.split('_')[-1])==i and classes[i]==k
            records.append((f,k,i))
    assert len(records)==len(images) and set(images)=={q[0] for q in records}
    vals=[]
    maps=[]
    fingerprints=set()
    for f,k,i in records:
        a=np.asarray(Image.open(io.BytesIO(images[f])))
        assert a.shape==(480,640,4) and a.dtype==np.uint8 and (a[:,:,3]==255).all()
        fingerprints.add(hashlib.sha256(a.tobytes()).digest())
        strength=a[:,:,:3].max(axis=-1)
        for t in THRESHOLDS:
            mask=strength>=t
            count=int(mask.sum())
            center=int(mask[120:360,160:480].sum())
            vals.append(dict(group=k,unit=i,t=t,ink=count*100/mask.size,
                             centre=100*center/count if count else np.nan))
            if t==1:
                assert count>0
                m=mask.reshape(60,8,80,8).sum(axis=(1,3))/count
                assert abs(m[CT].sum()-center/count)<1e-12
                maps.append(m)
    print('Roster, linked, PNG, distinct pixel arrays',len(p),len({v[2] for v in records}),
          len(images),len(fingerprints))
    return p,pd.DataFrame(vals),np.stack(maps),len(fingerprints)


def spread(row,key,v):
    row[key]=v[0]
    row[key+'_lo'],row[key+'_hi']=np.percentile(v[1:],[2.5,97.5])


def shifted_centres(m):
    """Mass of every toroidal 30 by 40 window, indexed by upper left bin."""
    t=np.tile(m,(2,2))
    t=np.pad(t,((1,0),(1,0))).cumsum(0).cumsum(1)
    return (t[30:90,40:120]-t[:60,40:120]-t[30:90,:80]+t[:60,:80])


def translations(mats):
    rng=np.random.default_rng(95261)
    n=len(mats)
    vals=np.stack([shifted_centres(a).ravel() for a in mats])
    np.testing.assert_allclose(vals.mean(axis=1),.25,atol=1e-12)
    np.testing.assert_allclose(vals[:,15*80+20],mats[:,15:45,20:60].sum(axis=(1,2)),atol=1e-12)
    draw=rng.integers(0,4800,size=(10000,n))
    null=100*vals[np.arange(n),draw].mean(axis=1)
    item=np.mean([np.roll(a,(15-r//80,20-r%80),axis=(0,1))
                  for a,r in zip(mats,draw[0])],axis=0)
    real=mats.mean(axis=0)
    assert abs(null[0]-100*item[CT].sum())<1e-10
    obs=100*real[CT].sum()
    print('Translations',np.percentile(null,[2.5,50,97.5]),'mean',null.mean(),'observed',obs)
    out=pd.DataFrame([dict(participants=n,replicates=len(null),observed=obs,expected=25,
      mean=null.mean(),p025=np.percentile(null,2.5),p975=np.percentile(null,97.5),
      greater_equal=int((null>=obs).sum()),first_replicate=null[0])])
    out.to_csv(ROOT/'scan_translation.csv',index=False)
    pd.DataFrame({'replicate':np.arange(1,len(null)+1),'centre_percent':null}).to_csv(
        ROOT/'scan_null.csv',index=False,float_format='%.10f')
    yy,xx=np.indices(real.shape)
    pd.DataFrame(dict(bin_x=xx.ravel(),bin_y=yy.ravel(),mean_mass=real.ravel(),
                      simulated_mass=item.ravel())).to_csv(ROOT/'scan_maps.csv',index=False,float_format='%.13g')


def run(root):
    ROOT.mkdir(exist_ok=True)
    roster,data,maps,n_unique=inventory(root)
    reg=[]
    measures=[]
    inf=data[data.t==1]
    units=np.unique(inf.unit)
    m=np.stack([maps[inf.unit.to_numpy()==i].mean(0) for i in units])
    translations(m)
    for k in ['All','TC','TS']:
        sel=data if k=='All' else data[data.group==k]
        q=sel[sel.t==1]
        sizes=q.groupby('unit').size()
        n=len(sizes)
        r=len(roster) if k=='All' else (roster.Class==k).sum()
        rec=dict(group=k,roster=r,linked=n,unrepresented=r-n,files=len(q),
                 per_roster=len(q)/r,per_linked=len(q)/n,minimum=sizes.min(),maximum=sizes.max(),
                 unique_pixels=n_unique if k=='All' else None)
        for t in THRESHOLDS:
            g=sel[sel.t==t]
            for metric in ('ink','centre'):
                valid=g.dropna(subset=[metric])
                by=valid.groupby('unit')[metric].agg(['mean','size'])
                v=by['mean'].to_numpy()
                z=by['size'].to_numpy()
                c=len(by)
                rng=np.random.default_rng(77331)
                w=np.vstack([np.ones(c),rng.multinomial(c,np.repeat(1/c,c),size=B)])
                file_mean=(w@(v*z))/(w@z)
                person_mean=w@v/c
                gap=file_mean-person_mean
                cov=np.mean((v-v.mean())*(z-z.mean()))/z.mean()
                assert np.isclose(gap[0],cov)
                row=dict(group=k,threshold=t,metric=metric,files=len(valid),people=c,
                         empty=int(g.centre.isna().sum()),identity=cov)
                for key,xx in [('image',file_mean),('child',person_mean),('gap',gap)]:
                    spread(row,key,xx)
                measures.append(row)
                if t==1:
                    rec[metric+'_image']=file_mean[0]
                    rec[metric+'_child']=person_mean[0]
        reg.append(rec)
    df=pd.DataFrame(reg)
    res=pd.DataFrame(measures)
    df.to_csv(ROOT/'scan_registry.csv',index=False)
    res.to_csv(ROOT/'scan_estimates.csv',index=False)
    print(df.round(5).to_string(index=False))
    print(res[(res.group=='All')|(res.threshold==1)].round(3).to_string(index=False))
    assert np.isclose(df.iloc[0].centre_child,100*m.mean(axis=0)[CT].sum())


if __name__=='__main__':
    run(Path(sys.argv[1]))
