"""Cross-check the source partitions and hybrid feature fields in the metadata archive."""
import sys,numpy as np,pandas as pd,tarfile,io
from pathlib import Path
from prepare import archive
root=Path(sys.argv[1])
with tarfile.open(archive(root,'metadata')) as t:
    payload={f.name.lstrip('./'):t.extractfile(f).read() for f in t if f.isfile()}
def panel(name):
    return pd.concat([pd.read_csv(io.BytesIO(payload['aggregate/hj_'+s+'_'+name+'_Aggregated.csv'])).assign(source=s) for s in ['asdtrain','test']]).set_index('filename')
b=panel('FOSV')
ref=panel('G')
out=[]
for col,k in zip(['lookface','lookobject','smile','vocal'],'FOSV'):
    alt=panel(k)
    rows=alt.index.intersection(b.index)
    for v in ['prop','rate']:
        key=col+'_'+v
        out.append([key,len(rows),int(np.isclose(b.loc[rows,key],alt.loc[rows,key],rtol=0,atol=1e-10).sum()),int(np.isclose(b.loc[rows,key],ref.loc[rows,key],rtol=0,atol=1e-10).sum())])
d=pd.DataFrame(out,columns='measure shared same_as_detector same_as_human'.split())
d.to_csv('tables/detector_checks.csv',index=False)
print(d.to_string(index=False))
