"""Post-hoc challenge audit and complete runtime replay, offline."""
import numpy as np
import pandas as pd
from policy_schema import read
from agent import outcome,registry
def run():
    rows=read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')+read('prompts/new.jsonl')
    tr=pd.read_csv('tables/extension_trace.csv')
    z=tr.pivot(index='item',columns='model',values='call')
    com=pd.read_csv('tables/committee_trace.csv')
    verdicts=com.loc[com.method=='Unanimity'].sort_values('item')
    reg=registry()
    for n,r in enumerate(rows):
        ans=outcome(r,z.loc[n,'LoRA'],z.loc[n,'LoRA2'],reg)
        assert ans.get('call',{'clarify':'--','unsupported':'X0'}.get(ans['status']))==verdicts.iloc[n].call
    print('Replayed',len(rows),'requests against',len(reg),'records.')
    # Exclude entire stem families with ambiguous unit, source, sign or target wording.
    # Exploratory, specified after reading the writer output. Index each operation 1 to 5.
    omit={'C':[2,4],'E':[1,3,4,5],'F':[2,3,4,5],'I':[2,3,4,5],'J':[2,5],'K':[1,2,3,4,5],'L':[3],'M':[4]}
    labels=[]
    for k,row in enumerate(rows[-280:]):
        j=k//4%5+1;action=row['gold'][0]
        labels.append([len(rows)-280+k,action,j,int(j not in omit.get(action,[]))])
    check=pd.DataFrame(labels,columns=['item','action','stem','retain'])
    check.to_csv('tables/stem_audit.csv',index=False)
    selected=check[check.retain==1].item
    scores=[]
    for name,q in tr[tr.item.isin(selected)].groupby('model'):
        scores.append([name,len(q),q.correct.sum(),q.released.sum(),q.wrong.sum()])
    for name,q in com[com.item.isin(selected)].groupby('method'):
        scores.append([name,len(q),q.right.sum(),q.released.sum(),q.wrong.sum()])
    pd.DataFrame(scores,columns='model questions correct released wrong'.split()).to_csv('tables/restricted.csv',index=False)
    print(pd.read_csv('tables/restricted.csv').set_index('model').loc[['LoRA','Rules','ScopeOnly','Unanimity']])
    # Duplicate checks across all splits, after normalising punctuation, case and spaces.
    import re
    norm=lambda s:re.sub(r'[^a-z0-9]','',s.lower())
    a=[norm(r['question']) for r in read('prompts/train.jsonl')]
    for group in ['unseen wording','unseen combination','unsupported','transfer','paraphrase','new writer']:
        b=[norm(r['question']) for r in rows if r['set']==group]
        print(group,len(b),'unique',len(set(b)),'train overlaps',len(set(b)&set(a)))
if __name__=='__main__':run()
