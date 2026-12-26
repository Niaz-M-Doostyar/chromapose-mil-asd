"""Secondary controls for reuse of the operation definitions in generated text."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from policy_schema import TOOLS, read
from typed_policy import partner, normalize
from expand import expanded, normal
from crossed import lexical, ROOT


def definitions(qs):
    """One schema description per valid operation. No training or test questions in IDF."""
    out = {}
    for domain in ('asd','tokyo'):
        vocab = {k:s for k,s in TOOLS.items() if not (domain=='tokyo' and k=='N')}
        if domain=='tokyo':
            vocab = {k:s.replace('face','left').replace('object','right').replace('visits','blocks')
                     .replace('visit','block').replace('and partner role','and two trial blocks')
                     .replace('partner','trial') for k,s in vocab.items()}
        ix = [i for i,q in enumerate(qs) if q['study']==domain]
        text = [qs[i]['question'] for i in ix]
        similarities = []
        for analyzer, ngrams in [('word',(1,2)), ('char_wb',(3,5))]:
            vec = TfidfVectorizer(analyzer=analyzer,ngram_range=ngrams,norm='l2')
            ref = vec.fit_transform(vocab.values())
            similarities.append((vec.transform(text) @ ref.T).toarray())
        for i, scores in zip(ix, np.mean(similarities,axis=0)):
            q = qs[i]
            op = list(vocab)[scores.argmax()]
            role = partner(normalize(q['question']), q['study'])
            out[i] = 'X0' if op=='X' else op + (role or '0')
    return [out[i] for i in range(len(qs))]


def run():
    frame = pd.read_csv(ROOT/'final_calls.csv')
    base = expanded()
    used = {normal(r['question']) for r in base}
    held = []
    for draw, source in [('earlier','challenge'),('earlier','paraphrases'),('earlier','new'),
                         ('draw1','fresh'),('draw2','replicate'),('draw3','confirm')]:
        for i,q in enumerate(read('prompts/'+source+'.jsonl')):
            if q['gold']=='X0':
                continue
            held.append(dict(source=source, item=i, draw=draw, **q))
    inputs = [{k:q[k] for k in ('study','question')} for q in held]
    schema = definitions(inputs)
    controls = lexical(base,inputs)
    pred = frame[(frame.method=='expanded')&(frame['sample']!='unsupported')]
    order = ['earlier','draw1','draw2','draw3']
    saved = pd.concat([pred[pred['sample']==s].sort_values('item') for s in order])
    assert saved.gold.tolist()==[r['gold'] for r in held]
    assert saved.study.tolist()==[r['study'] for r in held]
    entries = []
    for q,code,s,c in zip(held,saved.call,schema,controls):
        role = partner(normalize(q['question']),q['study'])
        fixed = 'X0' if code=='X0' else code[0]+(role or '0')
        entries.append(dict(source=q['source'],item=q['item'],study=q['study'],
            op=q['gold'][0],gold=q['gold'],seen=int(normal(q['question']) in used),
            description=s,expanded_raw=code,expanded_role=fixed,**c))
    rows = pd.DataFrame(entries)
    rows.to_csv(ROOT/'wording_items.csv',index=False,float_format='%.8f')
    totals = []
    for (source,study),g in rows.groupby(['source','study'],sort=False):
        totals.append(dict(source=source, study=study, n=len(g), repeats=int(g.seen.sum()),
            **{k:int((g[k]==g.gold).sum()) for k in
               ['description','expanded_raw','expanded_role','logistic','nearest']}))
    summary = pd.DataFrame(totals)
    summary.to_csv(ROOT/'wording_totals.csv',index=False)
    print(summary.to_string(index=False))


if __name__=='__main__':
    run()
