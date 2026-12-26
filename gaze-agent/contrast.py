"""Construct matched requests, feed only text and study to the frozen adapter, then score."""
from pathlib import Path
import sys
from policy_schema import ROLES, read, write

CONTRASTS = ('AB','CD','FG','IJ','LM')


def make():
    rows = []
    settings = [('asd', str(i), 'Use the matched 12- and 24-month observations for '+v+'.')
                for i,v in enumerate(ROLES)]
    settings += [('tokyo','0','Use both trial blocks in the iCatcher+ study.')]
    for study,scope,preamble in settings:
        a,b = ('face','object') if study=='asd' else ('left','right')
        terms = {
            'A':'number of distinct children with matched observations',
            'B':'number of matched observation pairs',
            'C':'percentage of pairs with gaze shares totalling more than 100% at either time',
            'D':'percentage of pairs for which no feasible correction can guarantee non-increasing error at both times and in the change for every feasible reference',
            'F':f'mean change in the manually coded {a} share',
            'G':f'mean change in the original automated {a} share',
            'I':f'mean change in the manually coded {b} share',
            'J':f'mean change in the original automated {b} share',
            'L':'mean sum of squared errors in the two changes from the original automated estimates',
            'M':'reduction in joint mean squared change error after projection, original loss minus projected loss'}
        for pair in CONTRASTS:
            for position in ('first','last'):
                for target,foil in [pair,pair[::-1]]:
                    if position=='first':
                        request = 'Please report the '+terms[target]+' for this comparison.'
                        context = 'Ignore the '+terms[foil]+' for now.'
                        full = request+' '+context
                    else:
                        request = 'Please give me the '+terms[target]+' for this analysis.'
                        context = 'I already have the '+terms[foil]+' for this sample.'
                        full = context+' '+request
                    for kind,s in [('alone',request), ('both',full)]:
                        rows.append(dict(study=study, question=preamble+' '+s, gold=target+scope,
                            foil=foil+scope, position=position, pair=pair, kind=kind))
    assert len(rows)==len({r['question'] for r in rows})==200
    return rows


def infer():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx_lm.utils import dequantize_model
    from llm import policy, route
    model, tok = policy(8404)
    model = dequantize_model(model)
    model.set_dtype(mx.float32)
    model.eval()
    mx.eval(model.parameters())
    qs = [dict(study=r['study'],question=r['question']) for r in make()]
    out = []
    for i in range(0,len(qs),4):
        out.extend(route(model,tok,qs[i:i+4]))
        print('CPU predictions',len(out),flush=True)
    write('private/contrast-8404.jsonl',out)


def score():
    import pandas as pd
    from collections import Counter
    from sklearn.feature_extraction.text import TfidfVectorizer
    from crossed import training, lexical, ROOT
    from wording import definitions
    from expand import normal
    from intent import choose
    from model_first import check
    from agent import registry
    from influence import choices
    gold = make()
    reg = registry()
    training_rows = training(pd.read_csv(ROOT/'final_calls.csv'))
    assert not ({normal(x['question']) for x in training_rows} &
                {normal(x['question']) for x in gold})
    inputs = [dict(study=r['study'],question=r['question']) for r in gold]
    for analyzer,ng in [('word',(1,2)),('char_wb',(3,5))]:
        tokenize = TfidfVectorizer(analyzer=analyzer,ngram_range=ng).build_analyzer()
        for i in range(1,len(inputs),4):
            assert Counter(tokenize(inputs[i]['question']))==Counter(tokenize(inputs[i+2]['question']))
    ctrl = lexical(training_rows,inputs)
    schema = definitions(inputs)
    if Path('private/contrast-8404.jsonl').is_file():
        calls = [r['call'] for r in read('private/contrast-8404.jsonl')]
    else:
        # Recompute all decisions from the CPU proposals in the source archive.
        items = pd.read_csv(ROOT/'contrast_items.csv')
        assert items.question.tolist()==[r['question'] for r in gold]
        calls = items.replay.tolist()
    assert len(calls)==len(inputs)
    data = []
    for i,(r,q,z,model,desc) in enumerate(zip(gold,inputs,ctrl,calls,schema)):
        assert model in choices(q)
        study = r['study']
        assert (study,r['gold']) in reg and (study,r['foil']) in reg
        line = dict(item=i,block=i//4,**r,description=desc,logistic=z['logistic'],
                    replay=model,rules=choose(q,model)[0],app=check(q,model)[0],
                    app_logistic=check(q,z['logistic'])[0])
        data.append(line)
    df = pd.DataFrame(data)
    df.to_csv(ROOT/'contrast_items.csv',index=False)
    totals = []
    def display(study,c):
        if (study,c) not in reg:
            return None
        item = reg[study,c]
        return (item['unit'],round(float(item['value']),2))
    for kind,g in df.groupby('kind'):
        groups = [('all',g)]
        for col in ('study','position','pair'):
            groups.extend(g.groupby(col))
        for subset,d in groups:
            for model in ['description','logistic','replay','rules','app','app_logistic']:
                exact = (d[model]==d.gold)
                withheld = sum((s,k) not in reg for s,k in zip(d.study,d[model]))
                n_correct = int(exact.sum())
                numeric = sum(display(s,k)==display(s,gold) for s,k,gold in zip(d.study,d[model],d.gold))
                pairs = exact.groupby(d.block).agg(['sum','size'])
                assert (pairs['size']==2).all()
                matched = int((pairs['sum']==2).sum())
                invariant = int((d.groupby('block')[model].nunique()==1).sum())
                if kind=='both' and model in ('logistic','description'):
                    assert invariant==len(pairs) and matched==0
                totals.append(dict(kind=kind,subset=subset,method=model,n=len(d),correct=n_correct,
                    wrong=len(d)-n_correct-withheld,withheld=withheld,foil=int((d[model]==d.foil).sum()),
                    numeric=numeric,pairs=len(pairs),both_correct=matched,same_call=invariant))
    t = pd.DataFrame(totals)
    t.to_csv(ROOT/'contrast_totals.csv',index=False)
    print(t[(t.subset=='all')|((t.method=='app')&(t.kind=='both'))].to_string(index=False))


if __name__=='__main__':
    {'infer':infer,'score':score}[sys.argv[1]]()
