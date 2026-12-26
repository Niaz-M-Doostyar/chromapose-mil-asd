"""Post hoc paired policy comparisons on frozen synthetic queries. No inference or child data.

Requires tables/final_calls.csv (confirm_eval.py score or the source-data archive).
The stored predictions are used as observations, never as targets for the new classifiers.
"""
from pathlib import Path
import random
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from policy_schema import read, TOOLS
from influence import choices
from intent import choose
from model_first import check
from typed_policy import partner, normalize
from expand import normal, expanded

POLICIES = {'rules': choose, 'model': check}
SYSTEMS = ['early', 'replay', 'nearest', 'logistic']
ROOT = Path('tables')


def training(frame):
    """Reconstruct both training phases from prompts and stored development errors."""
    pool = sum((read(f'prompts/{name}.jsonl') for name in
                ['challenge', 'paraphrases', 'new', 'fresh']), [])
    d = frame[(frame.method == 'expanded') &
              frame['sample'].isin(['earlier', 'unsupported', 'draw1'])].sort_values('item')
    assert list(d.item) == list(range(859))
    assert [r['gold'] for r in pool] == d.gold.tolist()
    hard = [r for r, z in zip(pool, d.call) if r['gold'] != z]
    base = expanded()
    rng = random.Random(8404)
    second = pool + hard + hard + rng.sample(base, 1008)
    for op, name in TOOLS.items():
        if op in 'NX':
            continue
        name = (name.replace('face','left').replace('object','right')
                .replace('visits','blocks').replace('visit','block')
                .replace('and partner role','and two trial blocks'))
        for context in ['', 'In the iCatcher+ study, ', 'For left and right looking, ',
                        'Comparing the two infant trial blocks, ']:
            for verb in ['please give the ', 'find the ', 'what is the ', 'report the ']:
                second.append(dict(study='tokyo', question=context+verb+name+'?', gold=op+'0'))
    rng.shuffle(second)
    assert len(hard) == 189 and len(base) == 2544 and len(second) == 2453
    if all(Path('private/'+k+'.jsonl').exists() for k in ('expanded', 'fresh-4401')):
        from adapt import replay
        assert second == replay()
    return base + second


def lexical(rows, test):
    """Match the training text pool and use the same role parser for both controls."""
    def texts(items):
        return [r['study']+' '+r['question'] for r in items]
    xs, xt = [], []
    for analyzer, ngrams in [('word', (1, 2)), ('char_wb', (3, 5))]:
        v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, norm='l2')
        xs.append(v.fit_transform(texts(rows)))
        xt.append(v.transform(texts(test)))
    x = hstack(xs, format='csr') / np.sqrt(2)
    t = hstack(xt, format='csr') / np.sqrt(2)
    y = np.array([r['gold'][0] for r in rows])
    sims = (t @ x.T).toarray()
    nearest = y[sims.argmax(axis=1)]
    with threadpool_limits(limits=1):
        lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-6)
        lr.fit(x, y)
        assert max(lr.n_iter_) < 1000
        logistic = lr.predict(t)
    def label(r, op):
        role = partner(normalize(r['question']), r['study'])
        if op == 'X':
            return 'X0'
        return op + (role if role is not None else '0')
    return [dict(nearest=label(r,a), logistic=label(r,b), similarity=float(s))
            for r, a, b, s in zip(test, nearest, logistic, sims.max(axis=1))]


def paired(frame):
    rows = training(frame)
    seen = {normal(r['question']) for r in rows}
    draws = {k:read('prompts/'+name+'.jsonl') for k,name in
             [('draw2','replicate'), ('draw3','confirm')]}
    assert all(len(v)==220 for v in draws.values())
    tests = sum(draws.values(), [])
    # Fit once, with no labels or vocabulary from either evaluation draw.
    controls = iter(lexical(rows, [{k:r[k] for k in ('study','question')} for r in tests]))
    seen_eval = set()
    out = []
    for name, requests in draws.items():
        saved = frame[frame['sample']==name].pivot(index='item', columns='method', values='call')
        references = frame[(frame['sample']==name) & (frame.method=='app')].sort_values('item')
        assert references.gold.tolist() == [r['gold'] for r in requests]
        for i,r in enumerate(requests):
            q = {k:r[k] for k in ('study','question')}
            y = r['gold']
            z = next(controls)
            z.update(early=saved.loc[i,'expanded'], replay=saved.loc[i,'replay'])
            line = dict(draw=name, item=i, study=q['study'], op=y[0], gold=y,
                        novel=int(normal(q['question']) not in seen | seen_eval), **z)
            messages = choices(q)
            for p,fn in POLICIES.items():
                mapping = {m:fn(q,m)[0] for m in messages}
                outputs = set(mapping.values())
                line[p+'_fixed'] = int(len(outputs)==1)
                line[p+'_floor'] = int(outputs=={y})
                line[p+'_ceiling'] = int(y in outputs)
                line[p+'_null'] = mapping['X0']
                for a in SYSTEMS:
                    line[p+'_'+a] = mapping[z[a]]
            assert line['rules_early']==saved.loc[i,'intermediate']
            assert line['model_replay']==saved.loc[i,'app']
            out.append(line)
        seen_eval.update(normal(q['question']) for q in requests)
    return pd.DataFrame(out)


def summarise(items):
    results, contrasts, families = [], [], []
    for name, g in items.groupby('draw'):
        for subset, select in [('all',np.ones(len(g),bool)), ('asd',g.study=='asd'),
                               ('tokyo',g.study=='tokyo'), ('novel',g.novel==1)]:
            d = g[select]
            n = len(d)
            terms = {}
            for p in ['raw', 'rules', 'model']:
                for a in (SYSTEMS if p=='raw' else SYSTEMS+['null']):
                    key = a if p=='raw' else p+'_'+a
                    ok = (d[key] == d.gold).astype(int)
                    terms[key] = ok
                    withheld = d[key].isin(['X0','--']) | ((d.study=='tokyo') & (d[key]=='N0'))
                    info = dict(draw=name, subset=subset, policy=p, proposal=a, n=n,
                                correct=int(ok.sum()), wrong=int(n-ok.sum()-withheld.sum()),
                                withheld=int(withheld.sum()))
                    if p!='raw':
                        for bound in ['fixed','floor','ceiling']:
                            info[bound] = int(d[p+'_'+bound].sum())
                        assert info['floor'] <= info['correct'] <= info['ceiling']
                    results.append(info)
            effects = {
                'proposal gain':terms['replay']-terms['early'],
                'replay under rules':terms['rules_replay']-terms['rules_early'],
                'replay under model':terms['model_replay']-terms['model_early'],
                'policy at early':terms['model_early']-terms['rules_early'],
                'policy at replay':terms['model_replay']-terms['rules_replay'],
                'replay minus logistic, model policy':terms['model_replay']-terms['model_logistic'],
                'replay minus nearest, model policy':terms['model_replay']-terms['model_nearest'],
                'replay minus logistic, raw':terms['replay']-terms['logistic'],
                'replay minus nearest, raw':terms['replay']-terms['nearest']}
            effects['interaction'] = effects['replay under model'] - effects['replay under rules']
            assert effects['interaction'].equals(effects['policy at replay']-effects['policy at early'])
            # Pair methods within each question. Carry both studies together
            # for a letter and preserve the original denominator in every block.
            sums = pd.DataFrame({'n':np.ones(n,dtype=int), **effects}, index=d.index).groupby(d.op).sum()
            for k, v in sums.iterrows():
                families.append(dict(draw=name, subset=subset, op=k, **v.to_dict()))
            blocks = sums.to_numpy()
            rng = np.random.default_rng(51811)
            idx = rng.integers(len(blocks),size=(20000,len(blocks)))
            boot = blocks[idx].sum(axis=1)
            delete = blocks.sum(axis=0) - blocks
            for j, (key, values) in enumerate(effects.items(),1):
                lo,hi = np.percentile(100*boot[:,j]/boot[:,0], [2.5,97.5])
                dels = 100*delete[:,j]/delete[:,0]
                contrasts.append(dict(draw=name, subset=subset, contrast=key, n=n,
                    positive=int((values>0).sum()), negative=int((values<0).sum()),
                    net=int(values.sum()), points=100*values.mean(), low=lo, high=hi,
                    omit_min=dels.min(), omit_max=dels.max(), positive_families=int((blocks[:,j]>0).sum()),
                    negative_families=int((blocks[:,j]<0).sum()), families=len(sums)))
    return pd.DataFrame(results), pd.DataFrame(contrasts), pd.DataFrame(families)


def run():
    items = paired(pd.read_csv(ROOT/'final_calls.csv'))
    totals, effects, families = summarise(items)
    for name,table in zip(['items','totals','effects','families'], [items, totals, effects, families]):
        table.to_csv(ROOT/f'crossed_{name}.csv',index=False,float_format='%.8f')
    print(totals[totals.subset=='all'].to_string(index=False))
    print(effects[(effects['draw']=='draw3')&(effects.subset=='all')].round(2).to_string(index=False))


if __name__=='__main__':
    run()
