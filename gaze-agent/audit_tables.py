"""Recompute paired outcomes, numerical coincidences and source substitutions from the traces."""
from pathlib import Path
import pandas as pd
from agent import registry

ROOT = Path('tables')


def evaluate(g, key, reg):
    def value(study, call):
        if (study,call) not in reg:
            return None
        r = reg[study,call]
        return r['unit'], round(float(r['value']),2)
    y = [value(s,k) for s,k in zip(g.study,g.gold)]
    z = [value(s,k) for s,k in zip(g.study,g[key])]
    assert all(v is not None for v in y)
    ok = g[key] == g.gold
    shown = [i==j for i,j in zip(y,z)]
    missing = pd.Series([v is None for v in z],index=g.index)
    blocks = g.groupby('block')
    assert (blocks.size()==2).all() and (blocks.gold.nunique()==2).all()
    same = g[key].mask(missing,'-').groupby(g.block).nunique()==1
    none = missing.groupby(g.block).all()
    exact_pair = ok.groupby(g.block).all()
    both_missed = (~ok).groupby(g.block).all()
    maximum = len(g)-int(same.sum()+none.sum())
    assert ok.sum()<=maximum
    assert ok.sum()==len(blocks)+exact_pair.sum()-both_missed.sum()
    return dict(n=len(g), correct=int(ok.sum()),wrong=int((~ok & ~missing).sum()),
                withheld=int(missing.sum()),numeric=sum(shown),hidden=int(sum(shown)-ok.sum()),
                pairs=len(blocks),both_correct=int(exact_pair.sum()),both_missed=int(both_missed.sum()),
                same_output=int(same.sum()),both_withheld=int(none.sum()),pair_bound=maximum)


def run():
    reg = registry()
    orig = pd.read_csv(ROOT/'contrast_items.csv')
    second = pd.read_csv(ROOT/'order_items.csv')
    assert (second.app.str[1]==second.gold.str[1]).all()
    assert ((second.app==second.gold)|(second.app==second.foil)).all()
    assert (second.app==second.replay).all()
    summary = []
    for group, data in [('alone',orig[orig.kind=='alone']),('context',orig[orig.kind=='both']),
                        ('followup',second)]:
        for label,g in [('all',data),*data.groupby('pair'),*data.groupby('study')]:
            for method in (['app','replay'] if group=='followup' else
                           ['description','logistic','replay','rules','app','app_logistic']):
                summary.append(dict(group=group,subset=label,method=method,**evaluate(g,method,reg)))
    table = pd.DataFrame(summary)
    table.to_csv(ROOT/'audit_pairs.csv',index=False)
    print(table[(table.method=='app')&((table.subset=='all')|(table.group=='followup'))].to_string(index=False))
    wrong = second[second.app!=second.gold]
    swaps = []
    for (study,gold,actual),g in wrong.groupby(['study','gold','app']):
        a,b = reg[study,gold],reg[study,actual]
        assert a['unit']==b['unit'] and a['scope']==b['scope']
        x,y = float(a['value']),float(b['value'])
        swaps.append(dict(study=study,scope=a['scope'],gold=gold,call=actual,occurrences=len(g),
                          unit=a['unit'],requested=x,returned=y,difference=y-x,hidden=int(round(x,2)==round(y,2))))
    swaps = pd.DataFrame(swaps)
    swaps.to_csv(ROOT/'audit_substitutions.csv',index=False,float_format='%.10f')
    assert swaps.occurrences.sum()==len(wrong)
    assert (swaps.occurrences*swaps.hidden).sum()==second.numeric.sum()-(second.app==second.gold).sum()
    print('Substitutions by study and scope',len(swaps))


if __name__=='__main__':
    run()
