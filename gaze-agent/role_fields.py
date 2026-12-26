"""Exploratory field separation on saved paired requests. No model selection or fitting."""
import pandas as pd
from context_order import cases
from contrast import make


def run():
    base=pd.read_csv('tables/contrast_items.csv')
    ctrl=make()
    d=pd.read_csv('tables/order_items.csv')
    assert d.question.tolist()==[r['question'] for r in cases()]
    assert base.question.tolist()==[r['question'] for r in ctrl]
    assert set(d.pair)=={'AB','CD','FG','IJ','LM'}
    # The generator supplies the field assignment. Never infer it from the correct answer.
    plain=base.loc[d.parent.to_numpy()-1].reset_index(drop=True)
    assert plain.kind.eq('alone').all()
    assert plain.study.equals(d.study) and plain.gold.equals(d.gold)
    assert plain.question.nunique()==50
    for v,w in zip(d.itertuples(),plain.itertuples()):
        lead,first,last=v.question[:-1].split('. ')
        request,background=(first,last) if v.position=='first' else (last,first)
        assert lead+'. '+request+'.'==w.question
        assert background.startswith(('Omit the ','I already have the '))
    d['field']=plain.app
    d['prompt']=plain.item
    d['context_field']=d.groupby('block').field.transform(lambda a:a.iloc[::-1].to_numpy())
    assert d.groupby('block').size().eq(2).all()
    # Test the cost of a mistaken target field at the level of a whole contrast and scope.
    d['family']=d.study+'-'+d.pair+'-'+d.gold.str[1]
    assert d.family.nunique()==25 and d.groupby('family').size().eq(8).all()
    rows=[]
    for label,q in [('all',d),*d.groupby('pair')]:
        u=q.assign(before=q.app.eq(q.gold),after=q.field.eq(q.gold),mistake=q.context_field.eq(q.gold))
        rows.append(dict(group=label,n=len(q),unique_fields=q.prompt.nunique(),
            unique_pairs=q.family.nunique(),intact=int(u.before.sum()),separated=int(u.after.sum()),
            inverted=int(u.mistake.sum()),gain=int((~u.before&u.after).sum()),loss=int((u.before&~u.after).sum())))
    df=pd.DataFrame(rows)
    df.to_csv('tables/field_controls.csv',index=False)
    print(df.to_string(index=False))
    z=df.iloc[0]
    assert z.separated!=z.inverted
    print('break-even field error rate',(z.separated-z.intact)/(z.separated-z.inverted))
    flags=[]
    for i,g in d.groupby('family'):
        flags.append(dict(family=i,correct=g.app.eq(g.gold).sum(),total=len(g),
              repeated=g.groupby('block').app.nunique().eq(1).sum(),
              same_value=int((g.app.ne(g.gold)&g.numeric.eq(1)).sum()),
              unreachable=int(g.reachable.eq(0).sum())))
    fg=pd.DataFrame(flags)
    fg['omit_accuracy']=(z.intact-fg.correct)/(z.n-fg.total)
    fg.to_csv('tables/role_families.csv',index=False)
    print('omit-one contrast and scope',fg.omit_accuracy.min(),fg.omit_accuracy.max())
    print('ten targets per contrast, leave one out',(z.intact-df.iloc[1:].intact)/(z.n-df.iloc[1:].n))


if __name__=='__main__':
    run()
