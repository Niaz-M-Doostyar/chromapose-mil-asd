"""Reconcile the aggregate block comparisons with the original and refitted results."""
from pathlib import Path
import numpy as np
import pandas as pd

T = Path('tables')


def same(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)


def verify():
    features = pd.read_csv(T/'feature_blocks.csv')
    raw = pd.read_csv(T/'rgb_blocks.csv')
    bootstrap = pd.read_csv(T/'refit_bootstrap.csv').set_index('encoder')
    base = pd.read_csv(T/'scaling.csv').query("dataset in ['IPN','KTH','Weizmann'] and r==8")
    inputs = pd.read_csv(T/'input_scaling.csv').query("dataset in ['IPN','KTH','Weizmann'] and r==2")
    assert len(features)==18 and len(raw)==3 and len(bootstrap)==2
    assert features.groupby(['transform','dataset','encoder']).size().eq(1).all()
    assert features.zeros.eq(0).all()
    d = features[features['transform']=='original']
    assert d.clips.sum()*4==5244
    same(features.one_loss,features.updated_block_loss)
    same(features.updated_disagree,0)
    unit = features[features['transform']=='unit']
    same(unit.free_contrast,0)
    same(unit.block_contrast,0)
    same(unit.frozen_disagree,0)
    for result in [features,raw]:
        same(result.one_loss,result.one_o-result.one_u)
        same(result.interaction,result.free_contrast-result.block_contrast)
        for k in ['block','free']:
            same(result[k+'_contrast'],result['updated_'+k+'_loss']-result['frozen_'+k+'_loss'])
            for p in ['updated','frozen']:
                same(result[p+'_'+k+'_loss'],result[p+'_o']-result[p+'_'+k])
        for k in result:
            if k.endswith('_lo'):
                assert (result[k]<=result[k[:-3]+'_hi']).all()
    pairs = d.merge(base,on=['dataset','encoder','r','people','clips'],validate='one_to_one')
    assert len(pairs)==9
    for p in ['updated','frozen']:
        same(pairs[p+'_o_x'],pairs[p+'_o_y'])
    assert raw.clips.sum()==421 and raw.people.sum()==25
    assert raw.query("dataset=='IPN'").clips.item()==112
    paired=raw[raw.dataset!='IPN'].merge(inputs,on=['dataset','r','people','clips'],validate='one_to_one')
    assert len(paired)==2
    for p in ['updated','frozen']:
        same(paired[p+'_free_loss'],paired[p+'_loss'])
    ref = d.query("dataset=='IPN' and encoder=='mobile'").iloc[0]
    same([ref.free_contrast,ref.block_contrast,ref.interaction],[166/512,30/512,136/512])
    for name,r in [('mobile',base.query("dataset=='IPN' and encoder=='mobile'").iloc[0]),
                   ('swin',inputs.query("dataset=='IPN'").iloc[0])]:
        z=bootstrap.loc[name]
        same([z.updated,z.frozen,z.contrast],[r.updated_loss,r.frozen_loss,r.delta_loss])
        assert z.draws==2000 and 0<=z.reversal<=z.positive<=z.draws and z.seed==64209
        for k in ['updated','frozen','contrast']:
            assert z[k+'_lo']<=z[k+'_median']<=z[k+'_hi']
    assert bootstrap.loc['mobile','reversal']==1977 and bootstrap.loc['swin','reversal']==954
    last = pd.read_csv(T/'refit_blocks.csv').set_index('dataset')
    assert set(last.index)=={'KTH','IPN'}
    same(last.estimate,raw.set_index('dataset').loc[last.index,'interaction'])
    assert (last.draws==2000).all() and (last.lo<=last['median']).all()
    assert (last['median']<=last.hi).all() and (last.positive_draws<=last.draws).all()
    assert last.loc['KTH','test']==9 and last.loc['IPN','test']==7
    print('PASS. Block controls, 8,000 refits and original comparisons reconcile.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    verify()
