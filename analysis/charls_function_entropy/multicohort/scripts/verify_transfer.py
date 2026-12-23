"""Verify exported two-year gains, within-count slopes and development separation."""
import itertools
import json
import compare as c
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def same_parameters(left,right,path=()):
    if isinstance(left,dict):
        assert set(left)==set(right), path
        for key in left:
            same_parameters(left[key],right[key],path+(key,))
    elif isinstance(left,(list,tuple)):
        assert len(left)==len(right),path
        for j,(a,b) in enumerate(zip(left,right)):
            same_parameters(a,b,path+(j,))
    elif isinstance(left,(float,int)):
        assert np.isclose(left,right,rtol=1e-9,atol=1e-10), (path,left,right)
    else:
        assert left==right,(path,left,right)


def observed_pairs(panel,kset,clinical,china=False):
    p=c.prep(panel,kset,clinical)
    assert (p.code.eq(-1)==p[kset].isna().any(axis=1)).all()
    if clinical:
        assert (p.adl.eq(-1)==p[c.FIVE].isna().any(axis=1)).all()
    return c.pair_data(p,china)[0]


def verify():
    forms=(('mobility6',c.SIX,'CHARLS',['HRS','ELSA','SHARE','MHAS']),
           ('assistance4',c.HELP,'CHARLS_help',['KLoSA']))
    rows=[]
    for battery,nodes,src,names in forms:
        clinical=battery=='mobility6'
        k=len(nodes)
        bits=np.array(list(itertools.product([0,1],repeat=k)),dtype=int)
        models=json.loads((c.RESULT/f'models_{battery}.json').read_text(encoding='utf8'))
        fit=models['2'];net=fit['network']
        source=c.load(src)
        assert (source.groupby('id').split.nunique()==1).all(),(src,'person crosses CHARLS split')
        cs=observed_pairs(source,nodes,clinical,True)
        for h,(a,b) in c.DEV.items():
            zs=cs[h].query('a==@a and b==@b and split=="train"')
            train=c.endpoint(zs,'turn').reset_index(drop=True)
            adl=c.endpoint(zs,'clin').reset_index(drop=True) if clinical else train.iloc[:0]
            # The development sample alone must reproduce all stored parameters.
            retrained=c.train(train,adl,nodes,True)
            same_parameters(retrained,models[str(h)],(battery,h))
        # Independent exact enumeration of the conditional pairwise probability.
        logit=np.zeros((len(bits),len(bits)))
        for i,x in enumerate(bits):
            for j,y in enumerate(bits):
                logit[i,j]=np.dot(net['intercept']+x*np.array(net['autoregression']),y)+sum(
                    net['edges'][a][b]*y[a]*y[b] for a,b in itertools.combinations(range(k),2))
        logp=logit-logsumexp(logit,axis=1,keepdims=True)
        hval=-(np.exp(logp)*logp).sum(axis=1)/(k*np.log(2))
        saved=pd.read_csv(c.RESULT/f'{battery}_performance.csv')
        uncert=pd.read_csv(c.RESULT/f'{battery}_uncertainty.csv')
        for name in names:
            pop=c.load(name)
            if name=='HRS':
                pop=pop[pop.wave.ne(14)]
            groups=observed_pairs(pop,nodes,clinical)
            for horizon,z in groups.items():
                uniontrain,uniontest=set(),set()
                for kind in (['turn','clin'] if clinical else ['turn']):
                    z1=c.endpoint(z,kind).reset_index(drop=True)
                    assert z1.id.is_unique
                    trainmask=(c.strata(z1.cluster,'split_local')%10).lt(7)
                    uniontrain.update(z1.loc[trainmask,'cluster'])
                    uniontest.update(z1.loc[~trainmask,'cluster'])
                    if horizon!=2:
                        continue
                    z1['count']=bits[z1.code.to_numpy()].sum(axis=1)
                    z1['H']=hval[z1.code.to_numpy()]
                    target='turnover' if kind=='turn' else 'selfcare'
                    m=saved.query('h==2 and cohort==@name and endpoint==@target and evaluation=="external"').iloc[0]
                    y=((bits[z1.code]!=bits[z1.future]).sum(axis=1) if kind=='turn' else (z1.fadl.to_numpy()>0))
                    f=fit['turn' if kind=='turn' else 'clinical']
                    predictions=c.predictions(z1,{j:f[j] for j in ('M0','M1')},k,kind=='clin')
                    gain=np.mean((y-predictions['M0'])**2-(y-predictions['M1'])**2)
                    assert int(m.n)==len(z1) and np.isclose(gain,m.gain,rtol=1e-9,atol=1e-12)
                    slope=np.nan
                    if kind=='turn':
                        surprise=-logp[z1.code,z1.future]/(k*np.log(2))
                        X=np.column_stack([pd.get_dummies(z1['count']).to_numpy(float),z1.H])
                        slope=np.linalg.lstsq(X,surprise,rcond=None)[0][-1]
                        check=uncert.query('h==2 and cohort==@name and evaluation=="external"').iloc[0]
                        assert np.isclose(slope,check.within_count_slope,rtol=1e-9,atol=1e-12)
                    rows.append(dict(cohort=name,battery=battery,h=horizon,endpoint=target,
                                     n=len(z1),gain=gain,within_count_slope=slope))
                assert not uniontrain.intersection(uniontest),(battery,name,horizon,'overlapping local households')
    out=pd.DataFrame(rows)
    out.to_csv(c.RESULT/'verification_2y.csv',index=False)
    print(out.to_string(index=False))


if __name__=='__main__':
    verify()
