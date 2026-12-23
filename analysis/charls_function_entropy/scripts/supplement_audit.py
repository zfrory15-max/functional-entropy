"""Audit questionnaire coding, missingness, cohort flow, and one-wave group distributions."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'charls_entropy_validation'
EXT=ROOT.parent/'charls_entropy_extension'
sys.path.insert(0,str(EXT/'scripts'))
import networks as net
YEARS=list(net.WAVES)
WINDOWS=[(2011,2013),(2013,2015),(2015,2018),(2011,2015),(2013,2018),(2011,2018)]
ITEMS=[f'item{i}' for i in range(9)]
GRADES=[f'mob_grade{i}' for i in range(9)]
NAMES=['慢跑约1公里','步行1公里','步行100米','久坐后起身','连续爬几层楼','弯腰、屈膝或蹲下','双臂举过肩','提举或搬运约10斤','捡起小硬币']
TAB=ROOT/'tables'
SEED=886021
HARM=next(net.DEFAULT_CACHE.glob('*H_CHARLS_D_Data.dta'))


def read(f):
    return pd.read_csv(f,dtype={'id':str,'community':str},low_memory=False)


def save(name,rows):
    TAB.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(TAB/f'supp_{name}.csv',index=False,encoding='utf-8-sig')


def source():
    panel=read(OLD/'data/panel.csv.gz')
    split=read(OLD/'data/community_split.csv')
    panel=panel.merge(split[['community','split']],on='community',validate='m:1')
    f=read(EXT/'data/features.csv.gz').query("domain=='mobility'")[['id','year','score','mobility_grade_sum','H',*ITEMS,*GRADES]]
    f=f.merge(panel,on=['id','year'],validate='1:1')
    assert f.groupby('id').community.nunique().max()==1 and f.age.ge(45).all()
    statuses=pd.read_stata(HARM,columns=['ID',*[f'r{i}iwstat' for i in range(1,5)]],convert_categoricals=False).set_index('ID')
    return panel,f,statuses


def flows(panel,f,stat):
    rows=[];basechar=[]; rows_s=[]
    for year in YEARS:
        p=panel.loc[panel.year.eq(year)&panel.age.ge(45)].copy()
        p['mobility_complete']=p.id.isin(f.loc[f.year.eq(year),'id'])
        for incl,g in p.groupby('mobility_complete'):
            basechar.append(describe(g,year,'baseline_complete' if incl else 'baseline_incomplete'))
    for yr,end in WINDOWS:
        for sp in ['train','test']:
            z=risk_set(yr,end,sp,panel,f,stat)
            counts=z.status.value_counts()
            rows.append(dict(year=yr,endyear=end,h=end-yr,split=sp,eligible=len(z),communities=z.community.nunique(),alive_confirmed_later=int(z.alive_confirmed_later.sum()),**{s:int(counts.get(s,0)) for s in ['observed','death','alive_missing_items','alive_no_interview','unknown']}))
            assert sum(counts)==len(z)
            for status,g in z.groupby('status'):
                basechar.append({**describe(g,yr,status),'endyear':end,'split':sp})
            for level,g in z.groupby(pd.cut(z.score,[-1,0,2,9],labels=['0','1–2','3–9']),observed=True):
                rows_s.append(dict(year=yr,endyear=end,split=sp,baseline_burden=level,n=len(g),
                                   observed=g.observed.sum(),dead=g.status.eq('death').sum(),
                                   unknown=g.status.eq('unknown').sum(),missing_alive=g.status.str.startswith('alive').sum()))
    save('flow',rows);save('selection',basechar);save('loss_by_burden',rows_s)


def describe(g,yr,label):
    return dict(year=yr,group=label,n=len(g),mean_age=g.age.mean(),sd_age=g.age.std(),women=g.sex.eq(0).sum(),rural=g.rural.eq(1).sum(),
                chronic_missing=g.chronic.isna().sum(),education_missing=g.education.isna().sum(),
                age45_59=g.age.lt(60).sum(),age60_74=g.age.between(60,74).sum(),age75=g.age.ge(75).sum(),
                score_mean=g.score.mean() if 'score' in g else np.nan)


def risk_set(yr,end,sp,panel,f,stat):
    z=f.loc[f.year.eq(yr)&f.split.eq(sp)].copy()
    next_complete=f.loc[f.year.eq(end),'id']
    next_present=panel.loc[panel.year.eq(end),'id']
    status=z.id.map(stat[f'r{YEARS.index(end)+1}iwstat'])
    later=panel.loc[panel.year.gt(end),'id']
    later_codes=[f'r{i}iwstat' for i in range(YEARS.index(end)+2,len(YEARS)+1)]
    later_alive=z.id.isin(later) | z.id.isin(stat.index[stat[later_codes].isin([1,4]).any(axis=1)])
    assert not (later_alive & status.isin([5,6])).any()
    z['alive_confirmed_later']=later_alive & ~status.isin([1,4,5,6]) & ~z.id.isin(next_present)
    z['observed']=z.id.isin(next_complete)
    z['status']=np.select([z.observed,status.isin([5,6]),status.eq(1)|z.id.isin(next_present),status.eq(4)|later_alive],['observed','death','alive_missing_items','alive_no_interview'],default='unknown')
    assert not (status.isin([5,6])&z.observed).any()
    return z


def audit(panel,f):
    colnames=['ID','ID_w1']+[f'r{i}{suffix}' for i in range(1,5) for suffix in net.MOBILITY]
    wide=pd.read_stata(HARM,columns=colnames,convert_categoricals=False,convert_missing=True)
    cross=wide[wide.ID_w1.ne('')].set_index('ID_w1').ID
    dictionary=[];abnormal=[];counts=[]
    for w,(yr,(prefix,_)) in enumerate(net.WAVES.items(),1):
        # Stata tagged missings distinguish design skips from unanswered questions.
        z=panel.loc[panel.year.eq(yr)&panel.age.ge(45),['id','age']].copy()
        h=wide.set_index('ID')[[f'r{w}{c}' for c in net.MOBILITY]].astype(str)
        h.columns=ITEMS
        z=z.join(h,on='id')
        raw=pd.read_stata(next(net.DEFAULT_CACHE.glob(prefix+'.dta')),columns=['ID',*net.DB],convert_categoricals=False)
        raw['id']=raw.ID.map(cross) if w==1 else raw.ID
        z=z.merge(raw[['id',*net.DB]],on='id',how='left',validate='1:1')
        for j,(db,item) in enumerate(zip(net.DB,ITEMS)):
            tag=z[item]
            dictionary.append(dict(year=yr,node=j+1,activity=NAMES[j],field=db,harmonized=f'r{w}{net.MOBILITY[j]}',eligible=len(z),
                raw_0_no= int(z[db].eq(1).sum()),raw_1_can=int(z[db].eq(2).sum()),raw_2_help=int(z[db].eq(3).sum()),raw_3_cannot=int(z[db].eq(4).sum()),
                raw_absent=int((~z[db].isin([1,2,3,4])).sum()),harmonized_observed=int(tag.isin(['0','1']).sum()),age_health_skip=int(tag.eq('.a').sum()),
                missing_tag_m=int(tag.eq('.m').sum()),other_unknown=int((~tag.isin(['0','1','.m','.a'])).sum()),
                resolved_no_from_skip=int((~z[db].isin([1,2,3,4])&tag.eq('0')).sum()),
                coding='raw 1/2/3/4 -> grades 0/1/2/3; grades >0 positive; only documented harmonized no->0 for absent grade'))
        g=f.loc[f.year.eq(yr)].merge(raw[['id',*net.DB[:3]]],on='id',validate='1:1')
        invalid=(g.item0<g.item1)|(g.item1<g.item2)
        counts.append(dict(year=yr,n=len(g),violating=int(invalid.sum()),agehealthy_all9=z[ITEMS].eq('.a').all(axis=1).sum(),
                     raw_walking_required_but_missing=((z.db001.isin([2,3,4]) & ~z.db002.isin([1,2,3,4])) |
                          (z.db002.isin([2,3,4]) & ~z.db003.isin([1,2,3,4]))).sum()))
        violations=g.loc[invalid,[*ITEMS[:3],*net.DB[:3]]].value_counts(dropna=False).rename('n').reset_index()
        for row in violations.to_dict('records'):abnormal.append(dict(year=yr,**row))
    save('nodes',dictionary);save('hierarchy',counts);save('hierarchy_patterns',abnormal)


def group_entropy(f):
    pooled=f.copy()
    pooled['stratum']=pd.cut(pooled.age,[44,59,74,np.inf],labels=['45-59','60-74','75+']).astype(str)+'_'+pooled.sex.astype(str)
    weights=pooled.stratum.value_counts(normalize=True).sort_index()
    quotas=np.floor(2000*weights).astype(int)
    quotas.loc[(2000*weights-quotas).nlargest(2000-quotas.sum()).index]+=1
    rng=np.random.default_rng(SEED)
    out=[]
    for yr,g in pooled.groupby('year'):
        sample=np.zeros((400,512),int)
        for s,quota in quotas.items():
            arr=net.state_code(g.loc[g.stratum.eq(s),ITEMS].to_numpy())
            freqs=np.bincount(arr,minlength=512)
            if quota: sample+=rng.multivariate_hypergeometric(freqs,int(quota),size=len(sample))
        prob=sample/2000
        norm=9*np.log(2)
        ent=-(prob*np.log(np.where(prob>0,prob,1))).sum(axis=1)/norm
        probs=np.bincount(net.state_code(g[ITEMS].to_numpy()),minlength=512)/len(g)
        out.append(dict(year=yr,n=len(g),age_sex_target='pooled_four_waves_complete_interviews',draw_n=2000,draws=len(sample),
                    standardized_group_entropy=ent.mean(),mc_se=ent.std(ddof=1)/np.sqrt(len(ent)),
                    crude_group_entropy=-(probs*np.log(np.where(probs>0,probs,1))).sum()/norm,
                    score_mean=g.score.mean(),score_variance=g.score.var(),mean_personal_H2=g.H.mean()))
    save('group_entropy',out)


def cross_sectional(f,foldmap):
    states=np.asarray(list(itertools.product((0,1),repeat=9)))
    ij=np.triu_indices(9,k=1)
    pair=states[:,ij[0]]*states[:,ij[1]]
    def fit(freq,common):
        K=1 if common else 4
        def objective(theta):
            fields=theta[:36].reshape(4,9)
            edges=theta[36:].reshape(K,36)
            logits=fields@states.T + edges@pair.T
            logp=logits-logsumexp(logits,axis=1,keepdims=True)
            delta=freq.sum(axis=1,keepdims=True)*np.exp(logp)-freq
            egrad=(delta@pair).sum(axis=0,keepdims=True) if common else delta@pair
            return -(freq*logp).sum()+.5*(edges**2).sum(), np.r_[(delta@states).ravel(),(egrad+edges).ravel()]
        fit=minimize(objective,np.zeros(36+K*36),method='L-BFGS-B',jac=True,options={'maxiter':2200,'ftol':1e-13,'gtol':1e-5,'maxcor':20})
        if not fit.success: raise RuntimeError(fit.message)
        edges=fit.x[36:].reshape(K,36)
        logits=fit.x[:36].reshape(4,9)@states.T+edges@pair.T
        return logits-logsumexp(logits,axis=1,keepdims=True),edges
    f=f[f.split.eq('train')].copy()
    codes=net.state_code(f[ITEMS].to_numpy()); wave=f.year.map(dict(zip(YEARS,range(4)))).to_numpy()
    folds=f.community.map(foldmap).to_numpy()
    results=[]; eo=[]
    for common in [False,True]:
        y=np.full(len(f),np.nan)
        for k in [0,1,2,3,4,5]:
            test=folds==k
            freq=np.bincount(wave[~test]*512+codes[~test],minlength=2048).reshape(4,512)
            logp,edges=fit(freq,common)
            if k<5: y[test]=-logp[wave[test],codes[test]]
            else:
                for i,ed in enumerate(edges):
                    for pos,(j,l) in enumerate(zip(*ij)):
                        eo.append(dict(type='shared' if common else 'wave_specific',year=0 if common else YEARS[i],node1=NAMES[j],node2=NAMES[l],edge=ed[pos]))
        assert np.isfinite(y).all()
        f['loss_shared' if common else 'loss_specific']=y
    for yr,g in [(0,f)]+list(f.groupby('year')):
        delta=g.loss_shared-g.loss_specific
        sums=pd.DataFrame({'c':g.community,'d':delta}).groupby('c').d.agg(['sum','size'])
        rng=np.random.default_rng(SEED);w=rng.multinomial(len(sums),np.ones(len(sums))/len(sums),size=3000)
        lo,hi=np.quantile((w@sums['sum'])/(w@sums['size']),[.025,.975])
        results.append(dict(year=yr,n=len(g),communities=g.community.nunique(),oof_shared=g.loss_shared.mean(),oof_wave_specific=g.loss_specific.mean(),
                            gain_wave_specific=delta.mean(),lower=lo,upper=hi,folds=5))
    save('network_structure',results);save('network_structure_edges',eo)


def main():
    p,f,s=source()
    flows(p,f,s);audit(p,f);group_entropy(f)
    folds=json.loads((OLD/'models/model_bundle.json').read_text(encoding='utf8'))['folds']
    cross_sectional(f,folds)
    print('Supplementary audit and network comparisons complete.')

if __name__=='__main__':
    main()
