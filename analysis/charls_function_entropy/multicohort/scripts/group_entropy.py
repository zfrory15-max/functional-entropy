"""Cross-sectional, age/sex-standardised diversity of matched functional profiles."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from compare import RESULT, load

MOBILITY = ['chair','stoop','arms','lift','coin']
ASSISTANCE = ['dress','bath','eat','toilet']
YEARS = (2015,2019)
REPLICATES = 2000
STRATA = [f'{label}, {sex}' for label in ('50–59','60–69','70–79','80+')
          for sex in ('male','female')]


def sample(name,nodes):
    visits=load(name)
    if name=='HRS':
        visits=visits.loc[visits.wave.ne(14)]
    in_period=visits.year.between(*YEARS)
    in_scope=in_period & visits.month.between(1,12) & visits.age.ge(50) & visits.sex.isin([1,2])
    x=visits.loc[in_scope & visits[nodes].notna().all(axis=1)].copy()
    if x.empty:
        raise ValueError(f'No eligible complete profile in {name} for {nodes}')
    x=x.sort_values(['year','month','wave']).drop_duplicates('id',keep='first')
    age_group=np.searchsorted([60,70,80],x.age.to_numpy(),side='right')
    x['stratum']=2*age_group+(x.sex.to_numpy(int)-1)
    x['state']=x[nodes].to_numpy(int) @ (1<<np.arange(len(nodes)-1,-1,-1))
    flow={
        'interviews_in_period':int(in_period.sum()),
        'dated_age_sex_eligible_people':int(visits.loc[in_scope,'id'].nunique()),
        'eligible_complete_visits':int((in_scope&visits[nodes].notna().all(axis=1)).sum())}
    return x,flow


def state_stats(counts, weights, k):
    # counts are age/sex stratum by profile. No entropy averaging across strata:
    # standardise the state probabilities first and then compute entropy.
    strata_n=counts.sum(axis=1)
    if (strata_n==0).any():
        raise ValueError('A standardisation stratum is empty.')
    p=weights @ (counts / strata_n[:,None])
    positive=p>0
    occupied=np.arange(1<<k)
    burden=np.array([int(v).bit_count() for v in occupied], dtype=float)
    h=-(p[positive]*np.log(p[positive])).sum()/(k*np.log(2))
    return h,p@burden,p


def evaluate(name,nodes,weights):
    x,flow=sample(name,nodes)
    k=len(nodes); states=1<<k
    block,clusters=pd.factorize(x.cluster,sort=True)
    c=len(clusters)
    cells=x.stratum.to_numpy(int)*states+x.state.to_numpy(int)
    data=csr_matrix((np.ones(len(x),dtype=np.int32),(block,cells)),shape=(c,8*states))
    total=np.asarray(data.sum(axis=0)).reshape(8,states)
    observed_weights=total.sum(axis=1)/len(x)
    point_h,point_m,p=state_stats(total,weights,k)
    crude_h,crude_m,_=state_stats(total,observed_weights,k)
    mat=data.T.tocsr()
    salt=int.from_bytes(hashlib.sha256(f'{name}|{k}|groups|20261120'.encode()).digest()[:8],'big')
    rng=np.random.default_rng(salt)
    samples=np.empty((REPLICATES,2))
    for b in range(REPLICATES):
        multiplicity=np.bincount(rng.integers(0,c,size=c),minlength=c)
        counts=(mat @ multiplicity).reshape(8,states)
        samples[b]=state_stats(counts,weights,k)[:2]
    intervals=np.quantile(samples,[.025,.975],axis=0)
    battery='mobility5' if k==5 else 'assistance4'
    record=dict(battery=battery,cohort=name,n=len(x),clusters=c,
                countries=x.country.nunique(),year_min=int(x.year.min()),year_max=int(x.year.max()),
                entropy=point_h,entropy_lo=intervals[0,0],entropy_hi=intervals[1,0],
                mean_count=point_m,mean_count_lo=intervals[0,1],mean_count_hi=intervals[1,1],
                crude_entropy=crude_h,crude_mean_count=crude_m,
                possible_profiles=states,observed_profiles=int((total.sum(axis=0)>0).sum()),
                min_stratum_n=int(total.sum(axis=1).min()),**flow)
    strata_rows=[dict(battery=battery,cohort=name,stratum=label,n=int(total[i].sum()),
                      composition=observed_weights[i],charls_target=weights[i])
                 for i,label in enumerate(STRATA)]
    profiles=[dict(battery=battery,cohort=name,pattern=format(s,f'0{k}b'),n=int(total[:,s].sum()),
                   standardized_fraction=value) for s,value in enumerate(p)]
    return record,strata_rows,profiles


def main():
    target,_=sample('CHARLS',MOBILITY)
    weights=np.bincount(target.stratum.to_numpy(int),minlength=8)/len(target)
    records=[]; strata=[]; profiles=[]
    for nodes,cohorts in [
        (MOBILITY,['CHARLS','HRS','ELSA','SHARE','MHAS','LASI']),
        (ASSISTANCE,['CHARLS_help','KLoSA'])]:
        for name in cohorts:
            r,cs,ps=evaluate(name,nodes,weights)
            records.append(r);strata.extend(cs);profiles.extend(ps)
            print(r['battery'],name,r['n'],r['entropy'],flush=True)
    assert all(abs(sum(row['standardized_fraction'] for row in profiles
                       if row['cohort']==r['cohort'] and row['battery']==r['battery'])-1)<1e-9 for r in records)
    for filename,dat in [('group_entropy',records),('group_entropy_strata',strata),('group_entropy_profiles',profiles)]:
        pd.DataFrame(dat).to_csv(RESULT/f'{filename}.csv',index=False,float_format='%.10g')
    methods={'window':YEARS,'minimum_age':50,'visits':'First dated eligible complete interview per person in the common 2015–2019 period. A valid sex and month are required.',
             'mobility5_order':MOBILITY,'assistance4_order':ASSISTANCE,
             'standardisation':'Post-stratify the empirical probability of every binary profile to the eight sex-by-age cells of the eligible CHARLS mobility5 participants. Weights are fixed for all cohorts and endpoints; the two batteries have separate response definitions.',
             'entropy':'H=-sum(p log p)/(k log 2); overall state probabilities are age/sex standardised before taking entropy; mean count is the expected number of endorsed items under the same distribution.',
             'precision':f'{REPLICATES} ordinary paired cluster percentile bootstrap draws within each cohort (community for CHARLS, linked household when available elsewhere), holding age/sex weights fixed.',
             'sampling':'Unweighted pooled supplied participants. SHARE countries contribute in their observed proportions before standardisation. HRS wave 14 was omitted because of the documented questionnaire skip error affecting chair rise. Estimates describe these analysis samples, not national prevalence. Cohort rankings can reflect survey administration, item wording, selection or period.',
             'unavailable':'A single LASI interview suffices only for cross-sectional mobility diversity. KLoSA is analysed separately for four assistance items. CHELP uses a need for help or inability to complete basic self-care from CHARLS original item grades.'}
    (RESULT/'group_entropy_methods.json').write_text(json.dumps(methods,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
