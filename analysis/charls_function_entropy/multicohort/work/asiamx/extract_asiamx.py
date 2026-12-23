"""Make local-only harmonised panels and shareable aggregate audit from the supplied files.

The CHARLS assistance outcome uses four original self-care response grades. KLoSA
is a separate assistance battery. LASI respondents each have one baseline record.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREFIX = {2011:'health_2011',2013:'health_2013',2015:'health_2015',2018:'health_2018'}
CAR = ['chair','stairs','stoop','arms','lift','coin']
ADL = ['dress','bath','eat','bed','toilet']
HELP = ['dress','bath','eat','toilet']
FIELDS = {
    'MHAS':dict(zip(CAR+ADL,'chaira climsa stoopa armsa lifta dimea dressa batha eata beda toilta'.split())),
    'LASI':dict(zip([v for v in CAR if v!='stairs']+ADL,
                    'r1chaira r1stoopa r1armsa r1lifta r1dimea r1dressa r1batha r1eata r1beda r1toilta'.split())),
    'KLoSA':dict(zip(ADL,'dressb bathb eatb bedb_k toiltb'.split())),
}
NOMINAL = {'MHAS':{1:2001,2:2003,3:2012,4:2015,5:2018},
           'KLoSA':{3:2010,4:2012,5:2014,6:2016,7:2018,8:2020},'LASI':{1:2017}}


def family_clusters(df):
    """Connect co-resident participants within each wave, using person links between waves."""
    parent = {i:i for i in df.id.unique()}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    groups=df.dropna(subset=['household']).groupby(['wave','household']).id
    for members in groups:
        ids=members[1].tolist()
        a=root(ids[0])
        for j in ids[1:]:
            b=root(j)
            if a!=b:
                parent[b]=a
    return df.id.map(lambda k:root(k))


def read_panel(name,folder):
    zname={'KLoSA':'pid','MHAS':'rahhidnp','LASI':'prim_key'}[name]
    dates=('r1' if name=='LASI' else '')
    names={'id':zname,'household':('hhid' if name=='LASI' else 'hhidc'),
           'month':dates+'iwm','year':dates+'iwy','age':dates+'agey','sex':'ragender',
           'birthyear':'rabyear','birthmonth':'rabmonth',**FIELDS[name]}
    if name!='LASI':
        names['wave']='wave'
    f=folder/(name.lower()+'.csv')
    raw=pd.read_csv(f,dtype=str,usecols=lambda s:s.split(' (')[0] in names.values())
    raw.columns=[c.split(' (')[0] for c in raw.columns]
    assert set(names.values())==set(raw)
    data=raw.rename(columns={v:k for k,v in names.items()})
    if name=='LASI':
        data['wave']=1
    assert data.id.notna().all() and not data.duplicated(['id','wave']).any()
    for field in data.columns.difference(['household','id']):
        data[field]=pd.to_numeric(data[field],errors='raise')
    for field in FIELDS[name]:
        assert data[field].dropna().isin([0,1]).all()
    data['nominal_year']=data.wave.map(NOMINAL[name])
    assert data.nominal_year.notna().all()
    data['age_source']=pd.Series('survey',index=data.index).where(data.age.notna())
    data['sex']=data.sex.map({0:2,1:1})
    assert data.sex.notna().all()
    if name=='MHAS':
        # The exported age variable is structurally absent in the 2001 and 2003 interviews.
        elapsed=data.year-data.birthyear
        valid=elapsed.between(15,115)&data.age.isna()
        months=data.month.between(1,12)&data.birthmonth.between(1,12)
        data.loc[valid&months,'age']=(elapsed-(data.month<data.birthmonth).astype(int))[valid&months]
        data.loc[valid&months,'age_source']='attained age from interview/birth month'
        # Use conservative lower bound when birth month is missing. Age-based eligibility
        # is not granted when crossing the threshold is uncertain.
        data.loc[valid&~months,'age']=(elapsed-1)[valid&~months]
        data.loc[valid&~months,'age_source']='lower bound from interview/birth year'
    data['cluster']=family_clusters(data)
    for j in CAR+ADL:
        if j not in data:
            data[j]=np.nan
    ordered=['id','wave','year','month','age','sex',*CAR,*ADL,'cluster','nominal_year','age_source']
    return data[ordered]


def charls_help(cache,old):
    old_data=old/'data'
    panel=pd.read_csv(old_data/'panel.csv.gz',dtype={'id':str,'community':str},
                      usecols=['id','community','year','age','sex','iwy','iwm'])
    panel=panel.rename(columns={'year':'nominal_year','iwy':'year','iwm':'month'})
    split=pd.read_csv(old_data/'community_split.csv',dtype={'community':str})[['community','split']]
    panel=panel.merge(split,on='community',validate='m:1')
    panel['sex']=panel.sex.map({0:2,1:1})
    panel['cluster']=panel.community
    harmonized=next(cache.glob('*H_CHARLS_D_Data.dta'))
    suffix={'dress':'dressa','bath':'batha','eat':'eata','toilet':'toilta'}
    items=[f'r{i}{v}' for i in range(1,5) for v in suffix.values()]
    ids=pd.read_stata(harmonized,columns=['ID','ID_w1',*items],convert_categoricals=False)
    cross=ids[ids.ID_w1.ne('')].set_index('ID_w1').ID
    names={'db010':'dress','db011':'bath','db012':'eat','db014':'toilet'}
    frames=[]
    for i,(y,prefix) in enumerate(PREFIX.items(),1):
        file=next(cache.glob(prefix+'.dta'))
        z=pd.read_stata(file,columns=['ID',*names],convert_categoricals=False).rename(columns=names)
        z['id']=z.ID.map(cross) if i==1 else z.ID
        z=z.dropna(subset=['id'])
        assert not z.id.duplicated().any()
        for col in HELP:
            z[col]=z[col].map({1:0,2:0,3:1,4:1})
        part=panel.loc[panel.nominal_year.eq(y)].merge(z[['id',*HELP]],on='id',how='left',validate='1:1')
        part['raw_help4_complete']=part[HELP].notna().all(axis=1).astype(int)
        cross_wave=ids.set_index('ID')
        for field,end in suffix.items():
            harmonised_difficulty=part.id.map(cross_wave[f'r{i}{end}'])
            assert not (part[field].eq(1)&harmonised_difficulty.eq(0)).any()
            part.loc[part[field].isna()&harmonised_difficulty.eq(0),field]=0
        part['wave']=i
        frames.append(part)
    return pd.concat(frames,ignore_index=True)


def run(raw,cache,old,out):
    out.mkdir(parents=True,exist_ok=True)
    audit=[]
    for name in ['KLoSA','MHAS','LASI','CHARLS_help']:
        data=charls_help(cache,old) if name=='CHARLS_help' else read_panel(name,raw)
        data.to_csv(out/(name+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':2,'mtime':0})
        for w,z in data.groupby('wave'):
            a=z.loc[z.age.ge(45)].copy()
            row=dict(cohort=name,wave=w,rows=len(z),people=z.id.nunique(),age45=len(a),
                     actual_year_min=z.year.min(),actual_year_max=z.year.max(),household_components_or_sites=a.cluster.nunique(),
                     complete_help4_or_adl4=int(a[HELP].notna().all(axis=1).sum()))
            if name not in ['KLoSA','CHARLS_help']:
                row['complete_mobility5']=int(a[[s for s in CAR if s!='stairs']].notna().all(axis=1).sum())
                row['complete_mobility6']=int(a[CAR].notna().all(axis=1).sum())
            if name=='MHAS':
                row['age_reconstructed']=int(a.age_source.str.startswith(('attained','lower'),na=False).sum())
            audit.append(row)
    pd.DataFrame(audit).to_csv(out/'source_counts.csv',index=False)
    print(pd.DataFrame(audit).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=ROOT/'inputs/external')
    parser.add_argument('--cache',type=Path,default=ROOT/'inputs/charls')
    parser.add_argument('--old',type=Path,default=ROOT/'analysis/charls_entropy_validation')
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    run(args.raw,args.cache,args.old,args.out)
