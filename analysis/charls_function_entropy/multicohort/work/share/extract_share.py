"""Build a locally pseudonymised SHARE panel and aggregate audits from the supplied long CSV."""
from pathlib import Path
import argparse
import hashlib
import json

import pandas as pd

DEST = Path(__file__).resolve().parent
DEFAULT = Path(__file__).resolve().parents[5]/"inputs/external/share.csv"
FIELDS = {
    'mergeid':'raw_id', 'hhidc':'household', 'wave':'wave', 'country':'country',
    'iwy':'year','iwm':'month','agey':'age','ragender':'sex','iwstat':'iwstat',
    'chaira':'chair','climsa':'stairs','stoopa':'stoop','armsa':'arms',
    'lifta':'lift','dimea':'coin','walk100a':'walk100',
    'dressa':'dress','batha':'bath','eata':'eat','beda':'bed','toilta':'toilet',
}
MOB = ['chair','stairs','stoop','arms','lift','coin']
ADL = ['dress','bath','eat','bed','toilet']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,default=DEFAULT,nargs='?')
    parser.add_argument('--output',type=Path,default=DEST)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    def key(c):
        return c.split(' ',1)[0]
    df = pd.read_csv(args.source,usecols=lambda c:key(c) in FIELDS,dtype='string')
    df = df.rename(columns=lambda c:FIELDS[key(c)])
    assert set(df) == set(FIELDS.values())
    assert not df.raw_id.isna().any()
    assert not df.duplicated(['raw_id','wave']).any()
    for c in set(FIELDS.values()) - {'raw_id','household'}:
        df[c] = pd.to_numeric(df[c],errors='raise').astype('Int64')
    counts = {}
    for c in MOB+ADL+['walk100','sex','iwstat','country']:
        counts[c] = {str(k):int(v) for k,v in df[c].value_counts(dropna=False).items()}
        if c in MOB+ADL+['walk100']:
            assert df[c].dropna().isin([0,1]).all(),(c,counts[c])
    assert df.sex.dropna().isin([0,1]).all()
    df['sex_raw'] = df.sex.copy()
    # Working recode of local extract. Aggregate height and grip support this direction;
    # its person-level sex conversion file was not supplied. Retain raw values for audit.
    df['sex'] = df.sex.map({1:1,0:2}).astype('Int64')
    assert df.month.dropna().between(1,12).all()
    df = df.sort_values(['raw_id','wave'])
    # First household per respondent remains fixed if later surveys issue new household IDs.
    hh = df.household.where(df.household.notna()).groupby(df.raw_id).transform('first')
    group = ('hh:'+df.country.astype('string')+':'+hh).fillna('p:'+df.raw_id)
    def anon(s,namespace):
        keys = list(s.unique())
        return s.map({v:namespace+hashlib.sha256((namespace+':'+v).encode()).hexdigest()[:20] for v in keys})
    df['cluster'] = anon(group,'shh')
    df['id'] = anon(df.raw_id,'sp')
    assert df['id'].nunique()==df.raw_id.nunique()
    assert df.cluster.nunique()==group.nunique()
    df['m6complete']=df[MOB].notna().all(axis=1)
    df['a5complete']=df[ADL].notna().all(axis=1)
    ag={'people':('id','nunique'),'countries':('country','nunique'),'year_min':('year','min'),
        'year_median':('year','median'),'year_max':('year','max'),
        'm6':('m6complete','sum'),'adl5':('a5complete','sum')}
    df.groupby('wave').agg(**ag).to_csv(args.output/'wave_audit.csv')
    df.groupby(['country','wave']).agg(**ag).to_csv(args.output/'country_wave_audit.csv')
    df.groupby(['wave','year']).size().rename('rows').to_csv(args.output/'interview_years.csv')
    df.groupby(['wave','iwstat'],dropna=False).agg(n=('id','size'),m6=('m6complete','sum'),adl5=('a5complete','sum')).to_csv(args.output/'status_audit.csv')
    # Extra common walking-distance item retained for possible sensitivity analysis.
    cols = ['id','wave','year','month','age','sex']+MOB+ADL+['cluster','country','walk100','sex_raw']
    df.to_csv(args.output/'SHARE.csv.gz',columns=cols,index=False,compression={'method':'gzip','compresslevel':2})
    summary={'input_rows':len(df),'duplicate_person_wave':0,'people':df.id.nunique(),
             'countries':df.country.nunique(),'country_changes':int((df.groupby('id').country.nunique()>1).sum()),
             'household_clusters':df.cluster.nunique(),'missing_recorded_households':int(hh.isna().sum()),
             'coding_counts':counts}
    (args.output/'input_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print({k:v for k,v in summary.items() if k!='coding_counts'})
    print(pd.read_csv(args.output/'wave_audit.csv').to_string(index=False))


if __name__=='__main__':
    main()
