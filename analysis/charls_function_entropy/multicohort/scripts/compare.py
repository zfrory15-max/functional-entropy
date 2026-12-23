"""Frozen CHARLS transport and separate local validation of harmonised activity profiles.

Run from the original study workspace, after running the cohort extractors.
Only aggregates and frozen CHARLS parameters are written under results/.
"""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'
from pathlib import Path
import sys, json, hashlib, argparse
import numpy as np
import pandas as pd
from scipy.stats import t, rankdata

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT.parents[1]
EXT = OUTPUTS/'charls_entropy_extension'
OLD = OUTPUTS/'charls_entropy_validation'
sys.path.insert(0,str(EXT/'scripts'))
import networks as net
import quantitative as q

RESULT=ROOT/'results'
WORK=ROOT/'work'
SIX=['chair','stairs','stoop','arms','lift','coin']
FIVE=['dress','bath','eat','bed','toilet']
HELP=['dress','bath','eat','toilet']
DEV={2:(2011,2013),3:(2015,2018),4:(2011,2015),5:(2013,2018),7:(2011,2018)}
PATHS={k:WORK/s/(k+'.csv.gz') for k,s in [('ELSA','usuk'),('HRS','usuk'),('MHAS','asiamx'),('KLoSA','asiamx'),('LASI','asiamx'),('SHARE','share'),('CHARLS_help','asiamx')]}
MODELS={'M0':[], 'M1':['H'], 'M2':None, 'M3':['E'], 'M4':['E','H']}
BOOT=2000
RESULT.mkdir(exist_ok=True,parents=True)
WORK.mkdir(exist_ok=True,parents=True)

def china():
    path=next((OUTPUTS.parent/'inputs/charls').glob('*H_CHARLS_D_Data.dta'))
    suffix=['chaira','climsa','stoopa','armsa','lifta','dimea','dressa','batha','eata','beda','toilta']
    fields=[f'r{w}{s}' for w in range(1,5) for s in suffix]
    raw=pd.read_stata(path,columns=['ID',*fields],convert_categoricals=False)
    blocks=[]
    for w,yr in enumerate([2011,2013,2015,2018],1):
        part=raw[['ID',*[f'r{w}{s}' for s in suffix]]].copy()
        part.columns=['id',*SIX,*FIVE];part['wave']=yr;blocks.append(part)
    base=q.read(OLD/'data/panel.csv.gz')[['id','year','iwy','iwm','age','sex','community']].rename(columns={'year':'wave','iwy':'year','iwm':'month'})
    d=base.merge(pd.concat(blocks),on=['id','wave'],validate='1:1')
    d['sex']=d.sex.map({1:1,0:2})
    d=d.merge(q.read(OLD/'data/community_split.csv')[['community','split']],validate='m:1',on='community')
    return d.rename(columns={'community':'cluster'})

def load(name):
    if name=='CHARLS': d=china()
    else: d=pd.read_csv(PATHS[name],dtype={'id':str,'cluster':str},low_memory=False)
    if name=='CHARLS_help':d['wave']=d.nominal_year
    for c in ['age','year','month','wave','sex']:
        d[c]=pd.to_numeric(d[c],errors='raise')
    if 'country' not in d or name!='SHARE':d['country']=name
    d['country']=d.country.fillna('').astype(str)
    assert not d[['id','wave']].isna().any().any() and not d.duplicated(['id','wave']).any(),name
    assert d.cluster.notna().all()
    for c in set(SIX+FIVE).intersection(d):
        assert d[c].dropna().isin([0,1]).all(),(name,c)
    return d

def encode(d,cols):
    a=d[cols].to_numpy(float); good=np.isfinite(a).all(axis=1)
    out=np.full(len(d),-1,dtype=int)
    out[good]=net.state_code(a[good]);return out

def prep(d,nodes,clinical):
    d=d.copy()
    d['code']=encode(d,nodes)
    d['adl']=encode(d,FIVE) if clinical else -1
    d['time']=(d.year*12+d.month).where(d.month.between(1,12)&d.year.between(1990,2035))
    return d

def pair_data(d,china_mode=False):
    out={h:[] for h in DEV}; flow=[]
    years=sorted(d.wave.unique())
    cols=['id','country','code','adl','time']
    for j,a in enumerate(years[:-1]):
        start=d.loc[d.wave.eq(a)&d.age.ge(50)&d.sex.isin([1,2])&d.time.notna(),
                    ['id','country','age','sex','cluster','code','adl','time']+(['split'] if 'split'in d else [])]
        for b in years[j+1:]:
            if china_mode and (a,b) not in set(DEV.values())|{(2013,2015)}:continue
            end=d.loc[d.wave.eq(b)&d.time.notna(),cols].rename(columns={'code':'future','adl':'fadl','time':'endtime'})
            z=start.merge(end,on=['id','country'],validate='1:1')
            if z.empty:continue
            z['months']=z.endtime-z.time
            for country,v in z.groupby('country',sort=False):
                # Estimate a nominal interval from interview dates before observing any outcomes.
                target=int(b-a) if china_mode else int(np.floor(v.months.median()/12+.5))
                if target not in DEV:continue
                eligible=v.loc[v.months.ge(target*12-6)&v.months.lt(target*12+6)].copy()
                flow.append(dict(country=country,wave_a=a,wave_b=b,h=target,linked=len(v),within_window=len(eligible),
                                 complete_turn=int((eligible.code.ge(0)&eligible.future.ge(0)).sum()),
                                 eligible_adl=int((eligible.code.ge(0)&eligible.adl.eq(0)).sum()),
                                 observed_adl=int((eligible.code.ge(0)&eligible.adl.eq(0)&eligible.fadl.ge(0)).sum())))
                if not eligible.empty:
                    eligible['a']=a;eligible['b']=b
                    out[target].append(eligible)
    return {h:pd.concat(v,ignore_index=True).sort_values(['time','endtime','a','b']) for h,v in out.items() if v},flow

def endpoint(z,kind):
    ok=z.code.ge(0)&(z.future.ge(0) if kind=='turn' else z.adl.eq(0)&z.fadl.ge(0))
    return z.loc[ok].drop_duplicates('id',keep='first').copy()

def bits(codes,k):
    return ((np.asarray(codes,int)[:,None] >> np.arange(k-1,-1,-1))&1)

def lookup(n):
    h,nll=net.distribution(n);s=bits(np.arange(len(h)),len(n['intercept']))
    marg=np.exp(-nll)@s
    return h,(s*(1-marg)+(1-s)*marg).sum(axis=1),nll

def strata(values,salt):
    unique=pd.Index(values.unique())
    v={i:int.from_bytes(hashlib.blake2b((salt+str(i)).encode(),digest_size=8).digest(),'big') for i in unique}
    return values.map(v).astype('uint64')

def score(z,lut,k):
    z=z.copy();ix=z.code.to_numpy(int);arr=bits(ix,k)
    z['count']=arr.sum(axis=1);z['sex']=z.sex.astype(int)
    for j in range(k):z[f'x{j}']=arr[:,j]
    z['H']=lut[0][ix];z['E']=lut[1][ix]
    return z

def fitreg(z,y,items,clinical):
    fits={}
    for m,fields in MODELS.items():
        if clinical and m not in ['M0','M1']:continue
        more=items if fields is None else fields
        s=q.fit_settings(z,['age',*more],['sex','count'],{'age','H','E'})
        design=q.model.transform(z,s)
        beta=q.model.fit_logit(design,y) if clinical else q.ridge(design,y)
        fits[m]={'setting':s,'beta':beta.tolist()}
    return fits

def train(tn,clin,nodes,china_fit):
    k=len(nodes);x=bits(tn.code,k);y=bits(tn.future,k)
    foldmap=(json.loads((OLD/'models/model_bundle.json').read_text(encoding='utf8'))['folds'] if china_fit else None)
    def folds(z):
        if foldmap is not None:
            c=z.cluster.astype(str).str.zfill(7).map(foldmap)
            assert c.notna().all()
            return c.to_numpy()
        return (strata(z.cluster,'fold2026')%5).to_numpy()
    f=folds(tn)
    n=net.fit_network(x,y); l=lookup(n)
    tr=score(tn,l,k);cr=score(clin,l,k) if len(clin) else clin.copy()
    cf=folds(clin) if len(clin) else []
    for i in range(5):
        sub=lookup(net.fit_network(x[f!=i],y[f!=i]))
        for frame,mask in [(tr,f==i)]+([(cr,cf==i)] if len(cr) else []):
            ix=frame.loc[mask,'code'].astype(int)
            frame.loc[mask,'H']=sub[0][ix];frame.loc[mask,'E']=sub[1][ix]
    inds=[f'x{i}' for i in range(k)]
    fits=fitreg(tr,(x!=y).sum(axis=1),inds,False)
    crfits=fitreg(cr,cr.fadl.gt(0).astype(float).to_numpy(),inds,True) if len(cr) and cr.fadl.gt(0).nunique()==2 else {}
    ip=np.array([[(y[x[:,j]==b,j].sum()+.5)/((x[:,j]==b).sum()+1) for b in [0,1]] for j in range(k)])
    cuts=np.unique(np.quantile(l[0][tn.code.to_numpy(int)],[.2,.4,.6,.8]))
    return dict(network=n,turn=fits,clinical=crfits,indep=ip.tolist(),cuts=cuts.tolist(),training_n=len(tn),clinical_training_n=len(cr))

def predictions(z,fits,k,clinical):
    pp={}
    for m,f in fits.items():
        raw=q.model.transform(z,f['setting'])@f['beta']
        pp[m]=q.model.sigmoid(raw) if clinical else np.clip(raw,0,k)
    return pp

def gain(z,a,b,boot=True):
    diff=np.asarray(a)-np.asarray(b);idx=pd.factorize(z.cluster)[0];G=idx.max()+1
    sums=np.bincount(idx,weights=diff);counts=np.bincount(idx)
    val=diff.mean();se=np.linalg.norm(sums-counts*val)*np.sqrt(G/(G-1))/len(diff)
    p=2*t.sf(abs(val/se),G-1) if se>0 else 1.
    if boot:
        bd=[]
        rng=np.random.default_rng(175410)
        for n in range(0,BOOT,32):
            pick=rng.integers(0,G,size=(min(32,BOOT-n),G))
            bd.extend(sums[pick].sum(1)/counts[pick].sum(1))
        lo,hi=np.quantile(bd,[.025,.975])
    else:lo,hi=val+t.ppf([.025,.975],G-1)*se
    return {'gain':val,'lo':lo,'hi':hi,'p':p}

def group_difference(z,var):
    i=z.bin.to_numpy();lo=i==0;hi=i==z.attrs['highest']
    if min(lo.sum(),hi.sum())<10:return dict(low_n=int(lo.sum()),high_n=int(hi.sum()),surprisal_gap=np.nan,gap_lo=np.nan,gap_hi=np.nan)
    ix=pd.factorize(z.cluster)[0];G=ix.max()+1;v=np.asarray(var)
    a=v[lo].mean();b=v[hi].mean();gap=b-a
    inf=np.bincount(ix[hi],weights=(v[hi]-b)/hi.sum(),minlength=G)-np.bincount(ix[lo],weights=(v[lo]-a)/lo.sum(),minlength=G)
    err=t.ppf(.975,G-1)*np.linalg.norm(inf)*np.sqrt(G/(G-1))
    return dict(low_n=int(lo.sum()),high_n=int(hi.sum()),low_surprisal=a,high_surprisal=b,surprisal_gap=gap,gap_lo=gap-err,gap_hi=gap+err)

def perf(z,key,fit,k,clinical,results):
    if len(z)<50 or z.cluster.nunique()<10:return
    if clinical and not fit['clinical']:return
    l=lookup(fit['network']);z=score(z,l,k)
    p=predictions(z,fit['clinical' if clinical else 'turn'],k,clinical)
    key=dict(**key,endpoint='selfcare' if clinical else 'turnover',n=len(z),clusters=z.cluster.nunique(),median_months=z.months.median(),age=z.age.mean())
    x=bits(z.code,k)
    y=(z.fadl.gt(0).to_numpy().astype(int) if clinical else (x!=bits(z.future,k)).sum(axis=1))
    if clinical and np.unique(y).size<2:return
    losses={m:(pp-y)**2 for m,pp in p.items()}
    row=dict(**key,observed=y.mean(),events=int(y.sum()) if clinical else np.nan)
    for m,pp in p.items():
        row[m+'_loss']=losses[m].mean();row[m+'_mean']=pp.mean()
        if clinical:
            pos=y==1; n1=pos.sum();n0=len(y)-n1
            row[m+'_auc']=(rankdata(pp)[pos].sum()-n1*(n1+1)/2)/(n1*n0)
        if not clinical and np.var(pp)>0:row[m+'_slope']=np.cov(pp,y,ddof=0)[0,1]/np.var(pp)
    row.update(gain(z,losses['M0'],losses['M1']))
    row['percent_gain']=100*row['gain']/row['M0_loss']
    if not clinical:
        for m,r in [('M2','M0'),('M3','M0'),('M4','M3')]:
            for name,val in gain(z,losses[r],losses[m],False).items():row[m+'_'+r+'_'+name]=val
    results['performance'].append(row)
    if clinical:
        for m in ['M0','M1']:
            # Quantile bins preserve ties and can contain different numbers of people.
            groups=np.searchsorted(np.unique(np.quantile(p[m],[.2,.4,.6,.8])),p[m],side='left')
            for g in np.unique(groups):
                msk=groups==g
                results['calibration'].append(dict(**key,model=m,bin=int(g),group_n=int(msk.sum()),prediction=p[m][msk].mean(),outcome=y[msk].mean()))
        return
    f=z.future.to_numpy(int);idx=z.code.to_numpy(int)
    surprise=l[2][idx,f]/(k*np.log(2)); z['bin']=np.searchsorted(fit['cuts'],z.H,side='left');z.attrs['highest']=len(fit['cuts'])
    independent=np.asarray(fit['indep'])[np.arange(k)[None,:],x]
    ybits=bits(f,k)
    indloss=-(np.where(ybits,np.log(independent),np.log1p(-independent))).sum(axis=1)/(k*np.log(2))
    row2=dict(**key,entropy=z.H.mean(),surprisal=surprise.mean(),independent_surprisal=indloss.mean(),**group_difference(z,surprise))
    # Slope within baseline counts; the numerator is the covariance after demeaning in count strata.
    hv=z.H-z.groupby('count').H.transform('mean')
    sv=pd.Series(surprise,index=z.index)
    sv=sv-sv.groupby(z['count']).transform('mean')
    xx=float(hv@hv)
    if xx>1e-10:
        slope=float(hv@sv/xx)
        scores=(hv*(sv-slope*hv)).groupby(z.cluster).sum()
        se=np.linalg.norm(scores)/xx*np.sqrt(len(scores)/(len(scores)-1))
        ci=t.ppf(.975,len(scores)-1)*se
        row2.update(within_count_slope=slope,within_lo=slope-ci,within_hi=slope+ci)
    results['uncertainty'].append(row2)
    for g in sorted(z.bin.unique()):
        msk=z.bin.eq(g);results['calibration'].append(dict(**key,model='joint',bin=int(g),group_n=int(msk.sum()),prediction=z.loc[msk,'H'].mean(),outcome=surprise[msk].mean()))
    if not key['model_source']=='CHARLS' or key['battery']!='mobility6' or key['h']!=2 or key['evaluation']=='local_subset':return
    for label,series in [('sex',z.sex),('age',pd.cut(z.age,[49,59,74,np.inf],labels=['50–59','60–74','75+'])),('burden',pd.cut(z['count'],[-1,0,2,5,6],labels=['0','1–2','3–5','6']))]:
        for lev in series.dropna().unique():
            mask=series.eq(lev)
            if mask.sum()<30 or z.loc[mask,'cluster'].nunique()<10:continue
            results['subgroups'].append(dict(**key,group=label,level=lev,group_n=int(mask.sum()),**gain(z.loc[mask],losses['M0'][mask],losses['M1'][mask],False)))
    if key['cohort']=='SHARE':
        for loc,subset in z.groupby('country'):
            ii=z.index.get_indexer(subset.index)
            if len(ii)>=100 and subset.cluster.nunique()>=10:
                results['countries'].append(dict(**key,country=loc,country_n=len(ii),**gain(subset,losses['M0'][ii],losses['M1'][ii],False),surprisal=surprise[ii].mean()))

def save_results(results):
    for name,records in results.items():
        if not records:continue
        d=pd.DataFrame(records)
        if name=='performance':
            target=d.battery.eq('mobility6')&d.h.eq(2)&d.evaluation.eq('external')&d.endpoint.eq('turnover')
            p=d.loc[target,'p'].sort_values();m=len(p)
            if m: d.loc[p.index,'holm_p_2y_turnover']=np.maximum.accumulate(p.to_numpy()*np.arange(m,0,-1)).clip(0,1)
        d.to_csv(RESULT/(name+'.csv'),index=False,float_format='%.10g')

def run(battery):
    nodes=SIX if battery=='mobility6' else HELP
    clinical=battery=='mobility6'
    cname='CHARLS' if clinical else 'CHARLS_help'
    dc=prep(load(cname),nodes,clinical)
    source,baseflow=pair_data(dc,True)
    results={i:[] for i in ['performance','uncertainty','calibration','subgroups','countries','flow','risksets']}
    results['flow'].extend(dict(battery=battery,cohort='CHARLS',**r) for r in baseflow)
    bundles={}
    def datasets(z):
        return endpoint(z,'turn').reset_index(drop=True),endpoint(z,'clin').reset_index(drop=True) if clinical else z.iloc[:0].copy()
    def evaluate(z,cohort,h,fit,source_name,evaluation):
        turn,adl=datasets(z)
        key=dict(battery=battery,cohort=cohort,h=h,model_source=source_name,evaluation=evaluation)
        results['risksets'].append(dict(**key,linked_people=z.id.nunique(),baseline_nodes_people=z.loc[z.code.ge(0),'id'].nunique(),turnover_n=len(turn),baseline_adl_free_people=z.loc[z.code.ge(0)&z.adl.eq(0),'id'].nunique() if clinical else np.nan,adl_n=len(adl) if clinical else np.nan))
        perf(turn,key,fit,len(nodes),False,results)
        if clinical:perf(adl,key,fit,len(nodes),True,results)
    for h,(a,b) in DEV.items():
        z=source[h]; zs=z[z.a.eq(a)&z.b.eq(b)]
        tr,cl=datasets(zs[zs.split.eq('train')])
        fit=train(tr,cl,nodes,True);bundles[h]=fit
        evaluate(zs[zs.split.eq('test')],'CHARLS',h,fit,'CHARLS','geographic')
        if h==2:evaluate(z[z.a.eq(2013)&z.b.eq(2015)&z.split.eq('test')],'CHARLS',h,fit,'CHARLS','later_period')
    (RESULT/('models_'+battery+'.json')).write_text(json.dumps(bundles),encoding='utf8')
    save_results({battery+'_'+k:v for k,v in results.items()})
    for name in (['HRS','ELSA','SHARE','MHAS'] if clinical else ['KLoSA']):
        pop=prep(load(name),nodes,clinical)
        if name=='HRS':pop=pop.loc[pop.wave.ne(14)].copy()
        pairs,flows=pair_data(pop)
        results['flow'].extend(dict(battery=battery,cohort=name,**r) for r in flows)
        for h,z in pairs.items():
            fit=bundles[h];evaluate(z,name,h,fit,'CHARLS','external')
            if clinical and h in (2,4):
                recent=z.loc[z.time.ge(2010*12+1)]
                if recent.id.nunique()>=100:evaluate(recent,name,h,fit,'CHARLS','baseline_2010_onward')
            # Same held-out households used to assess the local and transferred models.
            # Retain one pair/person for each endpoint before splitting.
            turn,adl=datasets(z)
            loc=(strata(turn.cluster,'split_local')%10).lt(7)
            lc=(strata(adl.cluster,'split_local')%10).lt(7) if len(adl) else np.zeros(0,bool)
            if loc.sum()<500 or (~loc).sum()<150 or turn.loc[loc,'cluster'].nunique()<50:continue
            lf=train(turn.loc[loc],adl.loc[lc],nodes,False)
            for src,ff in [('CHARLS',fit),(name,lf)]:
                key=dict(battery=battery,cohort=name,h=h,model_source=src,evaluation='local_subset')
                perf(turn.loc[~loc].reset_index(drop=True),key,ff,len(nodes),False,results)
                if clinical:perf(adl.loc[~lc].reset_index(drop=True),key,ff,len(nodes),True,results)
        print(name,'finished',flush=True)
        save_results({battery+'_'+k:v for k,v in results.items()})
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('battery',choices=['mobility6','assistance4','merge']);args=parser.parse_args()
    if args.battery=='merge':
        for typ in ['performance','uncertainty','calibration','subgroups','countries','flow','risksets']:
            files=list(RESULT.glob('*_'+typ+'.csv'))
            if files:save_results({typ:pd.concat([pd.read_csv(p) for p in files],ignore_index=True).to_dict('records')})
    else:run(args.battery)
