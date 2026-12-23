"""Four-year national-to-pilot transport with identical three-level baseline grades.

Reads the 2008 RAR through Windows libarchive tar and the 2012 ZIP in memory.
The two-province survey was collected earlier than the development cohort.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT.parent/'charls_entropy_extension'
OLD=ROOT.parent/'charls_entropy_validation'
sys.path.insert(0,str(EXT/'scripts'))
import quantitative as q
import networks
import numpy as np
import pandas as pd

ITEMS=[f'x{i}' for i in range(9)]
FUTURE=[f'y{i}' for i in range(9)]
GRADES=[f'g{i}' for i in range(9)]
ACTIVITIES=['慢跑1公里','步行1公里','步行100米','久坐起身','连续爬几层楼','弯腰屈膝或蹲','双臂举过肩','提举超过10斤','从桌上捡起硬币']
ALPHA=.05
BOOT=3000
T=ROOT/'tables'; D=ROOT/'data'; M=ROOT/'models'


def write(rows,name):
    pd.DataFrame(rows).to_csv(T/f'pilot_{name}.csv',index=False,encoding='utf-8-sig')


def raw2008(archive,domain,cols):
    member=f'CHARLS 20101118/Main/{domain}_20101118.dta'
    blob=subprocess.check_output(['tar','-xOf',str(archive),member])
    return pd.read_stata(BytesIO(blob),columns=cols,convert_categoricals=False)


def harmonize(raw,year,mapping):
    cols=[f'CB{i:03d}' for i in range(9)] if year==2008 else [f'db{i+1:03d}' for i in range(9)]
    a=raw[cols].copy(); high=3 if year==2008 else 4
    assert (a.isna()|a.isin(range(1,high+1))).all().all()
    for i,col in enumerate(cols):
        implied=pd.Series(False,index=raw.index)
        if i in (1,2):
            implied=a[col].isna() & a[cols[:i]].eq(1).any(axis=1)
        a.loc[implied,col]=1
        mapping.append(dict(item=i+1,activity=ACTIVITIES[i],year=year,source_field=col,raw_nonmissing=raw[col].notna().sum(),
                    inferred_no_difficulty=implied.sum(),raw_levels=high,common_grading=('1→0,2→1,3→2' if year==2008 else '1→0,2/3→1,4→2'),
                    binary_grading='1=no difficulty; higher valid answers=difficulty',missing_rule='Unanswered remains missing except skipped easier walk after explicit no difficulty on harder task'))
    b=raw[['ID','communityID']].copy().rename(columns={'ID':'id','communityID':'community'})
    for i,c in enumerate(cols):
        b[GRADES[i]]=a[c].map({1:0,2:1,3:2} if year==2008 else {1:0,2:1,3:1,4:2})
        b[ITEMS[i]]=a[c].gt(1).astype(float).where(a[c].notna())
    assert not b.id.duplicated().any()
    return b


def add_outcome(f):
    f=f.copy()
    x=f[ITEMS].to_numpy(int); y=f[FUTURE].to_numpy(int)
    assert np.isin(x,[0,1]).all() and np.isin(y,[0,1]).all()
    f['positive']=x.sum(axis=1); f['grade18']=f[GRADES].sum(axis=1,min_count=9)
    f['turnover']=(x!=y).sum(axis=1)
    assert f.grade18.between(0,18).all() and f.turnover.between(0,9).all()
    np.testing.assert_array_equal(x,f[GRADES].gt(0).to_numpy(int))
    return f


def pilot_sources(flow,mapping):
    directory=ROOT.parents[1]/'inputs'/'pilot'
    rar,=directory.rglob('*All_data*rar'); zipfile,=directory.rglob('*resurvey*zip')
    identifiers=['ID','communityID']; early=[f'CB{i:03d}' for i in range(9)]; later=[f'db{i+1:03d}' for i in range(9)]
    r=raw2008(rar,'Healthstatus',identifiers+early)
    d=raw2008(rar,'Demographics',identifiers+['A002_a','Rgender','province_pinyin'])
    d=d.rename(columns={'ID':'id','communityID':'community','province_pinyin':'province'})
    d['age']=(2008-d.A002_a).where(d.A002_a.between(1888,2008)); d['sex']=d.Rgender.map({1:1,2:0})
    assert d.id.is_unique
    with ZipFile(zipfile) as z:
        s=pd.read_stata(BytesIO(z.read('Health_Status_and_Functioning.dta')),columns=identifiers+later,convert_categoricals=False)
        questionnaire_modules=z.namelist()
    b=harmonize(r,2008,mapping); follow=harmonize(s,2012,mapping)
    q0=d.merge(b,on=['id','community'],how='left',validate='1:1',indicator='has_module')
    eligible=q0[q0.age.ge(45)&q0.sex.notna()&q0[GRADES].notna().all(axis=1)].copy()
    event=follow[['id','community',*ITEMS]].rename(columns=dict(zip(ITEMS,FUTURE)))
    known=eligible.merge(event,on=['id','community'],how='left',validate='1:1',indicator='follow')
    complete=known[FUTURE].notna().all(axis=1)
    both_id=b[['id','community']].merge(event,on='id',validate='1:1'); assert (both_id.community_x==both_id.community_y).all()
    complete_ids=b.loc[b[GRADES].notna().all(axis=1),'id']; follow_ids=event.loc[event[FUTURE].notna().all(axis=1),'id']
    stats={'baseline_demographic_records':len(d),'baseline_health_records':len(b),'followup_health_records':len(event),
        'identical_individual_ids_in_both_health_modules':len(both_id),'both_endpoints_complete_all_ages':int(complete_ids.isin(follow_ids).sum()),'baseline_age_missing':int(q0.age.isna().sum()),'baseline_age_ge45':int(q0.age.ge(45).sum()),
        'baseline_age_ge45_and_complete_9_and_sex':len(eligible),'baseline_eligible_no_followup_health_row':int(known.follow.eq('left_only').sum()),
        'baseline_eligible_followup_present_incomplete_9':int((known.follow.eq('both')&~complete).sum()),'both_endpoints_analyzed':int(complete.sum()),
        'communities_analyzed':known.loc[complete,'community'].nunique()}
    for item,count in stats.items(): flow.append(dict(cohort='pilot',metric=item,value=count))
    flow.extend([dict(cohort='pilot',metric='individual_visit_interval_months',value=np.nan,detail='2008 and 2012 survey waves verified; exact interview month fields not identified for both visits'),
                 dict(cohort='pilot',metric='confirmed_deaths_among_absent',value=np.nan,detail='Available paired health modules and archive manifest do not adjudicate death for all absent respondents; left unknown, never imputed to no change'),
                 dict(cohort='pilot',metric='age_method',detail='2008 minus reported birth year; exact birthday relative to interview unavailable'),
                 dict(cohort='pilot',metric='linkage_to_national',detail='Distinct participant ID systems; no cross-cohort individual crosswalk. Geographic exclusion sensitivity specified.'),
                 dict(cohort='pilot',metric='followup_archive_modules',detail='|'.join(questionnaire_modules))])
    for path in (rar,zipfile):
        with path.open('rb') as source: digest=hashlib.file_digest(source,'sha256').hexdigest()
        flow.append(dict(cohort='pilot',metric='source_fingerprint',value=path.stat().st_size,detail=path.name+' | sha256 '+digest))
    p=add_outcome(known[complete]);p['months']=np.nan;p['cohort']='pilot_2008_2012';p['split']='test';p['community']='P'+p.community
    return p


def national(flow):
    f=q.read(EXT/'data/features.csv.gz').query("domain=='mobility' and year in (2011,2015)")
    p=q.read(OLD/'data/panel.csv.gz'); sp=q.read(OLD/'data/community_split.csv')[['community','split']]
    keys=['id','community','year']; f=f.merge(p[keys+['province','age','sex','iwy','iwm']],on=keys,validate='1:1').merge(sp,on='community',validate='m:1')
    f['visit_month']=f.iwy*12+f.iwm
    item=[f'item{i}' for i in range(9)]; grade=[f'mob_grade{i}' for i in range(9)]
    b=f.loc[f.year.eq(2011)].rename(columns=dict(zip(item,ITEMS))); follow=f.loc[f.year.eq(2015),['id','community','visit_month',*item]].rename(columns={'visit_month':'endmonth',**dict(zip(item,FUTURE))})
    for i,k in enumerate(grade): b[GRADES[i]]=b[k].map({0:0,1:1,2:1,3:2})
    g=b.merge(follow,on=['id','community'],how='inner',validate='1:1').dropna(subset=['age','sex',*GRADES,*FUTURE]);g=add_outcome(g);g['months']=g.endmonth-g.visit_month
    for src,n in g.groupby('split'):
        for metric,val in [('analyzed',len(n)),('communities',n.community.nunique()),('interval_min_months',n.months.min()),('interval_median_months',n.months.median()),('interval_max_months',n.months.max())]:
            flow.append(dict(cohort='national_'+src,metric=metric,value=val))
    assert set(g.loc[g.split.eq('test'),'id']).isdisjoint(g.loc[g.split.eq('train'),'id']);g['cohort']='national_2011_2015'
    return g


def fit_models(train,folds):
    f=train.copy();xx=f[ITEMS].to_numpy();y=f[FUTURE].to_numpy(); code=networks.state_code(xx); fold=f.community.map(folds).to_numpy()
    assert np.isfinite(fold).all() and len(set(fold))==5
    states=np.array(list(itertools.product((0,1),repeat=9))); distance=(states[:,None,:]!=states[None,:,:]).sum(axis=2)
    def scores(use):
        net=networks.fit_network(xx[use],y[use],True);h,ll=networks.distribution(net);p=np.exp(-ll)
        np.testing.assert_allclose(p.sum(axis=1),1); exp=(p*distance).sum(axis=1)
        return net,h,exp
    for i in range(5):
        _,h,ex=scores(fold!=i);target=fold==i;f.loc[target,'H']=h[code[target]];f.loc[target,'expected']=ex[code[target]]
    net,h,ex=scores(np.ones(len(f),bool));base=['age','grade18']; cat=['sex','positive']
    models={}
    for name,extra in [('M0',[]),('M1',['H']),('M2',GRADES),('M3',['expected']),('M4',['expected','H'])]:
        setting=q.fit_settings(f,base+extra,cat,{'age','grade18','H','expected'})
        beta=q.ridge(q.model.transform(f,setting),f.turnover.to_numpy()); models[name]={'design':setting,'beta':beta.tolist()}
    frozen={'network':net,'models':models,'train_n':len(train),'train_communities':train.community.nunique(),'H_lookup':h.tolist(),'expected_lookup':ex.tolist()}
    return frozen


def bootstrap_weights(frame):
    groups,inv=np.unique(frame.community,return_inverse=True);g=len(groups)
    weights=np.random.default_rng(20261120).multinomial(g,np.full(g,1/g),size=BOOT);return inv,weights


def boot_mean(vec,mask,inv,w):
    counts=np.bincount(inv,weights=mask,minlength=w.shape[1]);sums=np.bincount(inv,weights=vec*mask,minlength=w.shape[1]);den=w@counts
    return np.divide(w@sums,den,out=np.full(len(w),np.nan),where=den>0)


def ci(x):return np.nanquantile(x,[.025,.975])


def metrics(f,subset,fitname,score,store,cal,sub):
    inv,w=bootstrap_weights(f);y=f.turnover.to_numpy();sel=np.ones(len(f),bool);preds={};loss={}
    code=networks.state_code(f[ITEMS].to_numpy());f=f.copy();f['H']=np.asarray(score['H_lookup'])[code];f['expected']=np.asarray(score['expected_lookup'])[code]
    context=dict(training=fitname,validation=subset,n=len(f),communities=f.community.nunique(),train_n=score['train_n'],train_communities=score['train_communities'])
    for model,b in score['models'].items():
        pred=np.clip(q.model.transform(f,b['design'])@np.asarray(b['beta']),0,9);preds[model]=pred;loss[model]=(y-pred)**2
        gains=loss['M0']-loss[model];gboot=boot_mean(gains,sel,inv,w);rrboot=100*gboot/boot_mean(loss['M0'],sel,inv,w)
        lo,hi=ci(gboot);rl,rh=ci(rrboot);mse=float(loss[model].mean());calbeta=np.linalg.lstsq(np.c_[np.ones(len(f)),pred],y,rcond=None)[0]
        after3=loss['M3']-loss[model] if model=='M4' else None
        row=dict(**context,model=model,observed_mean=y.mean(),mean_prediction=pred.mean(),mse=mse,rmse=np.sqrt(mse),mae=np.mean(abs(y-pred)),r2=1-mse/y.var(),gain=gains.mean(),lower=lo,upper=hi,
                 relative_gain=100*gains.mean()/loss['M0'].mean(),relative_lower=rl,relative_upper=rh,calibration_intercept=calbeta[0],calibration_slope=calbeta[1]);store.append(row)
        p_one=q.clustered(gains,f.community)['p'];row['p_two_sided_nominal']=min(1.,2*min(p_one,1-p_one)) if model!='M0' else np.nan
        if after3 is not None:
            row['gain_after_expected']=after3.mean();row['gain_after_expected_lower'],row['gain_after_expected_upper']=ci(boot_mean(after3,sel,inv,w))
        bands=pd.qcut(pred,10,labels=False,duplicates='drop')
        for bindex in np.unique(bands):
            selected=bands==bindex;cal.append(dict(training=fitname,validation=subset,model=model,bin=bindex+1,n=int(selected.sum()),predicted=pred[selected].mean(),observed=y[selected].mean()))
    delta=loss['M0']-loss['M1']
    for dim,levels in [('sex',{'female':f.sex.eq(0),'male':f.sex.eq(1)}),('age',{'45-59':f.age.lt(60),'60-74':f.age.between(60,74),'75+':f.age.ge(75)})]:
        ref=None
        for label,ma in levels.items():
            mask=ma.to_numpy();b=boot_mean(delta,mask,inv,w);d=delta[mask].mean();lo,hi=ci(b)
            if ref is None:ref=(label,d,b)
            diff=d-ref[1];dl,dh=ci(b-ref[2]);sub.append(dict(training=fitname,validation=subset,dimension=dim,level=label,n=mask.sum(),communities=f.loc[mask,'community'].nunique(),gain=d,lower=lo,upper=hi,reference=ref[0],diff=diff,diff_lower=dl,diff_upper=dh))
    return f[['id','community','age','sex','grade18','positive','H','expected','turnover','months']].assign(training=fitname,validation=subset,**preds)


def main():
    for target in T,D,M:target.mkdir(exist_ok=True,parents=True)
    flow=[];mapping=[];p=pilot_sources(flow,mapping);g=national(flow);write(flow,'flow');write(mapping,'mapping')
    folds=json.loads((EXT/'models/domain_networks.json').read_text(encoding='utf8'))['folds']
    train=g[g.split.eq('train')];test=g[g.split.eq('test')];target={'浙江省','甘肃省'};assert target<=set(train.province)
    result=[];cal=[];sub=[];preds=[];bundles={}
    for train_name,fr in [('all_development',train),('exclude_zhejiang_gansu',train[~train.province.isin(target)])]:
        fit=fit_models(fr,folds);bundles[train_name]=fit
        for dest_name,view in [('national_holdout',test),('two_province_pilot',p)]:
            preds.append(metrics(view,dest_name,train_name,fit,result,cal,sub))
    out=pd.concat(preds,ignore_index=True)
    assert (out[[f'M{i}' for i in range(5)]].notna().all().all() and not out.duplicated(['training','validation','id']).any())
    out.to_csv(D/'pilot_predictions.csv.gz',index=False)
    (M/'pilot_models.json').write_text(json.dumps(bundles,ensure_ascii=False,allow_nan=False),encoding='utf8')
    write(result,'performance');write(cal,'calibration');write(sub,'subgroups')
    print(pd.DataFrame(result).query("model=='M1'")[['training','validation','n','gain','lower','upper','relative_gain']].to_string(index=False))


if __name__=='__main__': main()
