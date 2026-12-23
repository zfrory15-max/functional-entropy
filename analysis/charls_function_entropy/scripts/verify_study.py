"""Independently evaluate the frozen networks and all calendar comparisons.

Replays frozen continuous predictions and refits the five prespecified
clinical logistic pairs independently.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import brentq, root
from scipy.special import expit, logit, softmax
from scipy.stats import hypergeom, rankdata, t

ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT.parent/"charls_entropy_extension"
OLD=ROOT.parent/"charls_entropy_validation"
sys.path.insert(0,str(OLD/"scripts"))
from model import transform
sys.path.append(str(EXT/'scripts'))
from binary_models import Design
from quantitative import fit_settings

TABLE=ROOT/"tables"
ITEM=[f"item{i}" for i in range(9)]
GRADE=[f"mob_grade{i}" for i in range(9)]
MODES=["M0","M1","M2","M3","M4"]
START={2:(2011,2013),3:(2015,2018),4:(2011,2015),5:(2013,2018),7:(2011,2018)}
DIMS=["year","endyear"]
SEED=20261120


def read(path): return pd.read_csv(path,dtype={"id":str,"community":str},low_memory=False)
def table(name): return read(TABLE/(name+".csv"))
def equal(a,b): np.testing.assert_allclose(a,b,atol=1.e-9,rtol=4.e-8)


def adjust(p):
    p=np.array(p); order=np.argsort(p); result=np.empty_like(p)
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def theoretical(bundle):
    # Work explicitly with the full cross-product of input and future states.
    bits=np.array(list(itertools.product([0,1],repeat=9)))
    bias=np.array(bundle["intercept"]); auto=np.array(bundle["autoregression"]); edge=np.asarray(bundle["edges"])
    equal(edge,edge.T); equal(np.diag(edge),0)
    eta=np.broadcast_to(bits@bias,(512,512)).copy()
    eta+=(bits*auto)@bits.T + np.einsum("ij,jk,ik->i",bits,edge,bits)/2
    prob=softmax(eta,axis=1)
    equal(prob.sum(axis=1),1)
    entropy=-np.sum(prob*np.log(prob),axis=1)/np.log(512)
    dist=np.count_nonzero(bits[:,None,:]!=bits[None,:,:],axis=2)
    expected=np.einsum("ab,ab->a",prob,dist)
    assert np.logical_and(entropy>=0,entropy<=1+1e-12).all()
    return entropy,expected,-np.log(prob)


def loss_audit(z,community,sites,mult,first,second):
    diff=first-second; gain=diff.mean()
    codes=pd.Index(sites).get_indexer(community); assert codes.min()>=0
    numerator=np.bincount(codes,weights=diff,minlength=len(sites))
    size=np.bincount(codes,minlength=len(sites))
    lower,upper=np.quantile((mult@numerator)/(mult@size),[.025,.975])
    g=int((size>0).sum())
    se=np.linalg.norm(numerator-size*gain)*np.sqrt(g/(g-1))/len(diff)
    p=2*t.sf(abs(gain/se),g-1) if se>0 else 1.
    equal(z[["mse_ref","mse","gain","lo","hi","p"]].to_numpy(float),
          [first.mean(),second.mean(),gain,lower,upper,p])


def national():
    f=read(EXT/"data/features.csv.gz")
    f=f.loc[f.domain.eq("mobility"),["id","year","community","score","mobility_grade_sum",*ITEM,*GRADE]]
    split=read(OLD/"data/community_split.csv")
    f=f.merge(split[["community","split"]],on="community",validate="m:1")
    assert not f.duplicated(["id","year"]).any() and f.groupby("id").split.nunique().eq(1).all()
    crossed=int(f.groupby("id").community.nunique().gt(1).sum());assert crossed==0
    assert split.community.is_unique and set(split.split)=={"train","test"}
    assert split.split.eq("test").sum()==round(0.30*len(split))
    assert set(f.loc[f.split.eq("train"),"id"]).isdisjoint(f.loc[f.split.eq("test"),"id"])
    sites=sorted(split.loc[split.split.eq("test"),"community"]); mult=np.random.default_rng(SEED).multinomial(len(sites),np.full(len(sites),1/len(sites)),size=3000)
    folds=json.loads((OLD/"models/model_bundle.json").read_text(encoding="utf-8"))["folds"]
    assert set(folds)==set(split.loc[split.split.eq("train"),"community"])
    equal(f[ITEM].sum(axis=1),f.score); equal(f[GRADE].sum(axis=1),f.mobility_grade_sum)
    original=read(OLD/"data/panel.csv.gz")
    f=f.merge(original[["id","community","year","iwy","iwm","age","chronic","sex","education","rural"]],on=["id","community","year"],validate="1:1")
    f["code_ref"]=f[ITEM].to_numpy(dtype=int)@(2**np.arange(8,-1,-1))
    f["month_ref"]=12*f.iwy+f.iwm
    f["current_positive"]=f.score
    pred=read(ROOT/"data/predictions.csv.gz"); actual=table("national"); cross=table("cross_window"); interp=table("interpolation")
    scores=read(ROOT/"data/network_scores.csv.gz"); networks=json.loads((ROOT/"models/networks.json").read_text(encoding="utf-8"))
    regressions=json.loads((ROOT/"models/regressions.json").read_text(encoding="utf-8"))
    assert len(pred)>0 and pred.id.notna().all() and not pred.duplicated(["id",*DIMS]).any()
    assert len(actual)==30 and len(cross)==30 and len(interp)==2
    test=f[f.split.eq("test")].copy()
    balanced=int(test.groupby("id").year.nunique().eq(4).sum())
    maps={h:theoretical(networks[str(h)]["network"]) for h in START}
    for h,(a,b) in START.items():
        z=f.merge(scores.query("h==@h"),on=["id","year","community"],validate="1:1")
        assert len(z)==len(f); code=z.code_ref.to_numpy()
        equal(z.H,maps[h][0][code]); equal(z.E,maps[h][1][code])
        use=z.year.eq(a)&z.split.eq("train")
        assert z.H_oof.notna().equals(use)
        for i,fold_net in enumerate(networks[str(h)]["crossfit_networks"]):
            mask=use&z.community.map(folds).eq(i)
            hm,em,_=theoretical(fold_net)
            equal(z.loc[mask,"H_oof"],hm[code[mask]]); equal(z.loc[mask,"E_oof"],em[code[mask]])

    for (a,b),p in pred.groupby(DIMS):
        h=b-a; ids=test.loc[test.year.eq(b),["id","community","month_ref","code_ref",*ITEM]]
        d=test[test.year.eq(a)].merge(ids,on=["id","community"],suffixes=("","_end"),validate="1:1").sort_values("id")
        p=p.sort_values("id")
        assert d.id.tolist()==p.id.tolist()
        equal(d.month_ref_end-d.month_ref,p.months)
        x=d[ITEM].to_numpy(int); y=d[[q+"_end" for q in ITEM]].to_numpy(int)
        endcode=d.code_ref_end.to_numpy(int); startcode=d.code_ref.to_numpy(int)
        change=np.count_nonzero(x!=y,axis=1)
        equal(change,p.y);equal(np.sum((x==0)&(y==1),axis=1),p.onset);equal(p.y,p.onset+p.recovery)
        model_preds={}
        for training_h in START:
            entropy,expected,nll=maps[training_h]
            d["H"]=entropy[startcode];d["E"]=expected[startcode]
            fits=regressions[str(training_h)]; calc={}
            for m in (MODES if training_h==h else MODES[:2]):
                fit=fits[m]
                calc[m]=np.clip(transform(d,fit["setting"])@fit["beta"],0,9)
                if training_h==h: equal(calc[m],p[m])
            model_preds[training_h]=calc
            row=cross.query("year==@a and endyear==@b and train_h==@training_h").iloc[0]
            loss_audit(row,d.community,sites,mult,(change-calc["M0"])**2,(change-calc["M1"])**2)
            if training_h==h:
                equal(d.H,p.H); equal(d.E,p.E); equal(nll[startcode,endcode],p.nll)
                for _,row in actual.query("year==@a and endyear==@b").iterrows():
                    loss_audit(row,d.community,sites,mult,(change-calc[row.reference])**2,(change-calc[row.model])**2)
        if h in (3,5):
            # Midpoint linear interpolation applies to each individual's prediction before calculating MSE.
            left,right=(2,4) if h==3 else (4,7); w=(right-h)/(right-left)
            mix={m:model_preds[left][m]*w+model_preds[right][m]*(1-w) for m in MODES[:2]}
            row=interp.query("h==@h").iloc[0]
            equal([row.lower_h,row.upper_h,row.lower_weight],[left,right,w])
            loss_audit(row,d.community,sites,mult,(change-mix["M0"])**2,(change-mix["M1"])**2)
    primary=actual.query("h in [4,5,7] and reference=='M0' and model=='M1'")
    equal(primary.holm_p,adjust(primary.p)); assert actual.holm_p.notna().sum()==3
    return {"pairs":len(pred),"participants":pred.id.nunique(),"communities":pred.community.nunique(),"balanced_four_waves":balanced,
            "people_in_multiple_national_communities":crossed,"people_in_both_development_and_test":0,"duplicate_person_start_end_pairs":0,
            "frozen_networks_replayed":5,"training_fold_networks_replayed":25,"national_comparisons":len(actual),"cross_window_cells":len(cross),"interpolation_windows":len(interp)}


def logistic_score(x,y,penalty):
    # Score equations and exact Jacobian, using a different solver from the analysis.
    r=np.full(x.shape[1],float(penalty)); r[0]=0.
    def evaluate(beta):
        p=expit(x@beta)
        return x.T@(p-y)+r*beta, x.T@((p*(1-p))[:,None]*x)+np.diag(r)
    fit=root(evaluate,np.zeros(len(r)),jac=True,method='lm',options={'ftol':1e-12,'xtol':1e-12})
    assert fit.success and np.max(abs(evaluate(fit.x)[0]))<1.e-6
    return fit.x


def clinical_predictions(performance):
    # Derive risk sets directly from the older panel and item files, independent of clinical.py's builders.
    panel=read(OLD/'data/panel.csv.gz'); split=read(OLD/'data/community_split.csv')
    sites=sorted(split.loc[split.split.eq('test'),'community'])
    mult=np.random.default_rng(SEED).multinomial(len(sites),np.full(len(sites),1/len(sites)),size=3000)
    frozen=json.loads((ROOT/'models/clinical_models.json').read_text(encoding='utf-8'))['horizons']
    items=read(EXT/'data/features.csv.gz').query("domain=='mobility'")
    scores=read(ROOT/'data/network_scores.csv.gz')
    key=['id','community','year']
    fields=['age','sex','education','rural','chronic','iwy','iwm','adl_count']
    base=panel.loc[panel.age.ge(45)&panel.adl_count.eq(0),key+fields].merge(items[key+['score','mobility_grade_sum']],on=key,validate='1:1')
    base=base.merge(split[['community','split']],on='community',validate='m:1')
    follow=panel[['id','year','adl','adlab_c','iwy','iwm']].copy()
    recent=follow.year.eq(2020)
    count=follow.loc[recent,'adlab_c'];recode=count.gt(0).where(count.between(0,6)).astype(float)
    equal(follow.loc[recent,'adl'],recode)
    follow=follow.rename(columns={'adl':'y','iwy':'fy','iwm':'fm'}).dropna(subset=['y'])
    for h,(start,end) in START.items():
        def risk_set(a,b):
            entrants=base[base.year.eq(a)].merge(scores.loc[scores.h.eq(h),key+['H','H_oof']],on=key,validate='1:1')
            return entrants.merge(follow.loc[follow.year.eq(b),['id','y','fy','fm']],on='id',validate='1:1')
        train=risk_set(start,end).query("split=='train'").copy()
        train['H']=train.H_oof
        models={}
        saved=frozen[str(h)]
        assert (saved['start_year'],saved['end_year'],saved['n_train'])==(start,end,len(train))
        for m,additional in [('M0',[]),('M1',['H'])]:
            design=Design(train,['age','chronic','mobility_grade_sum',*additional],['age','mobility_grade_sum','H'],['score'])
            models[m]=(design,logistic_score(design.transform(train),train.y.to_numpy(),1))
            equal(models[m][1],saved['models'][m]['beta'])
        for row in performance[performance.h.eq(h)&performance.end_year.le(2020)].itertuples():
            z=risk_set(row.start_year,row.end_year).query("split=='test'")
            y=z.y.to_numpy();events=np.sum(y);n=len(y);d=[]
            assert row.ntrain==len(train) and row.n==n and row.events==events
            equal(np.quantile(12*(z.fy-z.iwy)+z.fm-z.iwm,[.1,.5,.9]),[row.months_p10,row.months_median,row.months_p90])
            for m,(design,beta) in models.items():
                p=expit(design.transform(z)@beta); lin=logit(p)
                auc=(rankdata(p)[y==1].sum()-events*(events+1)/2)/(events*(n-events))
                inter=brentq(lambda b: expit(lin+b).mean()-y.mean(),-40,40)
                slope=logistic_score(np.column_stack([np.ones(n),lin]),y,0)[1]
                d.append((p-y)**2)
                equal([p.mean(),d[-1].mean(),auc,inter,slope],
                      [getattr(row,m+'_'+i) for i in ['mean_risk','brier','auc','cal_intercept','cal_slope']])
            paired=pd.Series(d[0]-d[1],index=z.index); site=paired.groupby(z.community)
            delta=paired.mean();g=site.ngroups
            se=np.sqrt(g/(g-1)*((site.sum()-delta*site.size())**2).sum())/n
            boots=(mult@site.sum().reindex(sites,fill_value=0).to_numpy())/(mult@site.size().reindex(sites,fill_value=0).to_numpy())
            equal([delta,*np.quantile(boots,[.025,.975]),2*t.sf(abs(delta/se),g-1)],
                  [row.brier_gain,row.lower95,row.upper95,row.p_two_sided])


def other_samples():
    pilot=read(ROOT/"data/pilot_predictions.csv.gz"); perf=table("pilot_performance"); flow=table("pilot_flow")
    assert not pilot.duplicated(["id","training","validation"]).any()
    pilot_flow=flow[flow.cohort=="pilot"].drop_duplicates("metric").set_index("metric").value
    assert pilot_flow.baseline_age_ge45_and_complete_9_and_sex==pilot_flow.both_endpoints_analyzed+pilot_flow.baseline_eligible_followup_present_incomplete_9+pilot_flow.baseline_eligible_no_followup_health_row
    assert len(perf)==20
    for (tr,va),z in pilot.groupby(["training","validation"]):
        rr=perf[(perf.training==tr)&(perf.validation==va)]
        base=(z.turnover-z.M0)**2
        labels,codes=np.unique(z.community,return_inverse=True); n=len(labels)
        mult=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=3000)
        for row in rr.itertuples():
            assert row.n==len(z) and row.communities==n
            delta=base-(z.turnover-z[row.model])**2
            bs=(mult@np.bincount(codes,weights=delta))/(mult@np.bincount(codes))
            equal([row.mse,row.gain,row.lower,row.upper],[base.mean()-delta.mean(),delta.mean(),*np.quantile(bs,[.025,.975])])
        if va=="two_province_pilot": assert len(z)==pilot_flow.both_endpoints_analyzed and n>0
    p=table("clinical_performance"); f=table("clinical_flow"); c=table("clinical_calibration"); a=table("clinical_availability")
    assert a.available.sum()==len(p) and len(c)==20*len(p)
    clinical_predictions(p)
    for row in p.itertuples():
        sub=c[(c.h==row.h)&(c.start_year==row.start_year)&(c.end_year==row.end_year)]
        for model,z in sub.groupby("model"):
            assert z.n.sum()==row.n;equal((z.observed*z.n).sum(),row.events)
            equal(np.average(z.predicted,weights=z.n),getattr(row,model+"_mean_risk"))
        equal(row.brier_gain,row.M0_brier-row.M1_brier)
        fl=f.query("split=='test' and start_year==@row.start_year and end_year==@row.end_year").iloc[0]
        assert row.n==fl.adl_paired and row.events==fl.adl_events
    for r in f.itertuples():
        assert r.adl_paired+r.adl_end_dead_confirmed+r.adl_brief_no_health+r.adl_alive_no_interview+r.adl_vital_unknown_uninterviewed+r.adl_interviewed_outcome_missing+r.adl_repeat_w6_outcome_excluded==r.baseline_adl_complete_noncase
        if r.end_year<=2018: assert r.mobility_paired+r.mobility_end_dead_confirmed+r.mobility_brief_no_health+r.mobility_alive_no_interview+r.mobility_vital_unknown_uninterviewed+r.mobility_interviewed_outcome_missing+r.mobility_repeat_w6_outcome_excluded==r.mobility_complete
    cohort=pilot[pilot.validation.eq("two_province_pilot")]
    return {"pilot_people":int(cohort.id.nunique()),"pilot_communities":int(cohort.community.nunique()),"pilot_training_validation_models":len(perf),"clinical_windows_computed":len(p),
            "clinical_windows_unavailable":int((~a.available).sum()),"clinical_calibration_bins":len(c),
            "clinical_ridge_models_independently_refitted":2*len(START)}


def supplementary():
    imp=table("importance"); omni=table("subgroup_omnibus")
    for _,g in imp.groupby(["year","endyear","model_blocks"]):
        equal(g.share_pct.sum(),100); equal(g.shapley_delta.sum(),g.mse_null.iloc[0]-g.mse_full.iloc[0])
    equal(omni.holm_p,adjust(omni.p)); assert len(omni)==4
    h=table("supp_hierarchy"); assert h.violating.between(0, h.n).all()
    f=table("supp_flow"); pairs=table("pair_counts"); j=f.loc[f.split.eq("test")].merge(pairs,on=DIMS,validate="1:1")
    np.testing.assert_array_equal(j.observed,j.n)
    addenda={}
    if (TABLE/"supp_sensitivity.csv").exists():
        s=table("supp_sensitivity")
        assert len(s)==36 and len(s.analysis.unique())==6
        equal(s.gain,s.mse_base-s.mse_H)
        main=table("national").query("model=='M1' and reference=='M0'")
        z=s.query("analysis=='primary'").merge(main,on=DIMS,suffixes=('_s','_n'),validate='1:1')
        equal(z.gain_s,z.gain_n);equal(z.lower,z.lo);equal(z.upper,z.hi)
        complete=s.query("analysis=='balanced_panel'").n
        assert complete.nunique()==1 and complete.iloc[0]>0
        addenda["sensitivity_rows"]=len(s)
    return {"shapley_sums":"100 percent in each of 12 decompositions","subgroup_omnibus_dimensions":len(omni),"walking_hierarchy_exceptions":int(h.violating.sum()),**addenda}


@lru_cache(maxsize=None)
def expected_pattern_entropy(total,pattern_count):
    k=np.arange(1,13)
    return np.sum((-k/12*np.log(k/12))*hypergeom.pmf(k,total,pattern_count,12))/(9*np.log(2))


def community_analysis():
    r=table('community_prediction');assert r.groupby('endpoint').size().to_dict()=={'incident_ADL_fraction':8,'turnover':6}
    p=read(OLD/'data/panel.csv.gz');split=read(OLD/'data/community_split.csv'); f=read(EXT/'data/features.csv.gz').query("domain=='mobility'")
    key=['id','year','community']; cov=['age','sex','rural','higher_education','chronic','score','mobility_grade_sum']
    p['higher_education']=p.education.ge(3).astype(float).where(p.education.notna())
    f=f[key+['score','mobility_grade_sum',*ITEM]].merge(p[key+cov[:5]+['adl_count']],on=key,validate='1:1')
    f=f.merge(split[['community','split']],on='community',validate='m:1')
    # Only pattern multiplicities matter; the bit order can be reversed independently.
    f['pattern']=f[ITEM].to_numpy(int)@(2**np.arange(9))
    sites=sorted(split.loc[split.split.eq('test'),'community']);counts=np.random.default_rng(SEED).multinomial(len(sites),np.full(len(sites),1/len(sites)),size=3000)
    fits={}
    for row in r.itertuples():
        a,b=row.year,row.endyear; start=f.loc[f.year.eq(a)].copy().set_index('id')
        if row.endpoint=='turnover':
            end=f.loc[f.year.eq(b)].set_index('id')[ITEM].reindex(start.index)
            common=end.notna().all(axis=1)
            start['y']=start[ITEM].ne(end).sum(axis=1).where(common)
        else:
            start=start.loc[start.adl_count.eq(0)].copy()
            start['y']=p.loc[p.year.eq(b)].set_index('id').adl
        by=start.groupby('community'); groups=by[cov].mean()
        groups['base']=by.size();groups['followed']=by.y.count();groups['y']=by.y.mean();groups['split']=by.split.first()
        groups=groups.loc[groups.base.ge(12)&groups.followed.gt(0)].copy()
        freq=start.loc[start.community.isin(groups.index)].groupby(['community','pattern']).size().rename('k').reset_index()
        freq['ent']=[expected_pattern_entropy(int(n),int(k)) for n,k in zip(freq.community.map(groups.base),freq.k)]
        groups['H']=freq.groupby('community').ent.sum();groups['log_n']=np.log(groups.base)
        train=groups.query("split=='train'");test=groups.query("split=='test'")
        model_key=(row.endpoint,row.h); cap=9 if row.endpoint=='turnover' else 1
        if (a,b)==START[row.h]:
            fits[model_key]=[]
            for extra in [[],['H']]:
                settings=fit_settings(train,[*cov,'log_n',*extra],[],{'age','score','mobility_grade_sum','H'})
                x=transform(train,settings); penalty=np.eye(x.shape[1])[1:,:]
                beta=np.linalg.lstsq(np.vstack([x,penalty]),np.r_[train.y,np.zeros(len(penalty))],rcond=None)[0]
                fits[model_key].append((settings,beta,len(train)))
        losses=[]
        for settings,beta,n in fits[model_key]:
            assert n==row.training_communities
            losses.append((test.y-np.clip(transform(test,settings)@beta,0,cap))**2)
        delta=losses[0]-losses[1]
        boots=(counts@delta.reindex(sites,fill_value=0))/(counts@pd.Index(sites).isin(test.index).astype(int))
        equal([len(test),test.base.sum(),test.followed.sum(),test.y.mean(),test.H.mean(),losses[0].mean(),losses[1].mean(),delta.mean(),*np.quantile(boots,[.025,.975])],
              [row.communities,row.baseline_people,row.followed_people,row.mean_observed,row.mean_group_entropy,row.mse_base,row.mse_entropy,row.gain,row.lo,row.hi])
    return {'community_equal_weight_rows':len(r)}


def main():
    checks={**national(),**other_samples(),**supplementary(),**community_analysis()}
    provenance={}
    for src in [EXT/"data/features.csv.gz",OLD/"data/panel.csv.gz",OLD/"data/community_split.csv",ROOT/"models/networks.json",ROOT/"models/regressions.json",ROOT/'models/clinical_models.json',ROOT/'models/pilot_models.json']:
        with src.open("rb") as stream: provenance[str(src.relative_to(ROOT.parent)).replace("\\","/")]=hashlib.file_digest(stream,"sha256").hexdigest()
    log=dict(checks="passed",mode="analytic",**checks,sha256=provenance)
    (TABLE/"verification.json").write_text(json.dumps(log,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in log.items() if k!="sha256"},ensure_ascii=False))


if __name__=="__main__": main()
