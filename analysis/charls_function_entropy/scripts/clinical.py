"""Incident basic ADL difficulty among initial six-item complete noncases.

Use the default arguments to reproduce the analyses through 2020.
Risk sets and outcomes are independent of the availability of mobility nodes
at follow-up. Scores and transformations are frozen before testing.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT.parent / "charls_entropy_validation"
EXT = ROOT.parent / "charls_entropy_extension"
sys.path.insert(0, str(EXT / "scripts"))
from binary_models import Design, diagnostics, fit_logit, sigmoid
from national_core import weights as community_weights, resample, ci

IDTYPE = {"id":str, "community":str}
WINDOWS = {2:(2011,2013), 3:(2015,2018), 4:(2011,2015), 5:(2013,2018), 7:(2011,2018)}
PERIOD = {2:[(2013,2015),(2018,2020)], 3:[(2018,2021)], 4:[(2018,2022)],
          5:[(2015,2020),(2018,2023)], 7:[]}
W6_WORDS = ["dress","bathe","eat","bed","toilet","continence"]
W6_FIELDS = [f"db{i:03}" for i in range(1,12,2)]
W6_URL = "https://charls.charlsdata.com"
TABLE = ROOT/"tables"


def get_w6(path):
    dictionary = {"id":"CHARLS 12-digit longitudinal ID as text; crosswalk to national cohort before import",
                  "year":"Verified annual roster year 2021, 2022 or 2023. Supply consecutive annual rosters from 2021 through the last included year. Check and reconcile visits recorded under another calendar year against the release documentation before import.",
                  "interview_year":"Actual calendar year of full or brief visit. Must match the verified roster year; leave blank for no interview.",
                  "interview_month":"Actual calendar month (1 to 12) of full or brief visit; leave blank for no interview. The first classifiable full-health visit in the pooled W6 records supplies the person's sole W6 ADL endpoint. Conflicting outcomes in the earliest tied month require source review.",
                  "interview_type":"full_health / survey_without_health / no_interview from released questionnaire-completion flags; include the tracked roster, not only complete cases",
                  "vital_status":"alive / dead / unknown, as of the respective survey. Require a positive record for dead",
                  **{k:f"{v}: 1 no difficulty; 2 difficulty yet independent; 3 needs help; 4 cannot; unascertained must be NA, including pandemic-only/brief interviews" for k,v in zip(W6_FIELDS,W6_WORDS)}}
    pd.DataFrame(list(dictionary.items()),columns=["column","source_and_coding"]).to_csv(TABLE/"clinical_input_dictionary.csv",index=False)
    if path is None: return pd.DataFrame()
    d = pd.read_csv(path,dtype={"id":str})
    if not set(dictionary)<=set(d): raise ValueError(f"W6 input requires {list(dictionary)}")
    return adjudicate_w6(d)


def adjudicate_w6(records):
    """Retain one annual roster row per person and one time-ordered ADL endpoint across W6."""
    d=records.copy()
    if d.id.isna().any() or not d.id.astype(str).str.fullmatch(r"\d{12}").all():
        raise ValueError("W6 needs verified 12-digit longitudinal IDs")
    d["id"]=d.id.astype(str)
    for col in ["year","interview_year","interview_month",*W6_FIELDS]:
        d[col]=pd.to_numeric(d[col],errors="raise")
    if not d.year.isin([2021,2022,2023]).all() or len(d)==0:
        raise ValueError("W6 annual roster years must be 2021–2023")
    years=sorted(d.year.unique())
    if years!=list(range(2021,int(years[-1])+1)):
        raise ValueError("Earlier W6 annual rosters are required to identify the first classifiable visit. Supply consecutive packages starting in 2021.")
    if not d.interview_type.isin(["full_health","survey_without_health","no_interview"]).all() or not d.vital_status.isin(["alive","dead","unknown"]).all():
        raise ValueError("Unexpected W6 visit or vital-status code")
    full=d.interview_type.eq("full_health")
    visited=d.interview_type.ne("no_interview")
    if not d.loc[visited,"vital_status"].eq("alive").all():
        raise ValueError("W6 full or brief participant interviews require a living participant")
    if d.loc[~visited,["interview_year","interview_month"]].notna().any().any():
        raise ValueError("W6 roster records without an interview require blank actual interview dates")
    visits=d.loc[visited]
    if not visits.interview_year.eq(visits.year).all() or not visits.interview_month.isin(range(1,13)).all():
        raise ValueError("W6 interview date missing, invalid, or inconsistent with annual roster year. Reconcile the calendar-year assignment with original dates and release documentation before import.")
    if (d[W6_FIELDS].notna()&~d[W6_FIELDS].isin([1,2,3,4])).any().any() or d.loc[~full,W6_FIELDS].notna().any().any():
        raise ValueError("ADL codes 1–4 are allowed only for full W6 health interviews; use NA for unavailable items")
    first_death=d.loc[d.vital_status.eq("dead")].groupby("id").year.min()
    last_alive=d.loc[d.vital_status.eq("alive")].groupby("id").year.max()
    shared=first_death.index.intersection(last_alive.index)
    if first_death.loc[shared].le(last_alive.loc[shared]).any():
        raise ValueError("Conflicting W6 living and deceased records within one year or a later living record after death; reconcile event timing before import")
    d["adl"]=np.select([d[W6_FIELDS].gt(1).any(axis=1),d[W6_FIELDS].eq(1).all(axis=1)],[1.,0.],default=np.nan)
    date=(d.interview_year*12+d.interview_month).where(d.adl.notna())
    first=date.eq(date.groupby(d.id).transform("min"))
    if d.loc[first].groupby("id").adl.nunique().gt(1).any():
        raise ValueError("Conflicting classifiable ADL outcomes in the first W6 interview month. Verify the visit sequence against primary records.")
    d["repeat_w6_adl"]=d.adl.notna()&~first
    d["_priority"]=np.select([first,d.repeat_w6_adl,full,visited,d.vital_status.eq("dead"),d.vital_status.eq("alive")],range(6),default=6)
    d=d.sort_values(["id","year","_priority","interview_month"]).drop_duplicates(["id","year"]).copy()
    d.loc[d.repeat_w6_adl,"adl"]=np.nan
    assert d.loc[d.adl.notna(),"id"].is_unique
    return d.drop(columns="_priority")


def self_test_w6():
    """Exercise timing and denominator logic using invented records entirely in memory."""
    def row(person,year,month,items,visit="full_health",vital="alive"):
        return dict(id=f"{person:012}",year=year,interview_year=year if pd.notna(month) else np.nan,interview_month=month,
                    interview_type=visit,vital_status=vital,**dict(zip(W6_FIELDS,items)))
    missing=[np.nan]*6; clear=[1]*6; affected=[2]+missing[1:]
    records=pd.DataFrame([
        row(1,2021,4,[1]+missing[1:]),row(1,2021,5,affected),row(1,2021,6,clear),row(1,2022,2,clear),
        row(2,2021,7,missing,"survey_without_health"),row(2,2022,3,clear),row(2,2022,3,clear),
        row(3,2021,np.nan,missing,"no_interview","unknown"),row(3,2022,np.nan,missing,"no_interview","dead")])
    expected=adjudicate_w6(records)
    pd.testing.assert_frame_equal(expected.reset_index(drop=True),adjudicate_w6(records.iloc[::-1]).reset_index(drop=True))
    by_visit=expected.set_index(["id","year"])
    assert len(expected)==6 and expected.adl.notna().sum()==2
    assert by_visit.loc[(str(1).zfill(12),2021),"interview_month"]==5 and by_visit.loc[(str(1).zfill(12),2021),"adl"]==1
    repeat=by_visit.loc[(str(1).zfill(12),2022)]
    assert pd.isna(repeat.adl) and repeat.repeat_w6_adl and repeat.vital_status=="alive"
    assert by_visit.loc[(str(2).zfill(12),2022),"adl"]==0 and by_visit.loc[(str(3).zfill(12),2022),"vital_status"]=="dead"
    # Check participant flow for the test roster alongside an ordinary observed endpoint and a death.
    synthetic=expected[expected.year.eq(2022)].rename(columns={"adl":"y"}).copy()
    synthetic=synthetic.assign(split="test",score=1,adl=0,adl_count=0,community="synthetic",months=48,
                               future_nodes=False)
    outcome=flow(synthetic,2018,2022,4)[0]
    assert outcome["adl_paired"]==outcome["adl_repeat_w6_outcome_excluded"]==outcome["adl_end_dead_confirmed"]==1
    for invalid,reason in [
        (pd.concat([records,pd.DataFrame([row(1,2021,5,clear)])]),"Conflicting classifiable ADL"),
        (records.assign(interview_year=records.interview_year.mask(records.index==1,2022)),"inconsistent with annual roster"),
        (records[records.year.eq(2022)],"Earlier W6 annual rosters")]:
        try:
            adjudicate_w6(invalid)
        except ValueError as error:
            assert reason in str(error),str(error)
        else:
            raise AssertionError("Expected W6 source reconciliation to be required")
    print("Synthetic W6 adjudication and participant-flow tests passed; no CHARLS W6 records used.")


def data_sources(w6):
    panel=pd.read_csv(PRIOR/"data/panel.csv.gz",dtype=IDTYPE,low_memory=False)
    feat=pd.read_csv(EXT/"data/features.csv.gz",dtype=IDTYPE,usecols=["id","year","community","domain","score","mobility_grade_sum"])
    feat=feat.loc[feat.domain.eq("mobility")].drop(columns="domain")
    split=pd.read_csv(PRIOR/"data/community_split.csv",dtype={"community":str})
    base=panel[panel.age.ge(45)&panel.year.le(2018)].merge(feat,on=["id","year","community"],how="left",validate="1:1")
    base=base.merge(split[["community","split"]],on="community",validate="m:1")
    assert base.groupby("id").split.nunique().eq(1).all()
    harm_path=next((ROOT.parents[1]/"inputs/charls").glob("*H_CHARLS_D_Data.dta"))
    years=[2011,2013,2015,2018]
    fields=[f"r{i}iwstat" for i in range(1,5)]
    harm=pd.read_stata(harm_path,columns=["ID",*fields],convert_categoricals=False).set_index("ID")
    observations={}
    for yr in [*years,2020]:
        status=pd.DataFrame(index=harm.index)
        status["vital_status"]="unknown"
        if yr in years:
            flag=harm[fields[years.index(yr)]]
            status.loc[flag.isin([1,4]),"vital_status"]="alive"
            status.loc[flag.isin([5,6]),"vital_status"]="dead"
        else:
            status.loc[harm[fields].isin([5,6]).any(axis=1),"vital_status"]="dead"
        # A living later interview establishes survival at an earlier missed visit.
        later=panel.loc[panel.year.gt(yr),"id"].unique()
        visit=panel.loc[panel.year.eq(yr),["id","adl","iwy","iwm"]].set_index("id")
        status=status.reindex(status.index.union(visit.index).union(later))
        status["vital_status"]=status.vital_status.fillna("unknown")
        assert not status.loc[status.index.isin(np.union1d(later,visit.index)),"vital_status"].eq("dead").any()
        status.loc[status.index.isin(np.union1d(later,visit.index)),"vital_status"]="alive"
        status["interview_type"]=np.where(status.index.isin(visit.index),"full_health","no_interview")
        status=status.join(visit,how="left")
        status["future_nodes"]=status.index.isin(feat.loc[feat.year.eq(yr),"id"]) if yr<=2018 else False
        observations[yr]=status.rename_axis("id")
    if len(w6):
        for yr,g in w6.groupby("year"):
            status=g.set_index("id")[["adl","vital_status","interview_type","interview_year","interview_month","repeat_w6_adl"]].rename(columns={"interview_year":"iwy","interview_month":"iwm"})
            status["future_nodes"]=False
            observations[yr]=status
    return base,observations


def construct(base,observations,yr,end):
    baseline=base[base.year.eq(yr)].copy()
    future=observations[end].rename(columns={"adl":"y","iwy":"end_iwy","iwm":"end_iwm"})
    m=baseline.merge(future,on="id",how="left",validate="1:1")
    m["vital_status"]=m.vital_status.fillna("unknown")
    m["interview_type"]=m.interview_type.fillna("no_interview")
    m["future_nodes"]=m.future_nodes.eq(True)
    m["repeat_w6_adl"]=m["repeat_w6_adl"].eq(True) if "repeat_w6_adl" in m else False
    assert not(m.y.notna()&(~m.vital_status.eq("alive")|~m.interview_type.eq("full_health"))).any()
    m["months"]=(m.end_iwy-m.iwy)*12+(m.end_iwm-m.iwm)
    assert m.loc[m.y.notna()&m.months.notna(),"months"].gt(0).all()
    return m


def flow(m,yr,end,h):
    rows=[]
    for gs,z in m.groupby("split"):
        v=z[z.score.notna()]
        a=v[v.adl_count.eq(0)].copy()
        row=dict(h=h,start_year=yr,end_year=end,split=gs,interviewed_age45=len(z),mobility_complete=len(v),
                 baseline_adl_complete_noncase=len(a),baseline_adl_any=v.adl.eq(1).sum(),baseline_adl_unknown=v.adl.isna().sum(),
                 adl_observed=a.y.notna().sum(),adl_events=a.y.eq(1).sum(),adl_none=a.y.eq(0).sum(),at_risk_communities=a.community.nunique(),
                 adl_observed_communities=a.loc[a.y.notna(),"community"].nunique(),adl_months_median=a.loc[a.y.notna(),"months"].median(),
                 death_coverage="source_available" if end<=2018 or end>2020 else "confirmed_before_or_by_2018_only",
                 end_mobility_module=end<=2018)
        assert row["baseline_adl_complete_noncase"]+row["baseline_adl_any"]+row["baseline_adl_unknown"]==len(v)
        for prefix,group,obs in [("adl",a,a.y.notna()),("mobility",v,v.future_nodes)]:
            if prefix=="mobility" and end>2018: continue
            full=group.interview_type.eq("full_health")
            row[prefix+"_paired"]=int(obs.sum())
            row[prefix+"_end_dead_confirmed"]=int(group.vital_status.eq("dead").sum())
            row[prefix+"_alive_no_interview"]=int((group.vital_status.eq("alive")&group.interview_type.eq("no_interview")).sum())
            row[prefix+"_brief_no_health"]=int(group.interview_type.eq("survey_without_health").sum())
            repeat=group.repeat_w6_adl if prefix=="adl" else pd.Series(False,index=group.index)
            row[prefix+"_repeat_w6_outcome_excluded"]=int(repeat.sum())
            row[prefix+"_interviewed_outcome_missing"]=int((full&~obs&~repeat).sum())
            row[prefix+"_vital_unknown_uninterviewed"]=int(group.vital_status.eq("unknown").sum())
            assert sum(row[prefix+"_"+s] for s in ["paired","end_dead_confirmed","alive_no_interview","brief_no_health","repeat_w6_outcome_excluded","interviewed_outcome_missing","vital_unknown_uninterviewed"])==len(group)
        rows.append(row)
    return rows


def pair_loss(y,p,q,frame,sites,weights):
    d=(y-p)**2-(y-q)**2
    labels, inverse=np.unique(frame.community,return_inverse=True)
    se=np.linalg.norm(np.bincount(inverse,weights=d-d.mean()))*np.sqrt(len(labels)/(len(labels)-1))/len(d)
    lo,hi=ci(resample(frame,d[:,None],sites,weights)[:,0])
    return dict(brier_gain=d.mean(),lower95=lo,upper95=hi,
                p_two_sided=2*t.sf(abs(d.mean()/se),len(labels)-1) if se else 1.)


def fit(z):
    result={}
    assert z.H_oof.notna().all()
    z=z.copy(); z["H"]=z.H_oof
    for key in ["M0","M1"]:
        num=["age","chronic","mobility_grade_sum"]+(["H"] if key=="M1" else [])
        spec=Design(z,num,smooth=["age","mobility_grade_sum","H"],scores_as_categories=["score"])
        result[key]=(spec,fit_logit(spec.transform(z),z.y.to_numpy(float)))
    return result


def serialize_models(models):
    archive={}
    for key,(spec,beta) in models.items():
        archive[key]={'design':{
            'numbers':{f:[float(m),np.asarray(k).tolist(),bool(a)] for f,(m,k,a) in spec.numbers.items()},
            'saturated':{f:v.tolist() for f,v in spec.saturated.items()},
            'levels':{f:v.tolist() for f,v in spec.levels.items()},
            'means':spec.means.tolist(),'scales':spec.scales.tolist()},'beta':beta.tolist()}
    return archive


def frozen_risk(z,parameters):
    """Apply one archived M0/M1 to baseline records with the corresponding frozen H."""
    design=Design.__new__(Design)
    cfg=parameters['design']; design.numbers=cfg['numbers']
    for group in ['saturated','levels']:
        setattr(design,group,{f:np.asarray(v) for f,v in cfg[group].items()})
    design.means=np.asarray(cfg['means']); design.scales=np.asarray(cfg['scales'])
    return sigmoid(design.transform(z)@np.asarray(parameters['beta']))


def assess(z,models,h,yr,end,stage,ntrain,sites,weights,archive):
    y=z.y.to_numpy(float); prediction={}; calibration=[]
    row=dict(h=h,start_year=yr,end_year=end,stage=stage,n=len(z),events=int(y.sum()),groups=z.community.nunique(),
             ntrain=ntrain,observed=y.mean(),months_median=z.months.median(),months_p10=z.months.quantile(.1),months_p90=z.months.quantile(.9),
             outcome_source="cleaned ADL count 0..6" if end==2020 else "six individual ADL items")
    for name,(design,beta) in models.items():
        p=sigmoid(design.transform(z)@beta); prediction[name]=p
        np.testing.assert_allclose(frozen_risk(z,archive[name]),p,rtol=1e-13,atol=1e-13)
        row.update({name+"_"+k:v for k,v in diagnostics(y,p).items()})
        bins=pd.qcut(p,10,duplicates="drop",labels=False)
        for b,g in pd.DataFrame(dict(bin=bins,p=p,y=y)).groupby("bin"):
            calibration.append(dict(h=h,start_year=yr,end_year=end,stage=stage,model=name,bin=int(b)+1,n=len(g),predicted=g.p.mean(),observed=g.y.mean()))
    row.update(pair_loss(y,prediction["M0"],prediction["M1"],z,sites,weights))
    row["auc_gain"]=row["M1_auc"]-row["M0_auc"]
    np.testing.assert_allclose(row["brier_gain"],row["M0_brier"]-row["M1_brier"])
    return row,calibration


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--w6-input",type=Path)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--self-test-w6",action="store_true",help="Run synthetic visit-timing tests in memory and exit")
    args=parser.parse_args()
    if args.self_test_w6:
        self_test_w6()
        return
    TABLE.mkdir(exist_ok=True,parents=True)
    w6=get_w6(args.w6_input)
    base,obs=data_sources(w6)
    availability=[]; flows=[]; results=[]; cal=[]
    if not args.audit_only:
        split=pd.read_csv(PRIOR/'data/community_split.csv',dtype={'community':str})
        sites=sorted(split.loc[split.split.eq('test'),'community']); assert len(sites)==len(set(sites))> 0
        weights=community_weights(sites)
        archive={'version':1,'outcome':'incident six-item ADL difficulty','input_entropy':'use matching horizon from models/networks.json','horizons':{}}
        scores=pd.read_csv(ROOT/"data/network_scores.csv.gz",dtype=IDTYPE,usecols=["h","id","community","year","H","H_oof"])
        assert not scores.duplicated(["h","id","year"]).any()
    for h,(train_year,train_end) in WINDOWS.items():
        models={}; trainids=set()
        for yr,end in [(train_year,train_end),*PERIOD[h]]:
            available=end in obs
            source=("cleaned ADL count 0..6" if end==2020 else "Harmonized D six ADL items" if end<=2018 else "annual W6 DB001/003/005/007/009/011 + roster")
            url=W6_URL+f"/documents/{2227+end-2021}/download/zh-cn.html" if end>=2021 else ""
            availability.append(dict(h=h,start_year=yr,end_year=end,available=available,
                question="newly reported basic ADL difficulty",source=source,data_url=url,
                status="computed from local data" if available else "annual data package absent locally; official download requires registered sign-in",
                end_mobility9_available=end<=2018))
            if not available: continue
            m=construct(base,obs,yr,end)
            flows.extend(flow(m,yr,end,h))
            if args.audit_only: continue
            target=m[m.score.notna()&m.adl_count.eq(0)&m.y.notna()].copy()
            target=target.merge(scores.loc[scores.h.eq(h),["id","community","year","H","H_oof"]],on=["id","community","year"],how="left",validate="1:1")
            assert target.H.notna().all()
            same=yr==train_year and end==train_end
            if same:
                train=target.loc[target.split.eq("train")].copy()
                assert train.y.nunique()==2
                models=fit(train); trainids=set(train.id)
                archive['horizons'][str(h)]={'start_year':train_year,'end_year':train_end,'n_train':len(trainids),'models':serialize_models(models)}
            test=target.loc[target.split.eq("test")]; assert trainids.isdisjoint(test.id) and test.y.nunique()==2
            stage="same_wavepair_geographic" if same else "different_wavepair"
            r,c=assess(test,models,h,yr,end,stage,len(trainids),sites,weights,archive['horizons'][str(h)]['models']); results.append(r); cal+=c
    pd.DataFrame(availability).to_csv(TABLE/"clinical_availability.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(flows).to_csv(TABLE/"clinical_flow.csv",index=False,encoding="utf-8-sig")
    if not args.audit_only:
        assert len(archive['horizons'])==len(WINDOWS)
        model_dir=ROOT/'models';model_dir.mkdir(exist_ok=True,parents=True)
        (model_dir/'clinical_models.json').write_text(json.dumps(archive,ensure_ascii=False,allow_nan=False),encoding='utf8')
        pd.DataFrame(results).to_csv(TABLE/"clinical_performance.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame(cal).to_csv(TABLE/"clinical_calibration.csv",index=False,encoding="utf-8-sig")
        print(pd.DataFrame(results)[["h","start_year","end_year","n","events","brier_gain","lower95","upper95","auc_gain"]].to_string(index=False))


if __name__=="__main__": main()
