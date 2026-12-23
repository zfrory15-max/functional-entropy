"""Two publication tables, each with separate tidy panels for different denominators."""
import national_core as c
import numpy as np
import pandas as pd

def tab(n):return c.q.read(c.ROOT/'tables'/(n+'.csv'))
def main():
    columns=['year','endyear','h','onset','recovery','y']
    paired=pd.read_csv(c.ROOT/'data/predictions.csv.gz',usecols=columns)
    assert (paired.onset+paired.recovery==paired.y).all()
    paired['net_change']=paired.onset-paired.recovery
    joint=paired.groupby(['year','endyear','h','onset','recovery','net_change','y']).size().rename('n').reset_index().rename(columns={'y':'turnover'})
    joint['proportion']=joint.n/joint.groupby(['year','endyear']).n.transform('sum')
    c.save(joint,'net_change_distribution')
    f=c.panel();p=c.q.read(c.OLD/'data/panel.csv.gz')
    rows=[]
    for yr in [2011,2013,2015,2018]:
        allvis=p[p.year.eq(yr)];eligible=allvis[allvis.age.ge(45)];g=f[f.year.eq(yr)]
        rows.append(dict(source='national',year=yr,interviewed=len(allvis),age45plus=len(eligible),complete_n=len(g),communities=g.community.nunique(),age_mean=g.age.mean(),age_sd=g.age.std(),female_pct=100*g.sex.eq(0).mean(),rural_pct=100*g.rural.eq(1).mean(),chronic_missing_pct=100*g.chronic.isna().mean(),education_missing_pct=100*g.education.isna().mean(),edu1_pct=100*g.education.eq(1).mean(),edu2_pct=100*g.education.eq(2).mean(),edu3_pct=100*g.education.eq(3).mean(),edu4_pct=100*g.education.eq(4).mean(),count_mean=g.score.mean(),count_sd=g.score.std(),grade_mean=g.mobility_grade_sum.mean(),grade_sd=g.mobility_grade_sum.std(),severity_range='0–27'))
    waves=pd.DataFrame(rows);waves['characteristics_population']='complete baseline nine items'
    pdata=c.q.read(c.ROOT/'data/pilot_predictions.csv.gz')
    pp=pdata[(pdata.training=='all_development')&(pdata.validation=='two_province_pilot')]
    pf=tab('pilot_flow').query("cohort=='pilot'").set_index('metric').value
    pw=dict(source='two_province_pilot',year=2008,interviewed=pf['baseline_health_records'],age45plus=pf['baseline_age_ge45'],complete_n=pf['baseline_age_ge45_and_complete_9_and_sex'],communities=pp.community.nunique(),age_mean=pp.age.mean(),age_sd=pp.age.std(),female_pct=100*pp.sex.eq(0).mean(),count_mean=pp.positive.mean(),count_sd=pp.positive.std(),grade_mean=pp.grade18.mean(),grade_sd=pp.grade18.std(),severity_range='0–18',characteristics_population='complete 2008–2012 analytic pairs; flow counts from 2008 health records')
    tail=dict(source='two_province_pilot',year=2012,interviewed=pf['followup_health_records'],severity_range='0–3 per item; binary endpoint',characteristics_population='follow-up health module; cohort assigned at baseline')
    c.save(pd.concat([waves,pd.DataFrame([pw,tail])],ignore_index=True),'table1_wave')
    counts=tab('pair_counts'); flow=tab('clinical_flow').query("split=='test'")
    extra=flow[['start_year','end_year','mobility_complete','mobility_end_dead_confirmed','mobility_alive_no_interview','mobility_interviewed_outcome_missing','mobility_vital_unknown_uninterviewed']].rename(columns={'start_year':'year','end_year':'endyear'})
    z=counts.merge(extra,on=['year','endyear'],validate='1:1')
    z.insert(0,'source','national');z['severity_range']='0–27'
    pf=tab('pilot_flow').query("cohort=='pilot'").set_index('metric').value
    pr=dict(source='two_province_pilot',year=2008,endyear=2012,h=4,n=pf['both_endpoints_analyzed'],communities=pf['communities_analyzed'],mobility_complete=pf['baseline_age_ge45_and_complete_9_and_sex'],mobility_interviewed_outcome_missing=pf['baseline_eligible_followup_present_incomplete_9'],followup_health_absent=pf['baseline_eligible_no_followup_health_row'],severity_range='0–18 common; dates/vital status unavailable')
    z=pd.concat([z,pd.DataFrame([pr])],ignore_index=True)
    c.save(z,'table1_cohort')
    n=tab('national');main=n[n.model.eq('M1')&n.reference.eq('M0')].copy()
    metrics=tab('model_metrics')
    for m in c.MODELS:
        mm=metrics[metrics.model.eq(m)][['year','endyear','mse','rmse','mae','r2','observed']].rename(columns={k:m+'_'+k for k in ['mse','rmse','mae','r2','observed']})
        main=main.merge(mm,on=['year','endyear'],validate='1:1')
    e=n[n.model.eq('M4')&n.reference.eq('M3')][['year','endyear','gain','lo','hi']].rename(columns={k:'after_expected_'+k for k in ['gain','lo','hi']})
    main=main.merge(e,on=['year','endyear'],validate='1:1')
    c.save(main,'table2_national')
    summary=[]
    for r in main.itertuples():
        summary.append(dict(h=r.h,source='national',endpoint='nine_item_turnover',validation='different_wavepair' if (r.year,r.endyear)==(2013,2015) else 'same_wavepair_geographic',year=r.year,endyear=r.endyear,n=r.n,communities=r.communities,metric='MSE reduction (items squared)',gain=r.gain,lo=r.lo,hi=r.hi))
    for r in tab('pilot_performance').query("model=='M1'").itertuples():
        pilot=r.validation=='two_province_pilot'
        summary.append(dict(h=4,source=r.validation,endpoint='nine_item_turnover_common_scale',validation=r.training,year=2008 if pilot else 2011,endyear=2012 if pilot else 2015,n=r.n,communities=r.communities,metric='MSE reduction (items squared)',gain=r.gain,lo=r.lower,hi=r.upper))
    for r in tab('clinical_performance').itertuples():
        summary.append(dict(h=r.h,source='national',endpoint='incident_ADL',validation=r.stage,year=r.start_year,endyear=r.end_year,n=r.n,events=r.events,communities=r.groups,metric='Brier reduction',gain=r.brier_gain,lo=r.lower95,hi=r.upper95))
    for h in [3,4,5]:
        summary.append(dict(h=h,source='national_wave6_unavailable',endpoint='incident_ADL',validation='no endpoint data',year=2018,endyear=2018+h,metric='Brier reduction'))
    for h in [3,5,7]:
        summary.append(dict(h=h,source='no comparable second wave pair',endpoint='nine_item_turnover',validation='different wave pair unavailable',metric='MSE reduction (items squared)'))
    c.save(pd.DataFrame(summary),'table2_evidence')
if __name__=='__main__': main()
