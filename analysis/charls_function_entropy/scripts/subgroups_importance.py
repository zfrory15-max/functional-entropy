"""Paired community contrasts and exact block-wise Shapley decompositions."""
import national_core as c
import numpy as np
import pandas as pd
from scipy.stats import chi2
from turnover_importance import BLOCKS,decompose
from decisions import holm

def age(v): return pd.cut(v,[44,59,74,200],labels=['45–59','60–74','75+']).astype(str)
def groups(pred):
    z=pred.copy()
    z['age_group']=age(z.age)
    z['sex_group']=z.sex.map({1:'男',0:'女'});z['rural_group']=z.rural.map({1:'农村',0:'城镇'})
    z['burden_group']=pd.cut(z.current_positive,[-1,0,2,8,9],labels=['0','1–2','3–8','9']).astype(str)
    dims={'sex_group':['女','男'],'age_group':['45–59','60–74','75+'],'rural_group':['城镇','农村'],'burden_group':['1–2','3–8','0','9']}
    rows=[];diffs=[];omni=[]; sites=sorted(c.q.read(c.OLD/'data/community_split.csv').query("split=='test'").community);w=c.weights(sites)
    for dim,levels in dims.items():
        long_points=[];long_boot=[]
        for (a,b),sub in z.groupby(['year','endyear']):
            ref=None
            for level in levels:
                part=sub.loc[sub[dim].eq(level)]
                if part.empty:continue
                loss=c.losses(part,['M0','M1']);delta=loss[:,0]-loss[:,1]
                d=delta.mean();boot=c.resample(part,delta[:,None],sites,w)[:,0]
                x=dict(year=a,endyear=b,h=b-a,dimension=dim,level=level,n=len(part),communities=part.community.nunique(),unique_H=part.H.nunique(),mean_H=part.H.mean(),observed=part.y.mean(),pred_M0=part.M0.mean(),pred_M1=part.M1.mean(),mse_M0=loss[:,0].mean(),mse_M1=loss[:,1].mean(),gain=d,lo=c.ci(boot)[0],hi=c.ci(boot)[1],ranking_identifiable=part.H.nunique()>1)
                rows.append(x)
                if level==levels[0]:ref=(d,boot)
                elif ref is not None and x['ranking_identifiable']:
                    change=d-ref[0];bs=boot-ref[1];low,high=c.ci(bs)
                    diffs.append(dict(year=a,endyear=b,h=b-a,dimension=dim,level=level,reference=levels[0],diff=change,lo=low,hi=high))
                    if b-a in (4,5,7):long_points.append(change);long_boot.append(bs)
        boot=np.array(long_boot).T
        boot=boot[np.isfinite(boot).all(axis=1)];cov=np.atleast_2d(np.cov(boot,rowvar=False))
        df=np.linalg.matrix_rank(cov);wald=np.array(long_points)@np.linalg.pinv(cov)@long_points
        omni.append(dict(dimension=dim,df=df,wald=wald,p=chi2.sf(wald,df)))
    omni=pd.DataFrame(omni);omni['holm_p']=holm(omni.p)
    c.save(pd.DataFrame(rows),'subgroups');c.save(pd.DataFrame(diffs),'subgroup_contrasts');c.save(omni,'subgroup_omnibus')

def shapley():
    p=c.panel();sc=c.q.read(c.ROOT/'data/network_scores.csv.gz')
    results=[];cal=[]
    sites=sorted(c.q.read(c.OLD/'data/community_split.csv').query("split=='test'").community);w=c.weights(sites)
    for h,(a,b) in c.HORIZ.items():
        sets=[];names=[]
        for lo,hi in c.PAIRS:
            if hi-lo!=h:continue
            z=c.paired(p,lo,hi).merge(sc[sc.h.eq(h)][['id','year','H_oof','E_oof','H','E']],on=['id','year'],validate='1:1')
            if lo==a:
                train=z[z.split.eq('train')].copy()
                train[['H','E']]=train[['H_oof','E_oof']].to_numpy()
            sets.append(z[z.split.eq('test')].copy());names.append((lo,hi))
        num=['age','chronic','mobility_grade_sum','E','H'];cat=['sex','education','rural','current_positive']
        s=c.q.fit_settings(train,num,cat,{'age','mobility_grade_sum','E','H'})
        dx=c.q.model.transform(train,s);grams=dx.T@dx;grams[1:,1:]+=np.eye(dx.shape[1]-1)
        rhs=dx.T@train.y.to_numpy()
        blocks=[['E' if v=='expected_turnover' else v for v in vs] for vs in BLOCKS.values()]
        cols=[[j+1 for j,l in enumerate(s['labels']) if any(l==v or l.startswith(v+'_') or l.startswith(v+'=') for v in vs)] for vs in blocks]
        for test,(lo,hi) in zip(sets,names):
            xx=c.q.model.transform(test,s);loss=np.empty((len(test),256))
            for mask in range(256):
                ix=[0]+sorted(j for i,ls in enumerate(cols) if mask&(1<<i) for j in ls)
                beta=np.linalg.solve(grams[np.ix_(ix,ix)],rhs[ix])
                loss[:,mask]=(test.y.to_numpy()-np.clip(xx[:,ix]@beta,0,9))**2
            mse=np.vstack([loss.mean(axis=0),c.resample(test,loss,sites,w)])
            for n in [7,8]:
                names=['功能熵' if fields==['H'] else label for label,fields in BLOCKS.items()]
                parts=decompose(mse,names[:n])
                entropy=next(x for x in parts if x['variable']=='功能熵')
                for part in parts:
                    rec=dict(year=lo,endyear=hi,h=h,n=len(test),model_blocks=n,variable=part['variable'],mse_null=mse[0,0],mse_full=mse[0,(1<<n)-1])
                    for field in ['drop_delta','incremental_pct','shapley_delta','share_pct']:
                        xr=part[field];rec[field]=xr[0]; rec[field+'_lo'],rec[field+'_hi']=c.ci(xr[1:])
                    diff=entropy['share_pct']-part['share_pct'];rec['entropy_minus_share']=diff[0];rec['contrast_lo'],rec['contrast_hi']=c.ci(diff[1:]);results.append(rec)
            for score,v in test.groupby('current_positive'):
                cal.append(dict(year=lo,endyear=hi,h=h,score=score,n=len(v),min=v.H.min(),p10=v.H.quantile(.1),median=v.H.median(),p90=v.H.quantile(.9),max=v.H.max()))
        print('Decomposed',h,flush=True)
    c.save(pd.DataFrame(results),'importance');c.save(pd.DataFrame(cal),'within_score')
def main():
    groups(c.q.read(c.ROOT/'data/predictions.csv.gz'));shapley()
if __name__=='__main__':main()
