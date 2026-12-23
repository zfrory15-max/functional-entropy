"""Five horizon-specific functional networks, held-out predictions and paired validation."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT.parent/'charls_entropy_extension'
OLD=ROOT.parent/'charls_entropy_validation'
sys.path.insert(0,str(EXT/'scripts'))
import quantitative as q
import networks as net
ITEM=[f'item{i}' for i in range(9)]
GRADES=[f'mob_grade{i}' for i in range(9)]
NEXT=[f'next{i}' for i in range(9)]
COV=['age','sex','education','rural','chronic']
HORIZ={2:(2011,2013),3:(2015,2018),4:(2011,2015),5:(2013,2018),7:(2011,2018)}
PAIRS=[(2011,2013),(2013,2015),(2015,2018),(2011,2015),(2013,2018),(2011,2018)]
MODELS=['M0','M1','M2','M3','M4']
SEED=20261120; B=3000
def setup():
    for d in ('data','models','tables','figures','scripts'):
        (ROOT/d).mkdir(exist_ok=True,parents=True)
def save(df,name):
    df.to_csv(ROOT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
def panel():
    f=q.read(EXT/'data/features.csv.gz')
    f=f[f.domain.eq('mobility')][['id','year','community','score','mobility_grade_sum',*ITEM,*GRADES]]
    p=q.read(OLD/'data/panel.csv.gz')
    f=f.merge(p[['id','year','community','province','iwy','iwm',*COV]],on=['id','year','community'],validate='1:1')
    f=f.merge(q.read(OLD/'data/community_split.csv')[['community','split']],on='community',validate='m:1')
    assert (f.age>=45).all() and f.groupby('id').split.nunique().max()==1
    np.testing.assert_array_equal(f[ITEM].sum(axis=1),f.score)
    np.testing.assert_array_equal(f[GRADES].sum(axis=1),f.mobility_grade_sum)
    f['code']=net.state_code(f[ITEM].to_numpy());f['current_positive']=f.score
    return f
def paired(f,a,b):
    z=f[f.year.eq(b)][['id','iwy','iwm',*ITEM]].rename(columns={'iwy':'fy','iwm':'fm',**dict(zip(ITEM,NEXT))})
    g=f[f.year.eq(a)].merge(z,on='id',validate='1:1')
    x=g[ITEM].to_numpy(int); y=g[NEXT].to_numpy(int)
    g['endyear']=b;g['months']=12*(g.fy-g.iwy)+g.fm-g.iwm
    g['future_code']=net.state_code(y);g['onset']=((x==0)&(y==1)).sum(axis=1)
    g['recovery']=((x==1)&(y==0)).sum(axis=1); g['y']=(x!=y).sum(axis=1)
    assert (g.y==g.onset+g.recovery).all() and g.months.gt(0).all()
    return g
def lut(n):
    h,nll=net.distribution(n);p=np.exp(-nll)
    from itertools import product
    states=np.asarray(list(product([0,1],repeat=len(n['intercept']))))
    marginal=p@states
    e=((1-states)*marginal+states*(1-marginal)).sum(axis=1)
    assert np.allclose(p.sum(axis=1),1)
    return h,e,nll
def fit_one(z,folds):
    x=z[ITEM].to_numpy();y=z[NEXT].to_numpy();ids=z.community.map(folds)
    assert ids.notna().all()
    whole=net.fit_network(x,y)
    held=[net.fit_network(x[ids.ne(i)],y[ids.ne(i)]) for i in range(5)]
    return {'network':whole,'crossfit_networks':held}
def add(g,L):
    z=g.copy(); ix=z.code.to_numpy(int);z['H']=L[0][ix];z['E']=L[1][ix]
    if 'future_code' in z: z['nll']=L[2][ix,z.future_code.to_numpy(int)]
    return z
def build_models(train):
    num=['age','chronic','mobility_grade_sum'];cat=['sex','education','rural','current_positive']
    fits={}
    for m,more in zip(MODELS,[[],['H'],GRADES,['E'],['E','H']]):
        s=q.fit_settings(train,num+more,cat,{'age','mobility_grade_sum','H','E'})
        beta=q.ridge(q.model.transform(train,s),train.y.to_numpy())
        fits[m]={'setting':s,'beta':beta.tolist()}
    return fits
def predict(z,fits):
    for k,fit in fits.items():
        z[k]=np.clip(q.model.transform(z,fit['setting'])@fit['beta'],0,9)
    return z
def weights(sites):
    return np.random.default_rng(SEED).multinomial(len(sites),np.full(len(sites),1/len(sites)),size=B)
def losses(z,cols):
    return (z[cols].to_numpy()-z.y.to_numpy()[:,None])**2
def resample(z,values,sites,w):
    ix=pd.Index(sites).get_indexer(z.community)
    assert (ix>=0).all()
    sums=np.zeros((len(sites),values.shape[1]));np.add.at(sums,ix,values)
    with np.errstate(invalid='ignore',divide='ignore'):
        return w@sums/(w@np.bincount(ix,minlength=len(sites)))[:,None]
def ci(x):return tuple(np.nanquantile(x,[.025,.975]))
def stats(z,vs,ref,sites,w):
    loss=losses(z,[ref,vs]);v=loss.mean(axis=0);boots=resample(z,loss,sites,w)
    diff=v[0]-v[1];bd=boots[:,0]-boots[:,1];lo,hi=ci(bd)
    cl=q.clustered(loss[:,0]-loss[:,1],z.community);p=min(1.,2*min(cl['p'],1-cl['p']))
    # Use the t distribution directly to retain small two-sided p values.
    if cl['se']>0:p=2*t.sf(abs(diff)/cl['se'],z.community.nunique()-1)
    return dict(n=len(z),communities=z.community.nunique(),reference=ref,model=vs,mse_ref=v[0],mse=v[1],gain=diff,lo=lo,hi=hi,relative_pct=100*diff/v[0],rmse_ref=np.sqrt(v[0]),rmse=np.sqrt(v[1]),p=p)
def save_csv_gz(df,name):
    dest=ROOT/'data'/name; tmp=dest.with_name(name+'.tmp')
    df.to_csv(tmp,index=False,compression={'method':'gzip','compresslevel':4},float_format='%.12g');tmp.replace(dest)
def main():
    setup(); f=panel();folds=json.loads((OLD/'models/model_bundle.json').read_text(encoding='utf8'))['folds']
    frames={(a,b):paired(f,a,b) for a,b in PAIRS}
    bundles={}; fits={}; maps={};scores=[];cal_bins={};indep={}
    for h,(a,b) in HORIZ.items():
        dev=frames[a,b].query("split=='train'").copy()
        bundle=fit_one(dev,folds);bundles[h]=bundle
        maps[h]=lut(bundle['network']); s=add(f,maps[h]);s['h']=h;s['H_oof']=np.nan;s['E_oof']=np.nan
        for i,n in enumerate(bundle['crossfit_networks']):
            ok=s.year.eq(a)&s.community.map(folds).eq(i)
            sub=add(s.loc[ok],lut(n));s.loc[ok,['H_oof','E_oof']]=sub[['H','E']].to_numpy()
        dev=dev.merge(s[['id','year','H_oof','E_oof']],on=['id','year'],validate='1:1').rename(columns={'H_oof':'H','E_oof':'E'})
        assert dev.H.notna().all()
        fits[h]=build_models(dev);cal_bins[h]={}
        temp=predict(add(dev,maps[h]),fits[h])
        for col in ['H',*MODELS]:
            cal_bins[h][col]=np.unique(np.quantile(temp[col],np.arange(1,10)/10)).tolist()
        # Independent Bernoulli transition for each item's observed baseline state (Jeffreys smoothing).
        indep[h]=np.array([[(dev.loc[dev[ITEM[j]].eq(k),NEXT[j]].sum()+.5)/(dev[ITEM[j]].eq(k).sum()+1) for k in [0,1]] for j in range(9)])
        scores.append(s[['h','id','community','year','H','H_oof','E','E_oof']])
        print('Fitted',h,len(dev),flush=True)
    (ROOT/'models/networks.json').write_text(json.dumps(bundles),encoding='utf8')
    (ROOT/'models/regressions.json').write_text(json.dumps(fits),encoding='utf8')
    save_csv_gz(pd.concat(scores,ignore_index=True),'network_scores.csv.gz')
    sites=sorted(q.read(OLD/'data/community_split.csv').query("split=='test'").community);w=weights(sites)
    preds=[];primary=[];metrics=[];cal=[];unc=[];cross=[];interp=[];flows=[];nodes=[];events=[]
    for (a,b),g in frames.items():
        h=b-a;z=g.query("split=='test'").copy(); allpred={}
        for hh in HORIZ:
            scored=predict(add(z,maps[hh]),fits[hh]);allpred[hh]=scored
            cross.append(dict(year=a,endyear=b,eval_h=h,train_h=hh,**stats(scored,'M1','M0',sites,w)))
        zz=allpred[h].copy();zz['h']=h;preds.append(zz)
        key=dict(year=a,endyear=b,h=h)
        for m in ['M1','M2','M3','M4']:
            primary.append({**key,**stats(zz,m,'M0',sites,w)})
        primary.append({**key,**stats(zz,'M4','M3',sites,w)})
        for m in MODELS:
            p=zz[m].to_numpy(); y=zz.y.to_numpy();mse=np.mean((y-p)**2);coef=np.polyfit(p,y,1)
            metrics.append(dict(**key,model=m,n=len(p),mse=mse,rmse=np.sqrt(mse),mae=np.abs(y-p).mean(),r2=1-mse/y.var(),observed=y.mean(),predicted=p.mean(),cal_slope=coef[0],cal_intercept=coef[1]))
            for dec,v in zz.groupby(np.digitize(p,cal_bins[h][m])):
                cal.append(dict(**key,model=m,bin=dec,n=len(v),observed=v.y.mean(),predicted=v[m].mean()))
        x=zz[ITEM].to_numpy(int); yy=zz[NEXT].to_numpy(int)
        pp=indep[h][np.arange(9)[None,:],x];bnll=-np.where(yy,np.log(pp),np.log1p(-pp)).sum(axis=1)
        zz['independent_nll']=bnll
        for dec,v in zz.groupby(np.digitize(zz.H,cal_bins[h]['H'])):
            unc.append(dict(**key,bin=dec,n=len(v),H=v.H.mean(),observed_surprisal=v.nll.mean()/(9*np.log(2)),nll=v.nll.mean(),independent_nll=v.independent_nll.mean()))
        for j in range(9):
            nodes.append(dict(**key,node=j,n=len(zz),onset_num=int(((1-x[:,j])*yy[:,j]).sum()),onset_den=int((1-x[:,j]).sum()),recovery_num=int((x[:,j]*(1-yy[:,j])).sum()),recovery_den=int(x[:,j].sum())))
        for v in range(10):
            sub=zz[zz.y.eq(v)]
            events.append(dict(**key,turnover=v,n=len(sub),total_n=len(zz),onset_sum=int(sub.onset.sum()),recovery_sum=int(sub.recovery.sum()),unchanged_total_with_turnover=int((sub.onset.eq(sub.recovery)&sub.y.gt(0)).sum())))
        flows.append(dict(**key,dev_n=int(g.split.eq('train').sum()),n=len(zz),communities=zz.community.nunique(),interval_median=zz.months.median(),interval_min=zz.months.min(),interval_max=zz.months.max(),months_q1=zz.months.quantile(.25),months_q3=zz.months.quantile(.75)))
        if h in (3,5):
            l,r,alpha=(2,4,.5) if h==3 else (4,7,2/3)
            mixed=z.copy()
            for m in ['M0','M1']:mixed[m]=alpha*allpred[l][m]+(1-alpha)*allpred[r][m]
            row=stats(mixed,'M1','M0',sites,w);row.update(**key,lower_h=l,upper_h=r,lower_weight=alpha)
            interp.append(row)
    out=pd.DataFrame(primary);out['holm_p']=np.nan
    mask=out.h.isin([4,5,7])&out.model.eq('M1')&out.reference.eq('M0')
    from decisions import holm
    out.loc[mask,'holm_p']=holm(out.loc[mask,'p'])
    for name,df in [('national',out),('model_metrics',metrics),('model_calibration',cal),('uncertainty',unc),('cross_window',cross),('interpolation',interp),('pair_counts',flows),('node_transitions',nodes),('turnover_distribution',events)]:
        save(pd.DataFrame(df),name)
    allp=pd.concat(preds);keep=['id','community','year','endyear','h','split','y','onset','recovery','months','code','future_code','nll','H','E','current_positive','mobility_grade_sum',*COV,*MODELS]
    save_csv_gz(allp[keep],'predictions.csv.gz')
    assert len(allp) == sum(row["n"] for row in flows) and not allp.duplicated(["id","year","endyear"]).any()
    print(out.loc[out.model.eq('M1'),['year','endyear','n','gain','lo','hi','holm_p']].to_string(index=False))
if __name__=='__main__':main()
