"""Frozen prediction sensitivities and cross-fitted item/domain redesign.

The 7-node result has a seven-item outcome; its MSE magnitude is domain specific.
The restricted model excludes contradictory endpoints and restricts both
the node conditional likelihood and enumerated future state space.
"""
from supplement_audit import source,ROOT,OLD,ITEMS,GRADES,risk_set,save,read
import json
import itertools
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp
import national_core as nc
import quantitative as q
import networks as net


def allowed(x):
    return (x[:,0]>=x[:,1])&(x[:,1]>=x[:,2])


def fit_state(x,y,restrict):
    n,k=x.shape
    if not restrict:
        return net.fit_network(x,y)
    assert allowed(x).all() and allowed(y).all()
    states=np.asarray(list(itertools.product((0,1),repeat=k)))
    yc=net.state_code(y)
    e={pair:2*k+i for i,pair in enumerate(itertools.combinations(range(k),2))}
    blocks=[]
    for j in range(k):
        other=[i for i in range(k) if i!=j]
        freq=np.bincount(yc+x[:,j]*(1<<k),minlength=2<<k)
        observed=np.flatnonzero(freq)
        nxt=states[observed%(1<<k)].copy();curr=observed//(1<<k)
        toggled=nxt.copy();toggled[:,j]=1-toggled[:,j]
        ok=allowed(toggled)
        design=np.column_stack([np.ones(ok.sum()),curr[ok],nxt[ok][:,other]])
        ix=np.array([j,k+j]+[e[tuple(sorted((j,i)))] for i in other])
        blocks.append((ix,design,nxt[ok,j],freq[observed[ok]]))
    size=2*k+len(e); reg=np.r_[np.zeros(k),np.ones(size-k)];coef=np.zeros(size)
    for _ in range(100):
        grad=coef*reg;info=np.diag(reg)
        for ix,design,out,count in blocks:
            prob=expit(design@coef[ix])
            grad[ix]+=design.T@((prob-out)*count)
            info[np.ix_(ix,ix)]+=design.T@((count*prob*(1-prob))[:,None]*design)
        step=np.linalg.solve(info,grad);coef-=step
        if max(abs(step))<1e-8: break
    else: raise RuntimeError('No convergence of restricted pseudolikelihood')
    edges=np.zeros((k,k))
    for (i,j),pos in e.items():edges[i,j]=edges[j,i]=coef[pos]
    return dict(intercept=coef[:k].tolist(),autoregression=coef[k:2*k].tolist(),edges=edges.tolist(),fit_n=n)


def probabilities(model,restrict):
    k=len(model['intercept']); states=np.asarray(list(itertools.product((0,1),repeat=k)))
    potential=.5*((states@model['edges'])*states).sum(axis=1)
    logw=(model['intercept']+states*model['autoregression'])@states.T+potential
    ok=allowed(states) if restrict else np.ones(len(states),bool)
    chosen=logw[:,ok]; logp=chosen-logsumexp(chosen,axis=1,keepdims=True); prob=np.exp(logp)
    assert np.allclose(prob.sum(axis=1),1)
    entropy=-(prob*logp).sum(axis=1)/(k*np.log(2))
    marg=prob@states[ok]
    expected=((1-states)*marg+states*(1-marg)).sum(axis=1)
    return entropy,expected


def prepared(pair,restrict):
    z=pair.copy()
    x=z[ITEMS].to_numpy(int);y=z[nc.NEXT].to_numpy(int)
    cols=list(range(9)) if restrict else list(range(2,9))
    take=(allowed(x)&allowed(y)) if restrict else np.ones(len(z),bool)
    x=x[take][:,cols];y=y[take][:,cols];z=z.loc[take].reset_index(drop=True)
    z['current_positive']=x.sum(axis=1)
    z['mobility_grade_sum']=z[[GRADES[i] for i in cols]].sum(axis=1)
    z['y']=(x!=y).sum(axis=1)
    z['code_new']=net.state_code(x)
    return z,x,y


def score_models(fits,z,k):
    z=z.copy()
    for mode,(setting,beta) in fits.items():
        z[mode]=np.clip(q.model.transform(z,setting)@beta,0,k)
    return z


def learn_reg(z):
    fits={}
    for mode,extra in [('M0',[]),('M1',['H']),('M3',['E']),('M4',['E','H'])]:
        nums=['age','chronic','mobility_grade_sum',*extra];cats=['sex','education','rural','current_positive']
        setting=q.fit_settings(z,nums,cats,{'age','mobility_grade_sum','H','E'})
        fits[mode]=setting,q.ridge(q.model.transform(z,setting),z.y.to_numpy())
    return fits


def summarize(z,sites,mults,category,a,b,weight=None):
    w=np.ones(len(z)) if weight is None else np.asarray(weight)
    out=dict(h=b-a,year=a,endyear=b,analysis=category,n=len(z),communities=z.community.nunique())
    ls=(z[['M0','M1']].to_numpy()-z.y.to_numpy()[:,None])**2
    weighted=ls*w[:,None]; avg=weighted.sum(axis=0)/w.sum()
    ix=pd.Index(sites).get_indexer(z.community)
    assert min(ix)>=0 and np.isfinite(w).all()
    D=mults@np.bincount(ix,weights=w,minlength=len(sites))
    B=(mults@np.bincount(ix,weights=weighted[:,0]-weighted[:,1],minlength=len(sites)))/D
    lo,hi=np.nanquantile(B,[.025,.975])
    out.update(mse_base=avg[0],mse_H=avg[1],gain=avg[0]-avg[1],lower=lo,upper=hi,ess=w.sum()**2/(w@w))
    if 'M3' in z:
        out.update(mse_expected=np.average((z.M3-z.y)**2,weights=w),mse_both=np.average((z.M4-z.y)**2,weights=w))
    return out


def observation_weights(panel,f,stat,a,b):
    dev=risk_set(a,b,'train',panel,f,stat); target=risk_set(a,b,'test',panel,f,stat)
    dev=dev[dev.status.isin(['observed','alive_missing_items','alive_no_interview'])].copy()
    target=target[target.status.isin(['observed','alive_missing_items','alive_no_interview'])].copy()
    setting=q.fit_settings(dev,['age','chronic','mobility_grade_sum'],['sex','education','rural','score'],{'age','mobility_grade_sum'})
    coef=q.model.fit_logit(q.model.transform(dev,setting),dev.observed.to_numpy(int))
    def get_weight(z): return 1/np.clip(expit(q.model.transform(z,setting)@coef),1e-6,1)
    cuts=np.quantile(get_weight(dev[dev.observed]),[.01,.99]); target=target[target.observed].copy()
    v=get_weight(target);target['wt']=np.clip(v,*cuts)
    diag=dict(h=b-a,year=a,endyear=b,n_eligible_known_alive_train=len(dev),n_observed_train=int(dev.observed.sum()),observed_test=len(target),
              lower_cut=cuts[0],upper_cut=cuts[1],min_raw=v.min(),max_raw=v.max(),mean_weight=target.wt.mean(),truncated=(target.wt!=v).sum(),
              ess=target.wt.sum()**2/(target.wt@target.wt),notes='Sensitivity conditional on known survival; inverse observation weights, train p01/p99 limits')
    return target.set_index('id').wt,diag


def main():
    p,f,stat=source();base=nc.panel(); allpred=read(ROOT/'data/predictions.csv.gz')
    folds=json.loads((OLD/'models/model_bundle.json').read_text(encoding='utf8'))['folds']
    bundles=json.loads((ROOT/'models/networks.json').read_text(encoding='utf8'))
    sites=sorted(read(OLD/'data/community_split.csv').query("split=='test'").community)
    mult=nc.weights(sites); complete=set(base.groupby('id').year.nunique().loc[lambda v:v.eq(4)].index)
    records=[]; diagnostics=[]; mass=[]; pair={(a,b):nc.paired(base,a,b) for a,b in nc.PAIRS}
    states=np.asarray(list(itertools.product((0,1),repeat=9)))
    for a,b in nc.PAIRS:
        z=allpred.query('year==@a and endyear==@b').copy()
        for category,mask in [('primary',np.ones(len(z),bool)),('balanced_panel',z.id.isin(complete)),('age50',z.age.ge(50))]:
            records.append(summarize(z.loc[mask],sites,mult,category,a,b))
        wts,d=observation_weights(p,f,stat,a,b); diagnostics.append(d)
        assert set(z.id)==set(wts.index)
        records.append(summarize(z,sites,mult,'ipw_survivors',a,b,z.id.map(wts)))
        net0=bundles[str(b-a)]['network']; _,nll=net.distribution(net0)
        badmass=np.exp(-nll[:,~allowed(states)]).sum(axis=1)[z.code.to_numpy(int)]
        mass.append(dict(h=b-a,year=a,endyear=b,n=len(z),mean_disallowed_mass=badmass.mean(),p95_disallowed_mass=np.quantile(badmass,.95),max_disallowed_mass=badmass.max()))
    save('support_mass',mass);save('ipw',diagnostics)
    for h,(a,b) in nc.HORIZ.items():
        for restrict,category in [(True,'restricted_state_space'),(False,'seven_nodes')]:
            dev,x,y=prepared(pair[a,b].query("split=='train'"),restrict)
            fold=dev.community.map(folds).to_numpy(int)
            dev['H']=np.nan;dev['E']=np.nan
            for j in range(5):
                tr=fold!=j;hold=~tr
                H,E=probabilities(fit_state(x[tr],y[tr],restrict),restrict)
                code=dev.loc[hold,'code_new'].to_numpy(int)
                dev.loc[hold,'H']=H[code];dev.loc[hold,'E']=E[code]
            assert dev.H.notna().all()
            H,E=probabilities(fit_state(x,y,restrict),restrict);fits=learn_reg(dev)
            for s,end in nc.PAIRS:
                if end-s!=h: continue
                z,_,_=prepared(pair[s,end].query("split=='test'"),restrict)
                z['H']=H[z.code_new];z['E']=E[z.code_new];z=score_models(fits,z,x.shape[1])
                records.append(summarize(z,sites,mult,category,s,end))
    save('sensitivity',records)
    out=pd.DataFrame(records)
    assert len(out)==36 and out[['gain','lower','upper']].notna().all().all()
    print(out.query("analysis in ('ipw_survivors','restricted_state_space','seven_nodes')")[['h','year','analysis','n','gain','lower','upper']].to_string(index=False))

if __name__=='__main__':
    main()
