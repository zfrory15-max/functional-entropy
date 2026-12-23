"""Regression design, ridge regression and cluster summaries."""
from pathlib import Path
import os
for env in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[env] = '1'
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / 'charls_entropy_validation'
sys.path.insert(0,str(OLD/'scripts'))
import model
def read(file):
    return pd.read_csv(file,dtype={'id':str,'community':str},low_memory=False)

def knee(x):
    unique=np.unique(x)
    if len(unique)<3:
        return []
    knots=np.quantile(x,[.05,.5,.95])
    if len(np.unique(knots))<3:
        knots=[unique[0],np.median(x[(x>unique[0])&(x<unique[-1])]),unique[-1]]
    return list(knots)

def fit_settings(train,num,cat,splines):
    setting={'numbers':{},'categories':{}}
    for k in num:
        value=train[k].dropna().to_numpy(float)
        setting['numbers'][k]={'median':float(np.median(value)),'knots':knee(value) if k in splines else [],'missing_indicator':len(value)<len(train)}
    for k in cat:
        setting['categories'][k]=model.category_values(train[k]).value_counts().index.tolist()
    v,labels=model.raw_design(train,setting)
    sd=v.std(axis=0)
    setting.update(labels=labels,center=v.mean(axis=0).tolist(),scale=np.where(sd<1.e-9,1,sd).tolist())
    return setting

def clustered(values,community):
    values=np.asarray(values,float)
    m=values.mean()
    index,inv=np.unique(community,return_inverse=True)
    g=len(index)
    residual=np.bincount(inv,weights=values-m)
    se=float(np.linalg.norm(residual)*np.sqrt(g/(g-1))/len(values))
    crit=t.ppf(.975,g-1)
    return dict(gain=m,se=se,lower=m-crit*se,upper=m+crit*se,p=float(t.sf(m/se,g-1)) if se>0 else 1.)

def ridge(design,y):
    penalty=np.eye(design.shape[1]); penalty[0,0]=0
    return np.linalg.solve(design.T@design+penalty,design.T@y)
