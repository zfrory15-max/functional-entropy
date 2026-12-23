"""Original community folds and shared regression functions for the functional study."""
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
XCOLS = [f"x{i}" for i in range(10)]
NCOLS = [f"n{i}" for i in range(10)]
SEED = 20261120

def sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -50, 50)))

def fit_logit(design, y, penalty=1.0, offset=None):
    """Ridge on standardized slopes; no penalty on the intercept."""
    coef = np.zeros(design.shape[1])
    reg = np.full(len(coef), float(penalty))
    reg[0] = 0.0
    offset = 0.0 if offset is None else offset
    def objective(b):
        z = design @ b + offset
        return np.sum(np.logaddexp(0, z)-y*z) + np.dot(reg,b*b)/2
    for _ in range(80):
        prob = sigmoid(design @ coef + offset)
        grad = design.T @ (prob-y) + reg*coef
        info = design.T @ ((prob*(1-prob))[:,None]*design) + np.diag(reg)
        step = np.linalg.lstsq(info, grad, rcond=1e-12)[0]
        frac = 1.0
        before = objective(coef)
        while frac>1.e-5 and objective(coef-frac*step)>before+1.e-9:
            frac *= .5
        coef -= frac*step
        if np.max(abs(frac*step)) < 1e-8:
            return coef
    raise ArithmeticError("Logistic model did not converge")

def rcs(value,knots):
    """Three-knot restricted cubic spline; linear term + one nonlinear basis."""
    if len(knots)<3:
        return []
    a,b,c=knots
    width=c-a
    second=(np.maximum(value-a,0)**3
            -(c-a)/(c-b)*np.maximum(value-b,0)**3
            +(b-a)/(c-b)*np.maximum(value-c,0)**3)/width**2
    return [second]

def category_values(values):
    """Use identical levels for numerically identical CSV, integer and float inputs."""
    numeric=pd.to_numeric(values,errors="raise").to_numpy(float)
    return pd.Series([format(v,"g") if np.isfinite(v) else "__missing" for v in numeric],
                     index=values.index)

def raw_design(frame,setting):
    cols,labels=[],[]
    for field,params in setting["numbers"].items():
        x=pd.to_numeric(frame[field],errors="coerce").to_numpy(float)
        miss=~np.isfinite(x)
        x=np.where(miss,params["median"],x)
        cols.append(x)
        labels.append(field)
        if len(params["knots"])==3:
            cols.extend(rcs(x,params["knots"]))
            labels.append(field+"_nonlinear")
        if params["missing_indicator"]:
            cols.append(miss.astype(float))
            labels.append(field+"_missing")
    for field,levels in setting["categories"].items():
        cat=category_values(frame[field]).to_numpy()
        for level in levels[1:]:
            cols.append((cat==level).astype(float))
            labels.append(f"{field}={level}")
    return np.column_stack(cols),labels

def transform(frame,setting):
    raw,_=raw_design(frame,setting)
    z=(raw-setting["center"])/setting["scale"]
    return np.column_stack([np.ones(len(frame)),z])

def community_code(x):
    return x.astype(str).str.replace(r"\.0$","",regex=True).str.zfill(7)

def main():
    for subdir in ["tables","models"]:
        (ROOT/subdir).mkdir(exist_ok=True,parents=True)
    frame=pd.read_csv(ROOT/"data/pairs.csv.gz",dtype={"id":str,"community":str},low_memory=False)
    split=pd.read_csv(ROOT/"data/community_split.csv",dtype={"community":str})
    frame["community"]=community_code(frame.community)
    split["community"]=community_code(split.community)
    if "split" in frame:
        frame=frame.drop(columns="split")
    frame=frame.merge(split[["community","split"]],on="community",how="left",validate="many_to_one")
    assert frame["split"].notna().all()
    frame=frame.loc[frame[XCOLS].notna().all(axis=1)].copy()
    assert frame[XCOLS].isin(range(4)).all().all()
    assert not frame.duplicated(["id","year"]).any()
    assert frame.groupby("id").split.nunique().max()==1, "participant split across development and validation"
    frame["score"]=frame[XCOLS].sum(axis=1)
    dev=frame[(frame["split"]=="train") & (frame.year==2011)].copy()
    target=frame[(frame["split"]=="test") & (frame.year>2011)].copy()
    assert len(dev)>0 and len(target)>0
    complete=dev[NCOLS].notna().all(axis=1).to_numpy()
    train_ids=np.sort(dev.community.unique())
    rng=np.random.default_rng(SEED)
    rng.shuffle(train_ids)
    folds={site:i%5 for i,site in enumerate(train_ids)}
    assert set(folds) == set(split.loc[split.split.eq("train"), "community"])
    (ROOT/"models/model_bundle.json").write_text(json.dumps(dict(folds=folds)), encoding="utf-8")


if __name__ == "__main__":
    main()
