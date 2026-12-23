"""Build activity profiles and fit conditional state networks."""
import argparse
import itertools
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1]
PRIOR = OUT.parent / "charls_entropy_validation"
DEFAULT_CACHE = OUT.parents[1] / "inputs" / "charls"
WAVES = {
    2011: ("health_2011", "da041"),
    2013: ("health_2013", "wb16"),
    2015: ("health_2015", "da041"),
    2018: ("health_2018", "da041_w4"),
}
MOBILITY = ["joga", "walk1kma", "walk100a", "chaira", "climsa", "stoopa", "armsa", "lifta", "dimea"]
# Four waves' common, specifically named sites; no unlocalised 'other' in the sum.
DB = [f"db{i:03d}" for i in range(1, 10)]

def mobility_features(harmon, raw, wave):
    names = [f"r{wave}{n}" for n in MOBILITY]
    out = harmon[["ID", *names]].rename(columns={"ID":"id", **dict(zip(names,[f"item{j}" for j in range(9)]))})
    out = out.dropna().merge(raw[["id", *DB]], on="id", how="left",validate="one_to_one")
    conflicts = 0
    inferred = 0
    for j, name in enumerate(DB):
        difficulty = out[f"item{j}"]
        grade = out[name].where(out[name].isin([1,2,3,4])) - 1
        disagree = grade.notna() & grade.gt(0).ne(difficulty.eq(1))
        conflicts += int(disagree.sum())
        # A confirmed harmonized "no difficulty" identifies grade zero, including
        # nested walking questions skipped because the harder task had no difficulty.
        impute_zero = grade.isna() & difficulty.eq(0)
        inferred += int(impute_zero.sum())
        out[f"mob_grade{j}"] = grade.mask(impute_zero,0).mask(disagree)
    out["mobility_grade_sum"] = out[[f"mob_grade{j}" for j in range(9)]].sum(axis=1,min_count=9)
    return out.drop(columns=DB), dict(raw_conflicting_grade_entries=conflicts,
                                       raw_zero_identified_from_harmonized=inferred)


def fit_network(x, future, autoregression=True):
    """Symmetric Ising pseudolikelihood, unit L2 penalty except on intercepts."""
    n, k = x.shape
    start = k*(1+int(autoregression))
    edges = {pair:i+start for i,pair in enumerate(itertools.combinations(range(k),2))}
    designs = []
    for j in range(k):
        others = [u for u in range(k) if u != j]
        indices = [j] + ([k+j] if autoregression else [])
        cols = [np.ones(n)] + ([x[:,j]] if autoregression else [])
        indices.extend(edges[tuple(sorted((j,u)))] for u in others)
        cols.extend(future[:,u] for u in others)
        designs.append((np.array(indices),np.column_stack(cols),future[:,j]))
    penalty = np.ones(start+len(edges))
    penalty[:k] = 0
    coef = np.zeros(len(penalty))
    for _ in range(80):
        gradient = penalty*coef
        hessian = np.diag(penalty)
        for idx, design, y in designs:
            prob = 1/(1+np.exp(-np.clip(design@coef[idx],-50,50)))
            gradient[idx] += design.T@(prob-y)
            hessian[np.ix_(idx,idx)] += design.T@((prob*(1-prob))[:,None]*design)
        change = np.linalg.solve(hessian, gradient)
        coef -= change
        if np.max(np.abs(change))<1e-8:
            break
    else:
        raise ArithmeticError("Conditional network did not converge")
    matrix = np.zeros((k,k))
    for (j,u), pos in edges.items():
        matrix[j,u] = matrix[u,j] = coef[pos]
    return dict(intercept=coef[:k].tolist(), autoregression=coef[k:2*k].tolist() if autoregression else [0.]*k,
                edges=matrix.tolist(), fit_n=n)


def distribution(network):
    k = len(network["intercept"])
    states = np.array(list(itertools.product([0.,1.],repeat=k)))
    interaction = .5*np.sum((states@network["edges"])*states, axis=1)
    logw = (network["intercept"] + states*network["autoregression"]) @ states.T + interaction
    centered = logw - logw.max(axis=1,keepdims=True)
    logp = centered - np.log(np.exp(centered).sum(axis=1,keepdims=True))
    entropy = -(np.exp(logp)*logp).sum(axis=1)/(k*np.log(2))
    assert np.isfinite(entropy).all() and np.all((entropy>=0)&(entropy<=1+1.e-12))
    return entropy, -logp


def state_code(values):
    k = values.shape[1]
    return values.astype(int) @ (2**np.arange(k-1,-1,-1))


def add_entropy(frame, names, folds):
    k = len(names)
    items = [f"item{j}" for j in range(k)]
    next_items = [f"future{j}" for j in range(k)]
    frame = frame.copy()
    frame["H_oof"] = np.nan
    next_rows = frame[["id","year",*items]].rename(columns=dict(zip(items,next_items)))
    next_rows["year"] = next_rows["year"].map({2013:2011,2015:2013,2018:2015})
    temp = frame.merge(next_rows.dropna(subset=["year"]),on=["id","year"],how="left",validate="one_to_one")
    fold = temp.community.map(folds)
    dev = (temp.year==2011)&fold.notna()
    complete = temp[next_items].notna().all(axis=1)
    use = dev & complete
    x = temp[items].to_numpy(float)
    future = temp[next_items].to_numpy(float)
    codes = state_code(x)
    models = []
    for i in range(5):
        fit = use & (fold!=i)
        target = dev & (fold==i)
        model = fit_network(x[fit],future[fit])
        frame.loc[target.to_numpy(),"H_oof"] = distribution(model)[0][codes[target]]
        models.append(model)
    final = fit_network(x[use],future[use])
    uncond = fit_network(x[use],future[use],False)
    h,loss = distribution(final)
    null_loss = distribution(uncond)[1]
    frame["H"] = h[codes]
    diagnostics = []
    for year in (2013,2015):
        ix = fold.isna() & complete & (temp.year==year)
        fcode = state_code(future[ix])
        conditioned = loss[codes[ix], fcode]
        null = null_loss[codes[ix], fcode]
        diagnostics.append(dict(year=year, n=int(ix.sum()), communities=temp.loc[ix,"community"].nunique(),
                                conditioned_logloss=float(conditioned.mean()),
                                unconditioned_logloss=float(null.mean()),gain=float((null-conditioned).mean())))
    assert frame.loc[dev.to_numpy(),"H_oof"].notna().all()
    return frame,dict(nodes=names,network=final,crossfit_networks=models,unconditional=uncond), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    args = parser.parse_args()
    for sub in ["tables","models","data"]:
        (OUT/sub).mkdir(parents=True,exist_ok=True)
    panel = pd.read_csv(PRIOR/"data/panel.csv.gz",dtype={"id":str,"community":str},
                        usecols=["id","community","year","age"])
    panel = panel.loc[(panel.age>=45)&panel.year.isin(WAVES)]
    assert not panel.duplicated(["id","year"]).any()
    assert panel.groupby("id").community.nunique().max()==1
    split = pd.read_csv(PRIOR/"data/community_split.csv",dtype={"community":str})
    folds = json.loads((PRIOR/"models/model_bundle.json").read_text(encoding="utf-8"))["folds"]
    assert set(folds)==set(split.loc[split.split.eq("train"),"community"])
    assert set(panel.community)<=set(split.community)
    dtypes = {f"r{w}{n}":f"item{j}" for w in range(1,5) for j,n in enumerate(MOBILITY)}
    harmon = pd.read_stata(next(args.cache.glob("*H_CHARLS_D_Data.dta")),columns=["ID","ID_w1",*dtypes],
                           convert_categoricals=False)
    crosswalk = harmon.loc[harmon.ID_w1.ne(""),["ID_w1","ID"]].set_index("ID_w1").ID
    assert crosswalk.index.is_unique and harmon.ID.is_unique
    pieces, audits = [],[]
    for wave,(year,(prefix,screen)) in enumerate(WAVES.items(),1):
        n_sites = 16 if year>=2015 else 15
        site_cols = [f"da042{'_' if year==2018 else ''}s{i}" for i in range(1,n_sites+1)]
        raw = pd.read_stata(next(args.cache.glob(prefix+".dta")),columns=["ID",screen,*site_cols,*DB],
                            convert_categoricals=False)
        raw["id"] = raw.ID.map(crosswalk) if wave==1 else raw.ID
        assert raw.id.notna().all() and raw.id.is_unique
        base = panel.loc[panel.year.eq(year),["id","community","year"]]
        mob, audit_m = mobility_features(harmon,raw,wave)
        for domain, exposure, k, audit in [("mobility",mob,9,audit_m)]:
            f = base.merge(exposure,on="id",validate="one_to_one")
            items = [f"item{j}" for j in range(k)]
            assert f[items].isin([0,1]).all().all()
            f["score"] = f[items].sum(axis=1).astype(int)
            f["domain"], f["n_items"] = domain,k
            pieces.append(f)
            audits.append(dict(year=year,domain=domain,n_panel_45plus=len(base),complete=len(f),
                               positive=int(f.score.gt(0).sum()),mean_score=f.score.mean(),
                               complete_strong_score=int(f["mobility_grade_sum"].notna().sum()),**audit))
    audit_path=OUT/"tables/network_node_coverage.csv"
    pd.DataFrame(audits).to_csv(audit_path,index=False)
    frame = pd.concat(pieces,ignore_index=True)
    frames,bundles,diagnostics = [],{},[]
    for domain,names in [("mobility",MOBILITY)]:
        out,net,diag = add_entropy(frame.loc[frame.domain.eq(domain)].reset_index(drop=True),names,folds)
        frames.append(out)
        bundles[domain] = net
        diagnostics.extend(dict(domain=domain,**d) for d in diag)
        print(domain,net["network"]["fit_n"],flush=True)
    result = pd.concat(frames,ignore_index=True)
    assert not result.duplicated(["domain","id","year"]).any()
    result.to_csv(OUT/"data/features.csv.gz",index=False,float_format="%.12g")
    (OUT/"models/domain_networks.json").write_text(json.dumps(dict(
        domains=bundles,folds=folds,
        mobility_grades_order=MOBILITY,state_order="itertools.product((0,1),repeat=k)",
        entropy="natural-log joint Shannon entropy divided by k*log(2)"),
        ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame(diagnostics).to_csv(OUT/"tables/network_state_validation.csv",index=False)
    print(pd.read_csv(audit_path)[["domain","year","complete","complete_strong_score"]].to_string(index=False))


if __name__=="__main__":
    main()
