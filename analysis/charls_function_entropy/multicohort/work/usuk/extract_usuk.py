"""Extract English and US harmonized wave visits and audit coding and completeness.

Run on the provided long CSVs. No sampling units or individual records are written
to aggregate releases. The two gzip files are local analysis inputs only.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import pandas as pd

COMMON = dict(chair="chaira", stairs="climsa", stoop="stoopa", arms="armsa",
              lift="lifta", coin="dimea", dress="dressa", bath="batha", eat="eata",
              bed="beda", toilet="toilta")
MOB = list(COMMON)[:6]
ADL = list(COMMON)[6:]
CONFIG = {
    "ELSA": dict(id="idauniqc", household="hhidc", year="iwindy", month="iwindm", age="agey"),
    "HRS": dict(id="hhidpn", household="hhhid", year="iwendy", month="iwendm", age="ragey_b"),
}


def household_links(d):
    """Use linked co-resident individuals, shielding against recycled household numbers."""
    first = d.groupby(["wave", "household"], sort=False).id.transform("first")
    links = pd.DataFrame({"person": d.id, "other": first}).dropna().drop_duplicates()
    group = {i:i for i in d.id.unique()}

    def root(i):
        while i != group[i]:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i, j in links.itertuples(index=False):
        left, right = root(i), root(j)
        if left != right:
            group[max(left, right)] = min(left, right)
    return d.id.map({i:root(i) for i in group})


def run(name, src, dest):
    path = src / (name.lower() + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        full = {x.split()[0]:x for x in next(csv.reader(f))}
    field = dict(**CONFIG[name], wave="wave", sex="ragender", **COMMON)
    d = pd.read_csv(path, usecols=[full[v] for v in field.values()], dtype="string")
    d.rename(columns={full[v]:k for k,v in field.items()}, inplace=True)
    assert not d.id.isna().any()
    assert not d.duplicated(["id","wave"]).any()
    for k in ["wave","year","month","age","sex",*MOB,*ADL]:
        d[k]=pd.to_numeric(d[k], errors="raise").astype("Int64")
    for k in ["sex",*MOB,*ADL]:
        assert set(d[k].dropna().unique()).issubset({0,1}), (name,k)
    d["sex"]=d.sex.map({1:1,0:2}).astype("Int64")
    assert d.month.dropna().between(1,12).all()
    d["cluster"]=household_links(d)
    siz=d[["id","cluster"]].drop_duplicates().groupby("cluster").size()
    print(name, "household components", len(siz), "max", siz.max(), "median", siz.median())
    for k in ["id","cluster"]:
        # Create consistent file-local keys. Cross-cohort linkage is not performed.
        keys={x:hashlib.sha256((name+"|"+x).encode()).hexdigest()[:16] for x in d[k].unique()}
        assert len(keys)==len(set(keys.values()))
        d[k]=d[k].map(keys)
    cols=["id","wave","year","month","age","sex",*MOB,*ADL,"cluster"]
    d.sort_values(["id","wave"])[cols].to_csv(dest/(name+".csv.gz"),index=False)
    d["complete_mobility6"]=d[MOB].notna().all(axis=1)
    d["complete_adl5"]=d[ADL].notna().all(axis=1)
    d["adl5_clear"]=d.complete_adl5 & (d[ADL].fillna(-1)==0).all(axis=1)
    d["age45"]=d.age.ge(45).fillna(False)
    fields=[]
    for wave,part in d.groupby("wave"):
        fields.append(dict(cohort=name,wave=wave,interviews=len(part),age45=int(part.age45.sum()),
                           min_year=part.year.min(),max_year=part.year.max(),
                           complete_mobility6=int(part.complete_mobility6.sum()),
                           complete_adl5=int(part.complete_adl5.sum()),
                           at_risk_adl5_clear_age45_mob6=int((part.complete_mobility6 & part.adl5_clear & part.age45).sum()),
                           distinct_clusters=part.cluster.nunique(),
                           **{f"{k}_observed":int(part[k].count()) for k in MOB+ADL}))
    pd.DataFrame(fields).to_csv(dest/f"{name}_availability.csv",index=False)
    print(pd.DataFrame(fields)[["wave","interviews","min_year","max_year","complete_mobility6","complete_adl5"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[5]/"inputs/external")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name in CONFIG:
        run(name,args.source,args.out)
