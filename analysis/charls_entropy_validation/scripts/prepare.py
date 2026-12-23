"""Prepare CHARLS waves, link CES-D nodes, and adjudicate next-wave outcomes.

Run from any working directory with pandas, numpy and lxml. Source files are
read locally. Only de-identified summaries, never row-level extracts, should be shared.
"""
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import re
import numpy as np
import pandas as pd
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLE = ROOT / "tables"
WORKSPACE = ROOT.parents[1]
YEARS = [2011, 2013, 2015, 2018, 2020]
CESD = "botherl mindtsl depresl effortl fhopel fearll sleeprl whappyl flonel goingl".split()
ADL = "dressa batha eata beda toilta urina".split()
DISEASES = "hibpe diabe cancre lunge hearte stroke psyche arthre dyslipe livere kidneye digeste asthmae memrye".split()
X = [f"x{i}" for i in range(10)]
RAW_ADL = [f"adl{i}" for i in range(6)]
KEY = ["id","year"]


def selected_xlsx(path, selected):
    """Stream stored worksheet XML; only retain cells whose headings we need."""
    with ZipFile(path) as arc:
        strings = ["".join(el.itertext()) for el in etree.fromstring(arc.read("xl/sharedStrings.xml"))]
        schema = {}
        pending = b""
        values = []
        cell_pattern = re.compile(rb'<c r="([A-Z]+)[0-9]+"([^>]*)><v>([^<]*)</v></c>')
        def decode(attributes, raw):
            if b't="s"' in attributes:
                return strings[int(raw)]
            return raw.decode()
        with arc.open("xl/worksheets/sheet1.xml") as sheet:
            while block := sheet.read(4*1024*1024):
                rows = (pending + block).split(b"</row>")
                pending = rows.pop()
                for row in rows:
                    if not schema:
                        for cell, attributes, raw in cell_pattern.findall(row):
                            name = decode(attributes, raw)
                            if name in selected:
                                schema[cell] = name
                        missing = set(selected)-set(schema.values())
                        if missing:
                            raise ValueError(f"Columns not found: {missing}")
                        cell_pattern = re.compile(rb'<c r="(' + b'|'.join(schema) +
                                                  rb')[0-9]+"([^>]*)><v>([^<]*)</v></c>')
                        continue
                    values.append({schema[c]:decode(a,v) for c,a,v in cell_pattern.findall(row)})
    return pd.DataFrame(values).replace(dict.fromkeys(["NA","N/A","","NaN"], np.nan))


def read_harmonized(path):
    suffix = CESD + ADL + ["iwstat","agey","cesd10","adlab_c"]
    keep = ["ID","ID_w1","communityID","ragender","raeduc_c","radyear","radmonth"] + [
        f"r{w}{s}" for w in range(1,5) for s in suffix] + [f"h{w}rural" for w in range(1,5)]
    src = pd.read_stata(path, columns=keep, convert_categoricals=False)
    assert src.ID.is_unique
    old_ids = dict(zip(src.ID_w1, src.ID))
    old_ids.pop("", None)
    blocks = []
    for w, year in enumerate(YEARS[:4],1):
        b = src[["ID","communityID","ragender","raeduc_c","radyear","radmonth"]].rename(
            columns={"ID":"id","communityID":"harm_community","ragender":"harm_sex","raeduc_c":"harm_edu"}).copy()
        b["year"] = year
        b["harm_rural"] = src[f"h{w}rural"]
        for s in ["iwstat","agey","cesd10","adlab_c"]:
            b["harm_"+s] = src[f"r{w}{s}"]
        for j,s in enumerate(CESD):
            item = src[f"r{w}{s}"].where(src[f"r{w}{s}"].isin([1,2,3,4]))
            b[X[j]] = 4-item if s in ("fhopel","whappyl") else item-1
        for j,s in enumerate(ADL):
            col = src[f"r{w}{s}"]
            b[RAW_ADL[j]] = col.where(col.isin([0,1]))
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True), old_ids


def valid_identifier(values, width):
    vals = values.astype("string").str.replace(r"\.0$", "", regex=True)
    if not vals.str.fullmatch(rf"[0-9]{{1,{width}}}").fillna(False).all():
        raise ValueError("Missing or malformed ID")
    return vals.str.zfill(width)


def write_data(frame, name):
    target = DATA / name
    temp = target.with_suffix(".tmp")
    frame.to_csv(temp,index=False,compression={"method":"gzip","compresslevel":2,"mtime":0},float_format="%.8g")
    temp.replace(target)


def covariate_checks(p, pairs):
    """Write aggregate diagnostics for scoring, sampling clusters and predictors."""
    cov = []
    for year, rows in p.groupby("year"):
        h_age = rows.harm_agey
        sex = rows.sex.notna() & rows.harm_sex.isin([1,2])
        education = rows.education.notna() & rows.harm_edu.between(1,11)
        broad_edu = pd.cut(rows.harm_edu, [0,3,4,5,11], labels=[1,2,3,4]).astype(float)
        rural = rows.rural.notna() & rows.harm_rural.notna()
        age = rows.age.notna() & h_age.notna()
        risk = pairs[pairs.year == year]
        on_age_boundary = risk.merge(rows[["id","harm_agey"]],on="id",validate="one_to_one")
        cov.append(dict(year=year,sex_comparable=int(sex.sum()),
                        sex_disagreements=int(rows.loc[sex,"sex"].ne(rows.loc[sex,"harm_sex"].eq(1).astype(int)).sum()),
                        rural_comparable=int(rural.sum()),rural_disagreements=int(rows.loc[rural,"rural"].ne(rows.loc[rural,"harm_rural"]).sum()),
                        education_comparable=int(education.sum()),
                        education_disagreements=int(rows.loc[education,"education"].ne(broad_edu[education]).sum()),
                        age_comparable=int(age.sum()),age_equal=int(rows.loc[age,"age"].eq(h_age[age]).sum()),
                        age_one_year_higher=int(rows.loc[age,"age"].sub(h_age[age]).eq(1).sum()),
                        eligible_but_harm_age_under45=int(on_age_boundary.harm_agey.lt(45).sum()),
                        eligible_but_harm_age_unknown=int(on_age_boundary.harm_agey.isna().sum()),
                        eligible=len(risk), **{c+"_missing":int(risk[c].isna().sum()) for c in ["age","education","sex","rural","chronic"]}))
    pd.DataFrame(cov).to_csv(TABLE/"covariate_audit.csv",index=False)
    by_person = p.groupby("id")
    cluster = {"n_unique_id":int(p.id.nunique()),"duplicate_id_year":int(p[KEY].duplicated().sum()),
               "n_unique_community":int(p.community.nunique()),"n_province":int(p.province.nunique()),
               "id_with_changing_community":int(by_person.community.nunique().gt(1).sum()),
               "id_with_changing_province":int(by_person.province.nunique().gt(1).sum())}
    (TABLE/"cluster_audit.json").write_text(json.dumps(cluster,indent=2),encoding="utf-8")


def prepare(sheet, stata):
    DATA.mkdir(exist_ok=True,parents=True)
    TABLE.mkdir(exist_ok=True,parents=True)
    selected = ["ID","wave","communityID","iwy","iwm","gender","age","edu","rural","province",
                "cesd10","adlab_c","chronic"]+DISEASES
    clean = selected_xlsx(sheet,selected)
    harmon,old_ids = read_harmonized(stata)
    clean["id"] = valid_identifier(clean.ID,12)
    clean["community"] = valid_identifier(clean.communityID,7)
    for c in set(selected)-{"ID","province","communityID"}:
        clean[c] = pd.to_numeric(clean[c],errors="raise")
    clean["year"] = clean.wave.map(dict(enumerate(YEARS,1)))
    assert clean.year.notna().all()
    # The harmonized ID has 12 digits. Some W1 exports use the older 11-digit key.
    replace = clean.wave.eq(1) & clean.ID.astype(str).isin(old_ids) & ~clean.id.isin(harmon.id)
    clean.loc[replace,"id"] = clean.loc[replace,"ID"].map(old_ids)
    assert not clean[KEY].duplicated().any()
    p = clean.merge(harmon,how="left",on=KEY,validate="one_to_one",indicator="harm_link")
    p["full_items"] = p[X].notna().all(axis=1)
    p["total"] = p[X].sum(axis=1,min_count=10)
    p["age"] = p.age.where(p.age.between(0,120))
    # Source chronic is a yes/no indicator. Derive 0..14 count from the diagnosis items.
    items = p[DISEASES].where(p[DISEASES].isin([0,1]))
    p["chronic_flag_clean"] = p.chronic
    p["chronic"] = items.sum(axis=1,min_count=len(DISEASES))
    p["sex"] = p.gender.where(p.gender.isin([0,1]))
    p["education"] = p.edu.where(p.edu.isin([1,2,3,4]))
    p["rural"] = p.rural.where(p.rural.isin([0,1]))
    p["n_adl_present"] = p[RAW_ADL].notna().sum(axis=1)
    p["adl_count"] = p[RAW_ADL].sum(axis=1,min_count=len(ADL))
    p["adl"] = np.select([p[RAW_ADL].eq(1).any(axis=1),p.adl_count.eq(0)],[1.,0.],default=np.nan)
    latest = p.year.eq(2020)
    p.loc[latest,"adl"] = p.loc[latest,"adlab_c"].where(p.loc[latest,"adlab_c"].between(0,6)).gt(0).astype(float).where(p.loc[latest,"adlab_c"].between(0,6))
    p["source_age_diff"] = p.age - p.harm_agey
    audits = []
    for year, rows in p.groupby("year"):
        cmp = rows.total.notna() & rows.cesd10.notna()
        acmp = rows.adl_count.notna() & rows.adlab_c.notna()
        audits.append(dict(year=year,clean_n=len(rows),individuals=rows.id.nunique(),communities=rows.community.nunique(),
            linked_harm_rows=int(rows.harm_link.eq("both").sum()),harm_interviewed=int(rows.harm_iwstat.eq(1).sum()),
            unmatched_harm_interview_ids=int((~harmon.loc[harmon.year.eq(year)&harmon.harm_iwstat.eq(1),"id"].isin(rows.id)).sum()),
            community_agreement=int(rows.community.eq(rows.harm_community).sum()),complete_items=int(rows.full_items.sum()),
            workbook_cesd_observed=int(rows.cesd10.notna().sum()),reconstructed_workbook_pairs=int(cmp.sum()),
            reconstructed_workbook_disagreements=int(rows.loc[cmp,"total"].ne(rows.loc[cmp,"cesd10"]).sum()),
            reconstructed_harmonized_disagreements=int((rows.total.notna() & rows.harm_cesd10.notna() & rows.total.ne(rows.harm_cesd10)).sum()),
            age_differs_harmonized=int(rows.source_age_diff.dropna().ne(0).sum()),
            full_adl_observed=int(rows.adl_count.notna().sum()),adl_summary_comparable=int(acmp.sum()),
            adl_summary_disagree=int(rows.loc[acmp,"adl_count"].ne(rows.loc[acmp,"adlab_c"]).sum()),
            chronic14_count_available=int(rows.chronic.notna().sum())))
    pd.DataFrame(audits).to_csv(TABLE/"wave_link_audit.csv",index=False)
    pc = ["id","community","province","year","iwy","iwm","age","sex","education","rural","chronic","chronic_flag_clean","adl","adl_count","adlab_c","cesd10","total"]+X
    write_data(p[pc],"panel.csv.gz")
    groups = []
    flow = []
    for yr,after in zip(YEARS,YEARS[1:]):
        b = p.loc[p.year.eq(yr)].copy()
        age_ok = b.age.ge(45)
        baseline_ok = b.harm_iwstat.eq(1) & b.adl_count.eq(0)
        b_ok = b.loc[age_ok & baseline_ok, pc].copy()
        fu = p.loc[p.year.eq(after), ["id","adl","iwy","iwm"]+X].rename(columns={"adl":"follow_adl","iwy":"follow_iwy","iwm":"follow_iwm", **dict(zip(X,[f"n{i}" for i in range(10)]))})
        a = b_ok.merge(fu,on="id",how="left",validate="one_to_one",indicator="follow_link")
        a = a.merge(harmon.loc[harmon.year.eq(after),["id","harm_iwstat"]].rename(columns={"harm_iwstat":"follow_status"}),on="id",how="left",validate="one_to_one")
        a["endyear"] = after
        a["responded"] = a.follow_link.eq("both")
        if after != 2020 and (a.responded & ~a.follow_status.eq(1)).any():
            raise ValueError("Attendee has conflicting harmonized status")
        a["event_type"] = np.select([a.follow_status.eq(5),a.responded & a.follow_adl.eq(1),a.responded & a.follow_adl.eq(0)],["death","adl","none"],default="unknown")
        a["unknown_reason"] = np.select([a.event_type.ne("unknown"),a.responded,a.follow_status.eq(4),a.follow_status.eq(9),a.endyear.eq(2020)],["","interview_adl_missing","alive_not_interviewed","vital_unknown","absent_2020_vital_unknown"],default="other_status")
        a["y"] = a.event_type.map({"death":1.,"adl":1.,"none":0.})
        a["y_adl_survivor"] = a.event_type.map({"adl":1.,"none":0.})
        a["outcome_definition"] = "survivor_ADL_only" if after==2020 else "ADL_or_death"
        a.drop(columns=["follow_link"],inplace=True)
        groups.append(a)
        known = a.y.notna()
        complete = a[X].notna().all(axis=1)
        flow.append(dict(year=yr,endyear=after,interviewed=len(b),age45=int(age_ok.sum()),
                         base_adl_missing_among_age45=int((age_ok & b.adl_count.isna()).sum()),
                         baseline_ineligible_adl_positive_among_age45=int((age_ok & b.adl_count.gt(0)).sum()),
                         eligible=len(a),eligible_item_complete=int(complete.sum()),eligible_item_incomplete=int((~complete).sum()),
                         analyzed_full_items_known_y=int((complete&known).sum()),known_y=int(known.sum()),
                         unknown_y=int((~known).sum()),unknown_y_complete_x=int((complete&~known).sum()),
                         **{k:int(a.event_type.eq(k).sum()) for k in ["death","adl","none"]},
                         **{"analyzed_"+k:int((a.event_type.eq(k)&complete).sum()) for k in ["death","adl","none"]},
                         transition_complete_x_n=int((complete & a[[f"n{i}" for i in range(10)]].notna().all(axis=1)).sum())))
    pairs = pd.concat(groups,ignore_index=True)
    covariate_checks(p, pairs)
    write_data(pairs,"pairs.csv.gz")
    pd.DataFrame(flow).to_csv(TABLE/"cohort_flow.csv",index=False)
    pairs.loc[pairs.event_type.eq("unknown")].groupby(["year","unknown_reason"]).size().rename("n").to_csv(TABLE/"unknown_followup.csv")
    inputs = {k:{"file":str(v),"bytes":v.stat().st_size,"sha256":hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in {"clean_workbook":sheet,"harmonized_d":stata}.items()}
    (TABLE/"source_hashes.json").write_text(json.dumps(inputs,ensure_ascii=False,indent=2),encoding="utf-8")
    print(pd.DataFrame(flow).to_string(index=False))


if __name__ == "__main__":
    default_stata = next((WORKSPACE/"inputs/charls").glob("*H_CHARLS_D_Data.dta"),None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx",type=Path,default=WORKSPACE/"inputs/charls.xlsx")
    parser.add_argument("--dta",type=Path,default=default_stata)
    args = parser.parse_args()
    if not args.dta or not args.xlsx.exists():
        parser.error("Provide readable --xlsx and --dta source files.")
    prepare(args.xlsx,args.dta)
