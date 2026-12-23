"""Reserve 30% of CHARLS sampling communities before using outcomes."""
from hashlib import sha256
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parents[1] / "inputs" / "charls"
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--psu",type=Path,default=None,help="CHARLS PSU Stata file with communityID, province and urban_nbs")
source = cli.parse_args().psu or next(CACHE.glob("*_psu.dta"))
psu = pd.read_stata(source, convert_categoricals=False).rename(columns={"communityID":"community"})
psu["community"] = psu.community.astype(str).str.strip().str.zfill(7)
assert len(psu) == psu.community.nunique() > 1
psu["stratum"] = psu.province.astype(str) + "/" + psu.urban_nbs.astype(str)
psu["key"] = psu.community.map(lambda c: sha256(("charls-entropy-20261120:" + c).encode()).hexdigest())
sizes = psu.groupby("stratum").size().sort_index()
counts = (0.3*sizes).astype(int)
extra = round(len(psu)*0.30) - counts.sum()
remainders = (0.3*sizes-counts).sort_values(ascending=False,kind="stable")
counts.loc[remainders.index[:extra]] += 1
psu = psu.sort_values(["stratum","key"])
psu["split"] = np.where(psu.groupby("stratum").cumcount() < psu.stratum.map(counts), "test", "train")
(ROOT/"data").mkdir(parents=True,exist_ok=True)
psu[["community","split","province","urban_nbs"]].sort_values("community").to_csv(ROOT/"data"/"community_split.csv",index=False,encoding="utf-8-sig")
print(psu.split.value_counts().to_dict())
