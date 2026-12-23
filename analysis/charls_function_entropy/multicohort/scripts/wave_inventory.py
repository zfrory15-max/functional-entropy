"""Count available items per source wave for Supplementary Table 14."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COHORTS = {
    "HRS": "usuk", "ELSA": "usuk", "SHARE": "share",
    "MHAS": "asiamx", "KLoSA": "asiamx", "LASI": "asiamx",
}
MOBILITY = ["chair", "stairs", "stoop", "arms", "lift", "coin"]
ADL = ["dress", "bath", "eat", "bed", "toilet"]
BATTERIES = {
    "mobility6": MOBILITY,
    "mobility5": [item for item in MOBILITY if item != "stairs"],
    "adl5": ADL,
    "assistance4": [item for item in ADL if item != "bed"],
}


def count_waves():
    rows = []
    for cohort, folder in COHORTS.items():
        path = ROOT / "work" / folder / f"{cohort}.csv.gz"
        columns = set(pd.read_csv(path, nrows=0).columns)
        frame = pd.read_csv(path, usecols=list(columns & set(["wave", "year", "age", *MOBILITY, *ADL])))
        if cohort == "KLoSA":
            available = ["assistance4"]
        elif cohort == "LASI":
            available = ["mobility5"]
        else:
            available = ["mobility6", "mobility5", "adl5"]
        for wave, group in frame.groupby("wave"):
            counts = {
                "cohort": cohort, "wave": int(wave), "year_min": int(group.year.min()),
                "year_max": int(group.year.max()), "visits": len(group), "age50": int(group.age.ge(50).sum()),
            }
            for battery in available:
                items = BATTERIES[battery]
                if set(items) <= columns:
                    counts[battery] = int(group[items].notna().all(axis=1).sum())
            rows.append(counts)
    result = pd.DataFrame(rows)
    result = result.astype({key: "Int64" for key in BATTERIES})
    return result


if __name__ == "__main__":
    (ROOT/"results").mkdir(exist_ok=True, parents=True)
    count_waves().to_csv(ROOT / "results" / "cohort_wave_inventory.csv", index=False)
