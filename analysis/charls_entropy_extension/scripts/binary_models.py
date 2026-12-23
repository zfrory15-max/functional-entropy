"""Risk-model design and evaluation."""
import os
import re
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent / "charls_entropy_validation"
sys.path.insert(0, str(PREV / "scripts"))
from model import fit_logit, rcs, sigmoid

def knots(values):
    unique = np.unique(values)
    if len(unique) < 3:
        return []
    q = np.quantile(values, [.05, .5, .95])
    if len(np.unique(q)) < 3:
        mid = np.quantile(values[(values > unique[0]) & (values < unique[-1])], .5)
        q = [unique[0], mid, unique[-1]]
    return q

class Design:
    """Parameters of each transformation are learned on the development sample."""

    def __init__(self, train, numeric, smooth=(), scores_as_categories=()):
        self.numbers = {}
        for field in numeric:
            v = train[field].to_numpy(float)
            finite = v[np.isfinite(v)]
            if len(finite) == 0:
                raise ValueError("No observed training data for " + field)
            self.numbers[field] = (np.median(finite), knots(finite) if field in smooth else [],
                                   len(finite) < len(v))
        self.saturated = {f: np.unique(train[f].dropna()) for f in scores_as_categories}
        self.levels = {f: train[f].fillna(-9999).value_counts().index.to_numpy()
                       for f in ("sex", "education", "rural")}
        raw = self.raw(train)
        self.means, self.scales = raw.mean(axis=0), raw.std(axis=0)
        self.scales[self.scales < 1e-10] = 1.

    def raw(self, data):
        columns = []
        for field, (median, k, had_missing) in self.numbers.items():
            v = data[field].to_numpy(float)
            missing = ~np.isfinite(v)
            v = np.where(missing, median, v)
            columns.append(v)
            columns.extend(rcs(v, k))
            if had_missing:
                columns.append(missing)
        for field, levels in self.saturated.items():
            # Scores are complete by design. Unobserved levels at evaluation
            # map to the nearest observed training score (ties to lower score).
            vals = data[field].to_numpy(float)
            assert np.isfinite(vals).all()
            idx = abs(vals[:, None] - levels).argmin(axis=1)
            columns.extend(idx == i for i in range(1, len(levels)))
        for field, levels in self.levels.items():
            v = data[field].fillna(-9999).to_numpy()
            columns.extend(v == level for level in levels[1:])
        return np.column_stack(columns)

    def transform(self, data):
        return np.column_stack([np.ones(len(data)), (self.raw(data) - self.means) / self.scales])

def diagnostics(y, p):
    event = y == 1
    n_pos, n_neg = event.sum(), (~event).sum()
    auc, intercept, slope = np.nan, np.nan, np.nan
    if min(n_pos, n_neg) > 0:
        auc = (rankdata(p)[event].sum() - n_pos*(n_pos+1)/2) / (n_pos*n_neg)
        p_clip = np.clip(p, 1e-12, 1-1e-12)
        logit = np.log(p_clip)-np.log1p(-p_clip)
        try:
            intercept = fit_logit(np.ones((len(y), 1)), y, penalty=0, offset=logit)[0]
            slope = fit_logit(np.column_stack([np.ones(len(y)), logit]), y, penalty=0)[1]
        except ArithmeticError:
            pass
    return dict(auc=auc, mean_risk=p.mean(), brier=np.mean((p-y)**2),
                cal_intercept=intercept, cal_slope=slope)
