"""Exploratory evaluation of community-level entropy and subsequent community means.

The baseline composition and the entropy include all eligible residents in the
community, even those who miss the follow-up. Each community is one prediction.
"""
import numpy as np
import pandas as pd

import national_core as core
import clinical
from community_models import expected_term


FIELDS = ['age', 'sex', 'rural', 'higher_education', 'chronic', 'score', 'mobility_grade_sum']


def aggregate(risk_set):
    group = risk_set.groupby(['community', 'split'], observed=True)
    result = group[FIELDS].mean()
    result['baseline_people'] = group.size()
    result['followed_people'] = group.outcome.count()
    result['outcome'] = group.outcome.mean()
    result = result.loc[(result.baseline_people >= 12) & (result.followed_people > 0)].copy()
    patterns = group.code.value_counts().rename('count').reset_index()
    patterns = patterns.merge(result.baseline_people, on=['community', 'split'], validate='m:1')
    patterns['term'] = [expected_term(int(n), int(count), 12) / (9 * np.log(2))
                        for n, count in zip(patterns.baseline_people, patterns['count'])]
    result['H'] = patterns.groupby(['community', 'split']).term.sum()
    assert result.H.between(0, np.log(12)/(9*np.log(2)) + 1e-12).all()
    result['log_n'] = np.log(result.baseline_people)
    return result.reset_index()


def fit(train, entropy):
    fields = [*FIELDS, 'log_n'] + (['H'] if entropy else [])
    settings = core.q.fit_settings(train, fields, [], {'age', 'score', 'mobility_grade_sum', 'H'})
    beta = core.q.ridge(core.q.model.transform(train, settings), train.outcome.to_numpy())
    return settings, beta


def main():
    panel = core.panel()
    panel['higher_education'] = panel.education.ge(3).astype(float).where(panel.education.notna())
    base, observations = clinical.data_sources(pd.DataFrame())
    sites = sorted(core.q.read(core.OLD/'data/community_split.csv').query("split=='test'").community)
    bootstrap = core.weights(sites)
    results = []
    for endpoint in ['turnover', 'incident_ADL_fraction']:
        for h, development_window in core.HORIZ.items():
            candidates = [w for w in core.PAIRS if w[1]-w[0] == h] if endpoint == 'turnover' else [
                development_window, *[w for w in clinical.PERIOD[h] if w[1] in observations]]
            assert candidates[0] == development_window
            for a,b in candidates:
                start = panel.loc[panel.year.eq(a)]
                if endpoint == 'turnover':
                    pairs = core.paired(panel, a, b)[['id','y']]
                    risk = start.merge(pairs,on='id',how='left',validate='1:1')
                else:
                    pairs = clinical.construct(base,observations,a,b)
                    risk = start.merge(pairs.loc[pairs.adl_count.eq(0),['id','y']],on='id',validate='1:1')
                community = aggregate(risk.rename(columns={'y':'outcome'}))
                if (a,b) == development_window:
                    train = community.query("split=='train'")
                    models = [fit(train, entropy) for entropy in (False, True)]
                test = community.query("split=='test'")
                assert set(train.community).isdisjoint(test.community)
                losses = []
                for settings, beta in models:
                    estimate = core.q.model.transform(test, settings) @ beta
                    pred = np.clip(estimate, 0, 9 if endpoint == 'turnover' else 1)
                    losses.append((test.outcome.to_numpy()-pred)**2)
                delta = losses[0]-losses[1]
                lo,hi = core.ci(core.resample(test,delta[:,None],sites,bootstrap)[:,0])
                results.append(dict(year=a,endyear=b,h=h,endpoint=endpoint,communities=len(test),
                                    baseline_people=test.baseline_people.sum(), followed_people=test.followed_people.sum(),
                                    training_communities=len(train),mean_group_entropy=test.H.mean(),mean_observed=test.outcome.mean(),
                                    mse_base=losses[0].mean(),mse_entropy=losses[1].mean(),gain=delta.mean(),lo=lo,hi=hi))
    frame=pd.DataFrame(results)
    assert len(frame)==14
    core.save(frame, 'community_prediction')


if __name__=='__main__':
    main()
