# Optional figure templates

The scripts draw main (M) and supplementary (S) panels from **separately prepared local summaries**. Supply your own aggregate tables. This module does not extract records, assemble these tables, or distribute data, estimates, manuscript text, or published artwork.

Use Python 3.12 in a separate environment and run from this directory. Replace the paths with private directories outside the repository.

```bash
python -m pip install -r requirements.txt
python draw_figures.py --input /private/main --output /private/main_plots 1 2
python draw_supplement.py --input /private/supplement --output /private/supp_plots 3
```

Omit the numbers to render the entire set. Each command reads only the required files. Main and supplementary panels have separate inputs and both write `FigN.pdf`, `FigN.svg`, and `FigN.png`. Use distinct output directories to avoid overwriting files. Check the fixed display ranges, label positions, and any clipping warnings for your inputs. Adapt the scales to local estimates before publication.

## Input conventions

Use comma-delimited UTF-8 files with column headers. Each table below identifies the required columns. Use integer years, integer counts, proportions on the 0–1 scale unless a field ends in `_pct`, and absolute error reductions calculated as reference minus augmented loss. Intervals use the same units as estimates.

- `h` is the follow-up interval in years (2, 3, 4, 5, 7). The six survey pairs are 2011–2013, 2013–2015, 2015–2018, 2011–2015, 2013–2018, and 2011–2018.
- For summaries with one pair per interval, use 2013–2015 for the two-year interval. For later clinical calibration, use 2013–2015, 2018–2020, and 2015–2020.
- The activity order is jogging, walking a long distance, walking a short distance, rising from a chair, climbing stairs, stooping or kneeling, reaching up, lifting or carrying, and picking up a coin. Edges use indices 1–9. Transitions use 0–8.
- Cohort keys are `CHARLS`, `HRS`, `ELSA`, `SHARE`, and `MHAS`. Diversity also includes `LASI`. For the pilot comparison cross `all_development` and `exclude_zhejiang_gansu` with `national_holdout` and `two_province_pilot`.

## Main panels

| Panel | CSV file | Columns and grouping |
| --- | --- | --- |
| M1, M2 | edges.csv | `h, item_A, item_B, edge_coefficient` for each unordered pair per interval |
| M1 | profiles.csv | `baseline_label, rank, predicted_probability, entropy, expected_turnover` for the top ten ranks per label (`Jogging only`, `Rising from a chair only`) |
| M1, M5 | external.csv | `cohort, endpoint, n, gain, lo, hi` by cohort and endpoint (`turnover`, `selfcare`) |
| M2 | within_score.csv | `h, score, p10, median, p90` per difficulty count |
| M2 | uncertainty.csv | `h, bin, H, observed_surprisal` per entropy group |
| M3 | national.csv | `year, endyear, h, n, gain, lo, hi, M0_mse, M1_mse, M2_mse, M3_mse, M4_mse` for the six pairs |
| M3 | pilot.csv | `validation, training, n, gain, lower, upper` for the national holdout with all development sites, then both pilot training variants |
| M3 | withheld.csv | `year, endyear, h, n, gain, lo, hi` for the three- and five-year intervals |
| M4 | subgroups.csv | `h, level, gain, lo, hi` for each four-, five-, and seven-year stratum |
| M4 | contrasts.csv | `h, level, diff, lo, hi` for each contrast at the same three intervals |
| M4 | pilot_contrasts.csv | `level, diff, diff_lower, diff_upper` for `male`, `60-74`, and `75+` |
| M4 | clinical.csv | `h, start_year, end_year, stage, events, n, brier_gain, lower95, upper95` for eight comparisons. Use `different_wavepair` for temporal validation |
| M4 | clinical_calibration.csv | `start_year, end_year, predicted, observed` by risk group for the augmented model in each later pair |
| M5 | profile_gap.csv | `cohort, surprisal_gap, gap_lo, gap_hi` per cohort |
| M5 | diversity.csv | `cohort, n, entropy, entropy_lo, entropy_hi` per cohort |
| M5 | share.csv | `prediction, outcome` by risk group |

M4 uses `Women`, `Men`, `45–59`, `60–74`, `75+`, `Urban`, `Rural`, `1–2`, and `3–8` for subgroup levels. Contrasts use `Men`, `60–74`, `75+`, `Rural`, and `3–8` against their reference levels. Preserve the en dashes here and the hyphen in the pilot file.

## Supplementary panels

| Panel | CSV file | Columns and grouping |
| --- | --- | --- |
| S1 | supp_hierarchy.csv | `year, n, violating, raw_walking_required_but_missing` per survey |
| S1 | supp_support_mass.csv | `year, endyear, mean_disallowed_mass, p95_disallowed_mass, max_disallowed_mass` per pair |
| S2 | supp_flow.csv | `year, endyear, split, eligible, observed, death, alive_missing_items, alive_no_interview, unknown` by pair and split (`train`, `test`) |
| S3 | node_transitions.csv | `year, endyear, node, onset_num, onset_den, recovery_num, recovery_den` per pair and activity |
| S4 | supp_sensitivity.csv | `year, endyear, analysis, gain, lower, upper` per pair and specification |
| S5 | pilot_calibration.csv | `training, validation, model, bin, predicted, observed` for all pilot combinations, in activity counts |
| S6 | cross_window.csv | `train_h, year, endyear, relative_pct` for each interval crossed with all six pairs |
| S7 | importance.csv | `year, endyear, model_blocks, variable, incremental_pct, share_pct` per pair, block count, and variable |
| S8 | clinical_calibration.csv | `h, start_year, end_year, model, bin, predicted, observed, n` by risk group in each later pair. This table differs from M4 |
| S9 | supp_group_entropy.csv | `year, standardized_group_entropy, crude_group_entropy, mean_personal_H2, score_mean, score_variance` per survey |
| S9 | community_prediction.csv | `endpoint, h, year, endyear, communities, gain, lo, hi` by interval and endpoint (`turnover`, `incident_ADL_fraction`) |

S4 keys are `primary`, `balanced_panel`, `age50`, `ipw_survivors`, `restricted_state_space`, and `seven_nodes`. S5 and S8 require both models (`M0` and `M1`). S7 uses `Baseline scores`, `Functional entropy`, `Age`, `Sex`, `Education`, `Rural residence`, and `Chronic disease count` for seven blocks. Add `Expected turnover` for eight blocks.

## Attribution

Typography, colors, and export settings were adapted from [TingxiYu/academic-figure-skill](https://github.com/TingxiYu/academic-figure-skill). See the [Apache 2.0 license for those components](LICENSE-Academic-Figure-Skill.txt). This version loads local summaries on demand, computes study-specific annotations at run time, and omits validation against private results.
