# Functional entropy

Python code for studying how predictable a person's future pattern of activity limitations is. The workflow develops time-specific transition models in the China Health and Retirement Longitudinal Study (CHARLS) and evaluates their transfer to harmonized aging cohorts.

Two people with the same number of difficulties can face different possible futures. Even if the expected number of changes is the same, a forecast can concentrate on one combination of activities or spread its probability across many combinations. Functional entropy measures this spread.

**Scope.** This repository contains analysis code, implementation notes, and mathematical checks. It contains no survey records, aggregate results, fitted parameters, manuscript, or supplementary files. The calculations support research on prediction and require independent evaluation before clinical use.

## Run without cohort data

Use Python 3.12 in a clean environment. The checks generate their inputs in memory. The last command prints the analysis sequence without running it.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B run_local.py
```

The tests verify state ordering, probability normalization, and entropy for a uniform distribution. They also construct two distributions with the same expected turnover but different entropy, then check a fitted network against an independent enumeration of all states.

## Measures

For a baseline binary activity profile $x$, a follow-up profile $y$, and $k$ activities, the conditional Ising model assigns a probability to each of the $2^k$ possible profiles. The model is fitted separately for each follow-up interval.

$$
P(y\mid x)=\frac{1}{Z(x)}
\exp\left(\sum_{j=1}^k (\alpha_j+\rho_j x_j)y_j+
\sum_{j<l}\theta_{jl}y_j y_l\right).
$$

The code fits a symmetric network by penalized pseudolikelihood and normalizes the joint distribution by enumerating every possible follow-up profile.

| Quantity | Computation | Interpretation |
| --- | --- | --- |
| Functional entropy | $H(x)=-\sum_y P(y\mid x)\log P(y\mid x)/(k\log 2)$ | Uncertainty in the future profile on a scale from 0 to 1 |
| Expected turnover | $E(x)=\sum_y P(y\mid x)d_H(x,y)$ | Mean number of activities expected to change difficulty status |
| Normalized surprisal | $-\log P(y_{\mathrm{obs}}\mid x)/(k\log 2)$ | How unexpected the observed profile was under the forecast |
| Observed turnover | $d_H(x,y_{\mathrm{obs}})$ | Number of activities with new or resolved difficulty |

Here $d_H$ is Hamming distance. Surprisal can exceed 1. Its conditional expectation under the fitted distribution equals normalized entropy. Agreement with observed follow-up profiles is an empirical question. Cross-sectional **group entropy** uses the distribution of profiles in a population and measures diversity at an assessment.

## Study design

- **Development and validation.** Split communities before model fitting. Estimate out-of-fold predictors in development communities and evaluate frozen forecasts in held-out communities over two, three, four, five, and seven years.
- **Transfer across periods.** Evaluate a later two-year wave pair and a separate four-year pilot sample. The three- and five-year sensitivity analyses combine other horizons with the target wave pair withheld.
- **Outcome prediction.** Compare models for activity turnover using paired changes in mean squared error. Assess incident self-care difficulty among people initially free of the relevant difficulties using Brier scores, discrimination, and calibration.
- **Cross-cohort comparisons.** Apply six-activity models in HRS, ELSA, SHARE, and MHAS. Analyze four self-care assistance items separately in KLoSA. LASI contributes to the cross-sectional comparison.
- **Uncertainty and robustness.** Use clustered inference, prespecified subgroup contrasts, multiplicity adjustment for selected comparisons, and sensitivity analyses of follow-up and survey routing.

## Code map

| Purpose | Entry points |
| --- | --- |
| Workflow order and input checks | [run_local.py](run_local.py) |
| Panel assembly and development folds | [Preparation](analysis/charls_entropy_validation/scripts/) |
| Network estimation and probability enumeration | [networks.py](analysis/charls_entropy_extension/scripts/networks.py) |
| Horizon-specific prediction and validation | [national_core.py](analysis/charls_function_entropy/scripts/national_core.py) |
| Pilot transfer and incident self-care difficulty | [pilot.py](analysis/charls_function_entropy/scripts/pilot.py), [clinical.py](analysis/charls_function_entropy/scripts/clinical.py) |
| Subgroups, variable importance, community analyses and sensitivity checks | [Study analyses](analysis/charls_function_entropy/scripts/) |
| Harmonization, transfer, local refitting and cross-sectional comparisons | [International cohorts](analysis/charls_function_entropy/multicohort/) |
| Independent checks with authorized inputs | [verify_study.py](analysis/charls_function_entropy/scripts/verify_study.py), [verify_transfer.py](analysis/charls_function_entropy/multicohort/scripts/verify_transfer.py) |

## Reconstruct the analysis locally

See [Input requirements and execution](INPUTS.md) for file schemas, study access, and the two Python environments. The full workflow starts with study-specific exports. The upstream software that produced the cleaned workbook and external exports was unavailable. Exact reproduction depends on matching those inputs and survey versions.

Run the full analysis in a separate, access-controlled working copy. It writes participant-level intermediates, model files, and aggregate outputs to local directories. Never publish that working copy. The repository ignores these files by default.

## Optional visualizations

The [plotting templates](visualization/README.md) describe the local summary tables needed to draw each panel. These tables require a separate aggregation step. Use a dedicated plotting environment and keep all inputs and figures outside the repository.

## About this code release

Based on the submission analysis by Zheng Zhu, Junwen Yu, Zuyun Liu, Bei Wu, and Xiang Qi. Public-facing changes standardize local paths, replace study-specific numeric checks with checks computed from the local inputs, and add tests that run without study data. The main estimation routines retain the submission implementation.

