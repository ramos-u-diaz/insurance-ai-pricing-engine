# Model analysis: what the GLM and XGBoost each learned

This document records what was learned by comparing the Poisson GLM (the rating-plan benchmark)
with the production XGBoost model. Every number comes from the commands listed at the end, run on
the freMTPL2 data. Scores are on the held-out test split (101,702 policies) unless stated otherwise.
Each model was fit once on one split, so differences are directional, not precisely quantified.

## Summary

- XGBoost beats the GLM clearly on the test split: Gini 0.340 vs 0.258, deviance 0.577 vs 0.604.
- Where the two models look different, the cause is usually correlated factors or coarse bands,
  not a genuinely different view of risk. Three examples are below.
- Two band definitions in the GLM were costing accuracy. Fixing them lifted the GLM's Gini from
  0.258 to 0.280, closing about 27% of the gap to XGBoost. The rest of the gap is not yet explained.
- The production XGBoost model is not affected by the band issues (it uses the raw numbers).

## 1. What the GLM says (relativities)

Each factor level is compared with the level holding most of the exposure, with the other factors
held fixed. Base frequency: 0.0665 claims per policy-year.

| Factor | Level | One-way | GLM |
|---|---|---|---|
| Bonus-malus | 60-69 | 1.67 | 1.83 |
| Bonus-malus | 90-99 | 2.63 | 2.93 |
| Bonus-malus | 120-149 | 5.81 | 6.59 |
| Vehicle age | New | 2.05 | 2.10 |
| Driver age | 18-25 | 1.77 | **0.90** |
| Driver age | 26-35 | 0.96 | 0.72 |
| Area | E | 1.28 | 1.13 |

"One-way" is the observed frequency of the level divided by the base level's, with nothing else
controlled. Where it differs from the GLM column, the factor was borrowing signal from another factor.

## 2. Young drivers: the one-way number is mostly bonus-malus

Building the GLM up one factor at a time shows where the young-driver effect goes:

| Step | 18-25 relativity |
|---|---|
| Age alone | 1.771 |
| + bonus-malus | 0.856 |
| + vehicle age | 0.876 |
| + area, fuel, power (full GLM) | 0.897 |

Young drivers carry worse bonus-malus (average 88.9 for ages 18-25, against 56.2 for 36-50). Once
that is controlled for, the raw 77% surcharge disappears. In a rating plan this matters: charging
for age and for bonus-malus independently double-counts.

## 3. GLM vs XGBoost, factor by factor

Partial dependence turns XGBoost into the same language: force every policy to one level, predict,
average, and divide by the base level. Most factors agree within a few percent. Three do not:

| Factor | Level | GLM | XGBoost | What probably explains it |
|---|---|---|---|---|
| Area | E | 1.13 | 0.98 | Area is derived from Density, which XGBoost also sees; forcing Area alone leaves Density unchanged |
| Driver age | 18-25 | 0.90 | 1.22 | Not resolved (see section 4) |
| Bonus-malus | 90-99 | 2.93 | 2.33 | Thin data (3.7% of exposure) and XGBoost's regularization |

Partial dependence forces unrealistic combinations when factors are correlated, so a gap in these
curves is a lead to investigate, not proof that either model is right.

## 4. The young-driver gap does not improve the fit

Adding an age x bonus-malus term to the GLM moved its 18-25 figure to 1.24, matching XGBoost, but
test Gini only went from 0.2584 to 0.2594. The two GLMs predict almost the same thing for the
policies that actually exist, so the difference lives in combinations that are rare in the data
(young drivers with a low bonus-malus). This is the likely reading, not a proven one.

## 5. Where XGBoost actually wins

Comparing the two models policy by policy on the test split, and totalling the difference in
deviance by segment, points at specific bands:

| Segment | Exposure | Share of XGBoost's advantage | GLM predicted / actual | XGBoost predicted / actual |
|---|---|---|---|---|
| Vehicle age 0 | 4.7% | 46% | 0.58 | 1.10 |
| Vehicle age 1 | 9.1% | 13% | 1.73 | 0.96 |
| Bonus-malus 60 | 2.6% | part of 11% | 0.66 | 0.90 |

The GLM's "New" band lumps vehicle ages 0 and 1, which behave very differently, so the band looks
calibrated while both halves are wrong. Its bonus-malus band labeled "50-59" also contains
bonus-malus 60, because the bins are right-inclusive: the label should read 50-60.

## 6. Fixing the bands

| Model | Deviance | Gini | Share of the gap to XGBoost closed (Gini) |
|---|---|---|---|
| GLM | 0.6041 | 0.2584 | 0% |
| + vehicle age 0 and 1 split | 0.5976 | 0.2725 | 17% |
| + bonus-malus 50 / 51-59 / 60 split | 0.5967 | 0.2804 | 27% |
| XGBoost | 0.5772 | 0.3399 | 100% |

The segment errors are gone (vehicle age 0: 0.58 to 1.09, vehicle age 1: 1.73 to 0.94). The share
of the gain measured per segment (59% for vehicle age) overstated what one fix could recover,
because that gain also contains XGBoost's better ranking inside the segment.

## 7. Which variables matter

Variables that carry the same information are grouped (Density, Log_Density and Area count once).

| Variable | SHAP share (XGBoost) | Scramble penalty, XGBoost | Scramble penalty, GLM |
|---|---|---|---|
| Bonus-malus | 38% | 0.041 | 0.033 |
| Vehicle age | 22% | 0.052 | 0.013 |
| Driver age | 19% | 0.015 | 0.003 |
| Density / area | 10% | 0.007 | 0.001 |
| Vehicle power | 7% | 0.010 | 0.000 |
| Fuel type | 3% | 0.010 | 0.000 |

SHAP measures how much a variable moves XGBoost's predictions. The scramble penalty is how much
the test deviance gets worse when the variable is shuffled among policies. The GLM leans almost
entirely on bonus-malus and vehicle age; XGBoost spreads its reliance over all six. Fuel type is
the odd one: its average effect is small, but scrambling it hurts XGBoost 30 times more than the
GLM, which suggests XGBoost uses it together with other variables. That is a guess, not tested.

## Decisions and open questions

- **Keep XGBoost as the production model.** The quality gate already compares it with the GLM.
- **If a GLM rating plan is wanted,** adopt GLM-specific bands (vehicle age split at 0 and 1,
  bonus-malus split at 50, 51-59 and 60) and fix the labels. Do not change the shared bands in
  `features.py` without retraining, since XGBoost uses `VehAge_Group`.
- **Not explained yet:** about 73% of the Gini gap. Candidates are smooth effects of driver age and
  vehicle power, density, and interactions (fuel type in particular). Next tests would be a GLM
  with smooth terms and SHAP interaction values.
- **Not measured:** uncertainty on the Gini differences (one split, no resampling).

## Reproduce

```
python -m insurance_pricing.relativities --model-dir models --data data/processed/train/train.csv
python -m insurance_pricing.partial_dependence --model-dir models --data data/processed/train/train.csv
python -m insurance_pricing.buildup --data data/processed/train/train.csv --factor DrivAge_Group
python -m insurance_pricing.interaction --splits-dir data/processed --model-dir models
python -m insurance_pricing.segments --splits-dir data/processed --model-dir models
python -m insurance_pricing.bands --splits-dir data/processed --model-dir models
python -m insurance_pricing.importance --splits-dir data/processed --model-dir models
```

Outputs (tables and charts) are written to `analysis/`, which is not committed. Charts need
`pip install -e ".[analysis]"`.
