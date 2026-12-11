# Explainable AI Audit Toolkit: Credit Risk

An end-to-end audit of a credit risk model: what drives its decisions,
whether those explanations are stable, and whether outcomes differ
across groups. Built by Samiur Rahman, Doctoral Researcher at the
University of Gloucestershire, whose research covers supply chain
management, machine learning, explainable AI, hydrogen freight and Net
Zero. The audit approach here (global and local explanations, stability
checks, fairness slices, and a written verdict) mirrors the structure
of his explainable AI audit research.

## Demo

The interactive Streamlit app rebuilds the exact selected model and
recomputes approval, cost and fairness rates live as the decision
threshold moves.

![Demo overview: KPI cards and grouped permutation importance](assets/demo-overview.png)

![Demo local explanation: waterfall-style surrogate contributions for the highest-risk case](assets/demo-local-explanation.png)

![Demo fairness slices by sex group](assets/demo-fairness.png)

Lowering the threshold from 0.50 towards 0.25 trades approval rate for
far fewer costly bad approvals:

![Animated demo: moving the decision threshold updates the KPI cards](assets/demo-threshold.gif)

### How to run the demo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_audit.py          # regenerates figures, metrics and the audit report
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (usually
http://localhost:8501). The app is also deploy-ready for Streamlit
Community Cloud: `streamlit_app.py` sits at the repository root,
`requirements.txt` is pinned with compatible ranges, and
`.streamlit/config.toml` carries the theme.

## Problem and business relevance

A lender approving or declining credit applications needs more than an
accurate model. It needs to explain decisions to applicants and
regulators, check that explanations do not change wildly between
samples, and check that outcomes are not systematically worse for one
group. This project audits all three on a real, public credit dataset.

The business decision is approve or decline. The model estimates the
probability that an applicant is a bad credit risk. The dataset cost
matrix matters: approving a bad applicant costs 5, while rejecting a
good applicant costs 1, so the default 0.50 threshold is not
automatically the right business choice.

## Dataset

Statlog (German Credit Data) from the UCI Machine Learning Repository,
donated by Professor Hans Hofmann, University of Hamburg:
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

- 1,000 applicants, 20 attributes, 30.0% bad credit.
- The raw file is bundled at `data/raw/german.data` with its
  documentation at `data/raw/german.doc`, so the project runs offline.
- Codes such as `A11` are decoded to readable labels in
  `src/xai_audit/data.py`.
- Split: 750 train, 250 test, stratified, seed 42.
- Sensitive attributes (personal status and sex, foreign worker) are
  excluded from model inputs and used only for fairness slicing. Age is
  a model input and is also sliced for fairness.

## Approach

1. **Model selection.** Logistic regression, random forest and
   histogram gradient boosting are compared by 5-fold cross-validated
   ROC AUC on the train set, inside scikit-learn pipelines with
   one-hot encoding for categorical features.
2. **Global explanations.** Grouped permutation importance shuffles
   one original feature at a time on the test set (10 repeats) and
   measures the drop in ROC AUC. Partial dependence sweeps duration,
   credit amount and age.
3. **Local explanations.** For the highest-risk, lowest-risk and
   borderline test cases, a weighted linear surrogate is fitted to
   perturbed copies of the case (in the spirit of LIME). Contributions
   are grouped back to original features, with surrogate fidelity
   reported per case. These are approximations, not SHAP values; no
   SHAP values are computed anywhere in this project.
4. **Stability checks.** Permutation rankings are recomputed on 12
   bootstrap resamples of the test set (Spearman rank correlation and
   top-five frequency), and predictions are perturbed with small
   numeric noise to measure decision flips.
5. **Fairness slices.** Approval rate, bad cases caught (true positive
   rate), good cases rejected (false positive rate) and ROC AUC are
   reported by sex group and age group, always with group sizes.
6. **Generated audit report.** `python run_audit.py` writes
   `reports/audit_report.md` and `reports/metrics.json` from the actual
   run, plus eight titled charts in `figures/`.

## Key findings (from the actual run, seed 42)

- **Selected model: random forest.** Cross-validated ROC AUC 0.787
  (std 0.011), against 0.768 (std 0.031) for histogram gradient
  boosting and 0.760 (std 0.023) for logistic regression.
- **Test performance at threshold 0.50:** ROC AUC 0.795, accuracy
  74.4%, Brier score 0.165, approval rate 83.6%. Only 34.7% of actual
  bad cases were flagged (26 of 75), while 63.4% of flagged cases were
  actually bad. Cost per applicant under the 5-to-1 cost matrix: 1.040.
- **The threshold is a business decision.** Lowering it to 0.30 on the
  test set catches 82.7% of bad cases and cuts cost per applicant to
  0.504, but approval falls to 50.8% and accuracy to 70.4%. At 0.25,
  cost rises again to 0.556. Accuracy alone would hide this trade-off.
- **One feature dominates.** Checking account status has permutation
  importance 0.131 (AUC drop, std 0.018), roughly six times the next
  feature, duration at 0.021, followed by credit history (0.017),
  credit amount (0.015) and age (0.010).
- **Partial dependence is plausible.** Average predicted probability of
  bad credit rises from 0.248 at 6 months duration to 0.365 at 54
  months, and from 0.313 at a credit amount near 609 DM to 0.405 near
  13,772 DM.
- **Local explanations are faithful locally.** Surrogate fidelity
  (R squared) is 0.928 for the highest-risk case (predicted 0.688,
  actually bad), 0.918 for the lowest-risk case (predicted 0.031,
  actually good) and 0.903 for the borderline case (predicted 0.497,
  actually bad). Checking account status is the largest contribution in
  the highest-risk (+0.047) and lowest-risk (-0.054) cases.
- **Explanations are moderately stable, not exact.** Mean Spearman
  rank correlation across 12 bootstraps is 0.778, minimum 0.649.
  Checking account status is in the top five in 100% of bootstraps and
  duration in 83%, but lower ranks move. Small numeric noise changes
  predicted probabilities by 0.005 on average and flips 0.8% of
  decisions at threshold 0.50.
- **Fairness slices need context.** At threshold 0.50 the approval gap
  by sex is small (female 83.3%, n=78; male 83.7%, n=172), yet actual
  bad rates differ (34.6% against 27.9%) and ROC AUC is lower for
  female applicants (0.758 against 0.811). By age, applicants aged 24
  or under have a 52.1% actual bad rate (n=48) but a similar approval
  rate (83.3%) to older applicants (83.7%, n=202), because only 28.0%
  of their bad cases are caught. Similar approval rates can therefore
  hide unequal error rates. Lowering the threshold to 0.25 widens the
  sex approval gap to 5.0 percentage points, so threshold choice and
  fairness must be audited together.

## Charts

Generated by `python run_audit.py` into `figures/`:

- `permutation_importance.png`: global explanation with error bars.
- `partial_dependence.png`: duration, credit amount and age.
- `local_explanation_highest_risk.png` and
  `local_explanation_borderline.png`: local surrogate contributions.
- `fairness_by_sex.png` and `fairness_by_age.png`: fairness slices.
- `explanation_stability.png`: bootstrap top-five frequency.
- `roc_and_calibration.png`: ROC curve and calibration by risk bin.

![Grouped permutation importance](figures/permutation_importance.png)

![Fairness slices by sex group](figures/fairness_by_sex.png)

## How to run the audit and tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_audit.py
python tests/test_smoke.py     # or: python -m pytest tests/ -q
```

`run_audit.py` takes under a minute and regenerates every figure,
`reports/metrics.json` and `reports/audit_report.md` deterministically
(seed 42 throughout).

## Project structure

```text
streamlit_app.py            Interactive demo (Streamlit and Plotly)
run_audit.py                Entry point for the full audit
src/xai_audit/data.py       Dataset loading and label decoding
src/xai_audit/model.py      Candidates, selection, evaluation, costs
src/xai_audit/explain.py    Permutation, partial dependence, local
                            surrogate, stability checks
src/xai_audit/fairness.py   Fairness slices and gaps
src/xai_audit/plots.py      Matplotlib charts, one palette
src/xai_audit/audit.py      Orchestration and generated audit report
data/raw/                   Bundled UCI dataset and documentation
figures/                    Generated PNG charts
reports/                    metrics.json and audit_report.md
assets/                     Demo screenshots and animated GIF
tests/test_smoke.py         Smoke tests
STUDY-GUIDE.md              Plain-words study notes and interview prep
```

## Limitations

- Historical German credit data in Deutschmarks. It is not
  representative of current UK lending, products or regulation.
- Only 1,000 rows, so test metrics and fairness slices have wide
  uncertainty. Group sizes are reported so gaps are not over-read.
- Permutation importance understates correlated features, and partial
  dependence averages over some unrealistic feature combinations.
- Local surrogate explanations are weighted linear approximations
  around one case. They support review; they do not prove why the
  model made a decision, and they are not SHAP values.
- Excluding sensitive attributes from the inputs does not remove proxy
  effects through correlated features.
- Threshold figures on the test set illustrate the trade-off. A real
  deployment would choose the threshold on validation data with agreed
  business costs, then monitor it.

## What was learned

- A single dominant feature (checking account status) can make a model
  look explainable while lower-ranked drivers are unstable. Stability
  checks stop an exact ranking being quoted with false confidence.
- Equal approval rates are not the same as equal treatment. Error
  rates and base rates must sit beside approval rates in any fairness
  claim.
- The default 0.50 threshold was the weakest business choice in the
  audit. With asymmetric costs, threshold selection deserves the same
  rigour as model selection.
- Batching shuffled variants into one prediction call made grouped
  permutation importance and bootstrapping fast enough to run as a
  routine check rather than a one-off.

## Licence

MIT. See `LICENSE`. The bundled dataset remains the property of its
donor and the UCI Machine Learning Repository; cite the source above
if you reuse it.
