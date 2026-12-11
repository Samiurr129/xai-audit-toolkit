# Study Guide: Explainable AI Audit Toolkit

Plain-words notes for studying this project before interviews. Every
number is from the actual run (seed 42). British English throughout.

## Shortest summary to memorise

> I audited a random forest credit risk model on the UCI German Credit
> data (1,000 applicants, 30% bad). Test ROC AUC was 0.795. Checking
> account status dominated permutation importance (AUC drop 0.131,
> about six times the next feature). Local surrogate explanations had
> fidelity R squared around 0.90 to 0.93. Bootstrap explanation
> stability was moderate (mean Spearman 0.778), so only the top group
> of drivers should be quoted. Approval rates looked equal by sex
> (gap 0.4 points) but error rates and base rates differed, and the
> default 0.50 threshold was poor under the 5-to-1 cost matrix:
> lowering it to 0.30 halved cost per applicant from 1.040 to 0.504.

Five numbers to hold in your head: AUC 0.795, checking status 0.131,
stability 0.778, approval gap 0.4 points, cost 1.040 to 0.504.

## Concepts step by step, in plain words

### 1. The decision and the target

The bank must approve or decline. The model does not decide; it
estimates the probability that an applicant is a bad credit risk.
A threshold turns probability into a decision: at or above the
threshold, decline; below it, approve. Model quality (ranking) and
decision quality (threshold plus costs) are separate questions.

### 2. Why sensitive attributes are excluded but still sliced

Personal status and sex, and foreign worker status, are not model
inputs. Using them to decline people would be discriminatory. But
excluding them does not guarantee fair outcomes, because other
features can act as proxies. So the audit keeps them aside and slices
outcomes by group after prediction. Exclusion is an input rule;
fairness slicing is an outcome check. You need both.

### 3. Model selection by cross-validation

Three candidates (logistic regression, random forest, histogram
gradient boosting) were compared on the train set only, using 5-fold
cross-validation: train on four fifths, score on the held-out fifth,
rotate, average. Random forest won with ROC AUC 0.787. The test set
(250 applicants) was touched only for final reporting, so the test
numbers are honest.

### 4. ROC AUC intuition, by hand

ROC AUC answers: pick one random bad applicant and one random good
applicant. How often does the model give the bad one a higher risk
score? AUC 0.795 means about 79.5% of such pairs are ranked the right
way round. AUC 0.50 is coin-flip ranking; 1.00 is perfect ranking.
AUC says nothing about the threshold or about whether probabilities
are calibrated. That is why the audit also reports the confusion
matrix, Brier score and cost.

Mini example by hand: bad scores 0.7, 0.4; good scores 0.3, 0.5.
Pairs: (0.7, 0.3) correct, (0.7, 0.5) correct, (0.4, 0.3) correct,
(0.4, 0.5) wrong. AUC = 3/4 = 0.75.

### 5. Permutation importance, by hand

Idea: if a feature matters, scrambling it should hurt the model.
Steps: score the model (AUC 0.795). Shuffle one column, breaking its
link to the outcome, and score again. The drop is the importance.
Checking account status: shuffling drops AUC by 0.131 on average over
10 repeats, so shuffled AUC is about 0.664. Duration drops it by only
0.021. Two cautions: correlated features share credit, so each looks
less important than it is; and shuffling can create unrealistic
applicants, so importance is about this model on this data, not about
the real world cause.

Grouped means shuffling the original feature (for example purpose,
with ten categories) before one-hot encoding, not shuffling each dummy
column separately. That keeps the explanation at the level a human
reasons about.

### 6. Partial dependence

Fix duration at 6 months for every test applicant, average the
predicted probabilities: 0.248. Repeat at 54 months: 0.365. The curve
shows how average risk moves with one feature. It is an average over
everyone, so it can hide subgroups, and it averages over unrealistic
combinations (a 54-month loan for an amount nobody borrows that long).

### 7. Local surrogate explanation

Global importance does not explain one person. For one case: create
1,500 perturbed copies by resampling each feature from the train data
with probability one half, score them with the black-box model, weight
copies by similarity to the case, and fit a small weighted linear
model (Ridge) to those scores. Its coefficients, grouped back to
original features, are the contributions. Fidelity R squared (0.928
for the highest-risk case) says how well the simple model mimics the
black box near that case. Low fidelity means do not trust the
explanation. This is in the spirit of LIME. It is not SHAP: SHAP
allocates credit using Shapley values from cooperative game theory
with different guarantees. Never claim SHAP if you fitted a surrogate.

### 8. Explanation stability

An explanation that changes when the sample changes slightly is not
evidence. Bootstrap: resample the 250 test rows with replacement,
recompute the importance ranking, compare rankings with Spearman rank
correlation (1 means identical order, 0 means unrelated). Mean 0.778
over 12 bootstraps is moderate: the top feature is rock solid (top
five in 100% of bootstraps), lower ranks shuffle. Honest reporting:
quote the top group, not an exact order from 1 to 18.

Prediction stability is different: add small noise (5% of each numeric
feature standard deviation) and watch decisions. Mean probability
change 0.005, only 0.8% of decisions flip at 0.50. Predictions are
calm even where rankings wobble.

### 9. Fairness slices and the base rate trap

Report four things per group: size, actual bad rate, approval rate,
and error rates. Female applicants: n=78, bad rate 34.6%, approval
83.3%, bad cases caught 33.3%. Male: n=172, bad rate 27.9%, approval
83.7%, caught 35.4%. Approval looks equal, but the model ranks female
applicants worse (AUC 0.758 against 0.811) and groups start from
different base rates. Age is sharper: under-25s have a 52.1% bad rate
but 83.3% approval, because only 28.0% of their bad cases are caught.
Equal approval can hide unequal errors. Small groups also mean noisy
rates: n=48 cannot support strong claims.

### 10. Threshold, costs and calibration

At 0.50: 49 bad applicants approved, 15 good declined. Cost per
applicant = (5 x 49 + 1 x 15) / 250 = 260 / 250 = 1.040. At 0.30:
13 bad approved, 61 good declined, cost = (65 + 61) / 250 = 0.504.
Accuracy falls (74.4% to 70.4%) while business cost halves, because
the two errors are not equally expensive. Brier score 0.165 measures
probability quality: mean squared error between predicted probability
and actual 0 or 1. Lower is better; always predicting the base rate
0.30 would score 0.21, so 0.165 beats the naive forecast.

## Shortest-form syntax for the core patterns

Train/test split, stratified, seeded:

```python
train_idx, test_idx = train_test_split(
    df.index, test_size=0.25, stratify=df["bad_credit"], random_state=42)
```

Pipeline with one-hot encoding (no leakage, preprocessing inside):

```python
pipe = Pipeline([("prep", ColumnTransformer([
    ("num", "passthrough", NUMERIC_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)])),
    ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                   random_state=42))])
pipe.fit(train[MODEL_FEATURES], train["bad_credit"])
proba = pipe.predict_proba(test[MODEL_FEATURES])[:, 1]
```

Permutation importance, one feature (the project batches all variants
into one predict call for speed):

```python
base = roc_auc_score(y, proba)
shuffled = test.copy()
shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
drop = base - roc_auc_score(y, model.predict_proba(shuffled[FEATURES])[:, 1])
```

Partial dependence, one grid value:

```python
modified = test.copy(); modified[feature] = value
average_risk = model.predict_proba(modified[FEATURES])[:, 1].mean()
```

Fairness slice skeleton:

```python
for group, part in work.groupby("sex_group"):
    approval = (part["proba_bad"] < threshold).mean()
```

Cost per applicant under the 5-to-1 matrix:

```python
cost = (5 * fn + 1 * fp) / len(df)
```

## Likely interview questions, with model answers

**Why random forest over logistic regression?**
Cross-validated ROC AUC on the train set: random forest 0.787, gradient
boosting 0.768, logistic regression 0.760. The gap is modest and the
test set is small, so I would not claim random forest is universally
better; it won this comparison under this protocol. Logistic regression
remains attractive where a regulator wants directly readable
coefficients.

**Why not use SHAP?**
The audit uses model-agnostic methods I implemented and can explain
line by line: grouped permutation importance, partial dependence and a
weighted local surrogate. SHAP would be a reasonable addition for
additive attributions, but the surrogate approach also reports fidelity,
which forces honesty about how well the explanation mimics the model.
I label methods exactly as what they are.

**Your approval rates are equal by sex. Is the model fair?**
That alone proves little. Base rates differ (34.6% against 27.9% bad),
ranking quality differs (AUC 0.758 against 0.811), group sizes are
small (78 and 172), and lowering the threshold widens the approval gap
to 5.0 points. Fairness needs error rates, base rates, sizes and
threshold sensitivity together, plus a decision about which fairness
criterion the business is accountable for. Criteria can conflict when
base rates differ.

**Accuracy is 74.4%. Is that good?**
Accuracy at 0.50 hides the cost structure. The model approves 49 of 75
bad applicants at that threshold. Under the dataset cost matrix,
lowering the threshold to 0.30 drops accuracy to 70.4% but halves cost
per applicant. I would choose the threshold from business costs on
validation data, not from accuracy.

**How do you know the explanations are trustworthy?**
Three checks. Permutation importance has repeat variability reported
(standard deviations). Bootstrap stability gives mean Spearman 0.778,
so I quote the top group only. Local surrogates report fidelity per
case (0.90 to 0.93 here); a low-fidelity explanation would be flagged,
not presented as fact.

**What are the biggest limitations?**
Historical data in Deutschmarks, 1,000 rows, wide uncertainty on
fairness slices, permutation importance understating correlated
features, and partial dependence averaging over unrealistic cases. It
is an audit method demonstration, not a deployable lending model.

**How does this connect to your doctoral research?**
My DBA research applies explainable AI audit thinking to supply chain
and hydrogen freight decisions, where a model recommendation also needs
global drivers, case-level reasons, stability evidence and group-level
outcome checks before managers or policymakers trust it. This project
is the same audit discipline on a clean public benchmark. (Describe
your own paper link in your words; do not quote results you have not
verified.)

**What would you do next with more time?**
Larger and current data, calibration assessment by group, SHAP as a
second local method to cross-check the surrogate, threshold selection
on validation folds with agreed costs, and monitoring for drift and
fairness gaps after deployment.

## Practise checklist

- [ ] Run `python run_audit.py` and `streamlit run streamlit_app.py`;
      move the threshold and explain what happens to approval, cost and
      the fairness gap, and why.
- [ ] Recompute cost per applicant at 0.50 and 0.30 by hand from the
      confusion matrices.
- [ ] Explain permutation importance and AUC to a non-technical person
      in two minutes each, using the mini examples above.
- [ ] Open `src/xai_audit/explain.py` and trace one local surrogate
      explanation end to end: perturb, weight, fit, group, fidelity.
- [ ] Say out loud why equal approval rates do not prove fairness,
      using the sex and age numbers.
- [ ] Change the seed, rerun, and note which findings move and which
      hold. That is stability thinking applied to your own claims.
- [ ] Practise the SHAP answer until it is automatic: what you used,
      what SHAP is, why fidelity reporting matters.
