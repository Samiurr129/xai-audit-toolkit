"""Model-agnostic explanation methods, implemented directly.

Methods used here, labelled honestly:
- Grouped permutation importance: shuffle one original feature at a
  time (before preprocessing) and measure the drop in ROC AUC.
- Partial dependence: average predicted probability as one numeric
  feature is swept across a grid, holding the rest of each row fixed.
- Local surrogate explanation: sample perturbed copies of one case,
  weight them by similarity to the case, and fit a small weighted
  linear model to the black-box predictions. This is in the spirit of
  LIME; it is not SHAP and the coefficients are local approximations.

No SHAP values are computed anywhere in this project.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from .data import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES
from .model import SEED


def predict_proba(model, df) -> np.ndarray:
    return model.predict_proba(df[MODEL_FEATURES])[:, 1]


def permutation_importance(model, df, n_repeats: int = 10, seed: int = SEED) -> pd.DataFrame:
    """AUC drop when each original feature column is shuffled."""
    rng = np.random.default_rng(seed)
    y = df["bad_credit"].to_numpy()
    baseline = roc_auc_score(y, predict_proba(model, df))
    # Batch every shuffled variant into one prediction call. This gives
    # identical results to predicting variant by variant, far faster.
    variants = []
    keys = []
    for feature in MODEL_FEATURES:
        for repeat in range(n_repeats):
            shuffled = df.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            variants.append(shuffled)
            keys.append((feature, repeat))
    all_proba = predict_proba(model, pd.concat(variants, ignore_index=True))
    n = len(df)
    drops_by_feature = {f: [] for f in MODEL_FEATURES}
    for i, (feature, _repeat) in enumerate(keys):
        proba = all_proba[i * n : (i + 1) * n]
        drops_by_feature[feature].append(baseline - roc_auc_score(y, proba))
    rows = []
    for feature in MODEL_FEATURES:
        drops = drops_by_feature[feature]
        rows.append(
            {
                "feature": feature,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
            }
        )
    out = pd.DataFrame(rows).sort_values("importance_mean", ascending=False)
    out.attrs["baseline_auc"] = float(baseline)
    return out.reset_index(drop=True)


def partial_dependence(model, df, feature: str, grid=None, n_points: int = 20):
    """Average predicted probability of bad credit across a feature grid."""
    if feature not in NUMERIC_FEATURES:
        raise ValueError(f"Partial dependence here is numeric only, got {feature}")
    if grid is None:
        lo, hi = np.percentile(df[feature], [2, 98])
        grid = np.linspace(lo, hi, n_points)
    variants = []
    for value in grid:
        modified = df.copy()
        modified[feature] = value
        variants.append(modified)
    all_proba = predict_proba(model, pd.concat(variants, ignore_index=True))
    averages = all_proba.reshape(len(grid), len(df)).mean(axis=1)
    return np.asarray(grid, dtype=float), np.asarray(averages, dtype=float)


def _encode_for_surrogate(reference_df, rows_df):
    """One-hot encode categoricals and standardise numerics for the surrogate."""
    numeric = rows_df[NUMERIC_FEATURES].astype(float).copy()
    means = reference_df[NUMERIC_FEATURES].mean()
    stds = reference_df[NUMERIC_FEATURES].std().replace(0, 1)
    numeric = (numeric - means) / stds
    categorical = pd.get_dummies(rows_df[CATEGORICAL_FEATURES].astype(str), dtype=float)
    return pd.concat([numeric.reset_index(drop=True), categorical.reset_index(drop=True)], axis=1)


def local_surrogate_explanation(
    model, reference_df, case_row, n_samples: int = 1500, seed: int = SEED, top_k: int = 8
):
    """Explain one case with a weighted linear surrogate.

    Perturbed rows copy the case, then each feature is resampled from
    the reference (train) distribution with probability 0.5. Weights
    fall with the fraction of features changed. A Ridge regression is
    fitted to the model probabilities, and contributions are grouped
    back to original features. Contributions are in probability points
    and are a local approximation, not exact attributions.
    """
    rng = np.random.default_rng(seed)
    case = case_row[MODEL_FEATURES]
    perturbed = pd.DataFrame([case.to_dict()] * n_samples)
    changed = np.zeros((n_samples, len(MODEL_FEATURES)), dtype=float)
    for j, feature in enumerate(MODEL_FEATURES):
        mask = rng.random(n_samples) < 0.5
        sampled = rng.choice(reference_df[feature].to_numpy(), size=n_samples)
        values = perturbed[feature].to_numpy(dtype=object)
        values[mask] = sampled[mask]
        perturbed[feature] = values
        changed[mask, j] = 1.0
    for feature in NUMERIC_FEATURES:
        perturbed[feature] = perturbed[feature].astype(float)

    proba = predict_proba(model, perturbed.assign(bad_credit=0))
    distance = changed.mean(axis=1)
    weights = np.exp(-((distance / 0.35) ** 2))

    X_all = _encode_for_surrogate(reference_df, perturbed)
    case_frame = pd.DataFrame([case.to_dict()])
    X_case = _encode_for_surrogate(reference_df, case_frame).reindex(
        columns=X_all.columns, fill_value=0.0
    )
    surrogate = Ridge(alpha=1.0)
    surrogate.fit(X_all, proba, sample_weight=weights)
    fidelity_r2 = float(surrogate.score(X_all, proba, sample_weight=weights))

    # Contribution of each encoded column relative to the average
    # perturbed row, then grouped to the original feature.
    centre = np.average(X_all.to_numpy(), axis=0, weights=weights)
    contrib = surrogate.coef_ * (X_case.to_numpy()[0] - centre)
    grouped = {}
    for column, value in zip(X_all.columns, contrib):
        feature = column if column in MODEL_FEATURES else column.rsplit("_", 1)[0]
        # get_dummies joins feature and label with "_"; match longest prefix.
        if feature not in MODEL_FEATURES:
            matches = [f for f in CATEGORICAL_FEATURES if column.startswith(f + "_")]
            feature = max(matches, key=len) if matches else column
        grouped[feature] = grouped.get(feature, 0.0) + float(value)

    ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)
    case_proba = float(predict_proba(model, case_frame.assign(bad_credit=0))[0])
    return {
        "case_probability_bad": case_proba,
        "surrogate_fidelity_r2": fidelity_r2,
        "contributions": [
            {"feature": f, "contribution": float(v), "case_value": str(case[f])}
            for f, v in ranked[:top_k]
        ],
        "all_contributions": grouped,
    }


def explanation_stability(model, df, n_bootstraps: int = 12, seed: int = SEED) -> dict:
    """Bootstrap the test set and re-rank permutation importance each time.

    Reports the mean Spearman rank correlation against the full-sample
    ranking and how often each feature appears in the top five. Low
    stability means the headline ranking should not be over-interpreted.
    """
    rng = np.random.default_rng(seed)
    full = permutation_importance(model, df, n_repeats=5, seed=seed)
    full_rank = full.set_index("feature")["importance_mean"].rank(ascending=False)
    correlations = []
    top5_counts = {f: 0 for f in MODEL_FEATURES}
    for b in range(n_bootstraps):
        sample = df.sample(n=len(df), replace=True, random_state=int(rng.integers(1e9)))
        if sample["bad_credit"].nunique() < 2:
            continue
        boot = permutation_importance(model, sample, n_repeats=5, seed=seed + b + 1)
        boot_rank = boot.set_index("feature")["importance_mean"].rank(ascending=False)
        correlations.append(float(full_rank.corr(boot_rank, method="spearman")))
        for feature in boot.head(5)["feature"]:
            top5_counts[feature] += 1
    n_done = len(correlations)
    return {
        "n_bootstraps": n_done,
        "mean_spearman_rank_correlation": float(np.mean(correlations)) if correlations else 0.0,
        "min_spearman_rank_correlation": float(np.min(correlations)) if correlations else 0.0,
        "top5_frequency": {f: c / n_done for f, c in top5_counts.items() if c > 0},
        "full_ranking": full.to_dict("records"),
    }


def prediction_perturbation_stability(model, df, seed: int = SEED) -> dict:
    """How much predictions move when numeric inputs get small noise.

    Adds Gaussian noise of 5 percent of each numeric feature's
    standard deviation and reports the mean absolute probability change
    and the share of decisions that flip at a 0.5 threshold.
    """
    rng = np.random.default_rng(seed)
    base = predict_proba(model, df)
    noisy = df.copy()
    for feature in NUMERIC_FEATURES:
        scale = 0.05 * float(df[feature].std())
        noisy[feature] = noisy[feature] + rng.normal(0, scale, size=len(df))
    moved = predict_proba(model, noisy)
    return {
        "mean_abs_probability_change": float(np.mean(np.abs(moved - base))),
        "max_abs_probability_change": float(np.max(np.abs(moved - base))),
        "decision_flip_rate_at_0_5": float(np.mean((base >= 0.5) != (moved >= 0.5))),
    }
