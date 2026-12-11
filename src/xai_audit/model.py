"""Model training and evaluation for the credit risk audit."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES

SEED = 42


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("scaler", StandardScaler())] if scale_numeric else []
    from sklearn.pipeline import Pipeline as _Pipe

    numeric = _Pipe(numeric_steps) if numeric_steps else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def candidate_models() -> dict:
    return {
        "Logistic regression": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        ),
        "Random forest": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400, min_samples_leaf=5, random_state=SEED, n_jobs=-1
                    ),
                ),
            ]
        ),
        "Histogram gradient boosting": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                        min_samples_leaf=20, random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def split_data(df, seed: int = SEED):
    """Stratified 75/25 train/test split. Returns row-indexed frames."""
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.25, stratify=df["bad_credit"], random_state=seed
    )
    return df.loc[train_idx].copy(), df.loc[test_idx].copy()


def select_and_train(train_df):
    """Pick the candidate with the best 5-fold CV ROC AUC on the train set.

    Returns (name, fitted_pipeline, cv_results) where cv_results maps
    model name to (mean_auc, std_auc).
    """
    X, y = train_df[MODEL_FEATURES], train_df["bad_credit"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    fitted = {}
    for name, pipe in candidate_models().items():
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_results[name] = (float(scores.mean()), float(scores.std()))
        pipe.fit(X, y)
        fitted[name] = pipe
    best_name = max(cv_results, key=lambda n: cv_results[n][0])
    return best_name, fitted[best_name], cv_results


def train_named_model(name: str, train_df):
    """Train one named candidate. Used by the demo app to rebuild the
    exact selected model (same pipeline and seed) without repeating
    cross-validation."""
    pipe = candidate_models()[name]
    pipe.fit(train_df[MODEL_FEATURES], train_df["bad_credit"])
    return pipe


def evaluate(model, df, threshold: float = 0.5) -> dict:
    """Metrics for predicting bad credit. Approval means prob below threshold."""
    y = df["bad_credit"].to_numpy()
    proba = model.predict_proba(df[MODEL_FEATURES])[:, 1]
    pred_bad = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred_bad, labels=[0, 1]).ravel()
    return {
        "n": int(len(df)),
        "bad_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred_bad)),
        "precision_bad": float(precision_score(y, pred_bad, zero_division=0)),
        "recall_bad": float(recall_score(y, pred_bad, zero_division=0)),
        "f1_bad": float(f1_score(y, pred_bad, zero_division=0)),
        "brier_score": float(brier_score_loss(y, proba)),
        "approval_rate": float((pred_bad == 0).mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        # Dataset cost matrix: approving a bad applicant costs 5,
        # rejecting a good applicant costs 1 (see german.doc).
        "cost_per_applicant": float((5 * fn + 1 * fp) / len(df)),
        "threshold": float(threshold),
    }
