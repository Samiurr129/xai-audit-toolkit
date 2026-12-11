"""Smoke tests. Run with: python -m pytest tests/ -q
or without pytest: python tests/test_smoke.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_audit.data import MODEL_FEATURES, SENSITIVE_FEATURES, load_german_credit
from xai_audit.explain import local_surrogate_explanation, permutation_importance
from xai_audit.fairness import fairness_gaps, fairness_table
from xai_audit.model import evaluate, split_data, train_named_model


def test_dataset_loads():
    df = load_german_credit()
    assert len(df) == 1000
    assert df["bad_credit"].mean() == 0.3
    assert set(df["sex_group"]) == {"female", "male"}


def test_sensitive_features_excluded_from_model():
    for feature in SENSITIVE_FEATURES:
        assert feature not in MODEL_FEATURES


def test_model_trains_and_scores():
    df = load_german_credit()
    train_df, test_df = split_data(df)
    model = train_named_model("Random forest", train_df)
    metrics = evaluate(model, test_df)
    assert 0.65 < metrics["roc_auc"] < 0.90
    assert 0.0 <= metrics["approval_rate"] <= 1.0


def test_explanations_and_fairness_shapes():
    df = load_german_credit()
    train_df, test_df = split_data(df)
    model = train_named_model("Logistic regression", train_df)
    importance = permutation_importance(model, test_df, n_repeats=2)
    assert len(importance) == len(MODEL_FEATURES)
    explanation = local_surrogate_explanation(
        model, train_df, test_df.iloc[0], n_samples=300
    )
    assert 0.0 <= explanation["case_probability_bad"] <= 1.0
    assert len(explanation["contributions"]) == 8
    table = fairness_table(model, test_df, "sex_group")
    assert table["n"].sum() == len(test_df)
    assert fairness_gaps(table)["approval_rate_gap"] >= 0.0


if __name__ == "__main__":
    test_dataset_loads()
    test_sensitive_features_excluded_from_model()
    test_model_trains_and_scores()
    test_explanations_and_fairness_shapes()
    print("All smoke tests passed.")
