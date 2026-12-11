"""End-to-end audit: train, explain, check stability and fairness, report."""

import json
from pathlib import Path

import numpy as np

from .data import PRETTY_NAMES, load_german_credit
from .explain import (
    explanation_stability,
    local_surrogate_explanation,
    partial_dependence,
    permutation_importance,
    predict_proba,
    prediction_perturbation_stability,
)
from .fairness import fairness_gaps, fairness_table
from .model import SEED, evaluate, select_and_train, split_data
from . import plots

ROOT = Path(__file__).resolve().parents[2]
PDP_FEATURES = ["duration_months", "credit_amount", "age_years"]


def pick_sample_cases(test_df, proba):
    """Three illustrative test cases: high risk, low risk, borderline."""
    order = np.argsort(proba)
    borderline = int(np.argmin(np.abs(proba - 0.5)))
    return {
        "highest_risk": (test_df.iloc[order[-1]], float(proba[order[-1]])),
        "lowest_risk": (test_df.iloc[order[0]], float(proba[order[0]])),
        "borderline": (test_df.iloc[borderline], float(proba[borderline])),
    }


def run_audit(root: Path = ROOT, make_figures: bool = True) -> dict:
    df = load_german_credit()
    train_df, test_df = split_data(df)
    model_name, model, cv_results = select_and_train(train_df)

    test_metrics = evaluate(model, test_df, threshold=0.5)
    proba_test = predict_proba(model, test_df)

    importance = permutation_importance(model, test_df, n_repeats=10, seed=SEED)
    pdp = {f: partial_dependence(model, test_df, f) for f in PDP_FEATURES}

    cases = pick_sample_cases(test_df, proba_test)
    local = {}
    for label, (row, _) in cases.items():
        explanation = local_surrogate_explanation(model, train_df, row, seed=SEED)
        local[label] = {
            "actual_bad_credit": int(row["bad_credit"]),
            "case_probability_bad": explanation["case_probability_bad"],
            "surrogate_fidelity_r2": explanation["surrogate_fidelity_r2"],
            "contributions": explanation["contributions"],
        }

    stability = explanation_stability(model, test_df, n_bootstraps=12, seed=SEED)
    perturbation = prediction_perturbation_stability(model, test_df, seed=SEED)

    fairness = {}
    for group_column, key in [("sex_group", "sex"), ("age_group", "age")]:
        table = fairness_table(model, test_df, group_column, threshold=0.5)
        fairness[key] = {
            "table": table.to_dict("records"),
            "gaps": fairness_gaps(table),
        }

    results = {
        "dataset": {
            "name": "Statlog (German Credit Data)",
            "source": "UCI Machine Learning Repository",
            "url": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
            "n_rows": int(len(df)),
            "bad_credit_rate": float(df["bad_credit"].mean()),
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "seed": SEED,
        },
        "model_selection_cv_roc_auc": {
            name: {"mean": mean, "std": std} for name, (mean, std) in cv_results.items()
        },
        "selected_model": model_name,
        "test_metrics": test_metrics,
        "permutation_importance": importance.to_dict("records"),
        "partial_dependence": {
            f: {"grid": grid.tolist(), "average_probability": avg.tolist()}
            for f, (grid, avg) in pdp.items()
        },
        "local_explanations": local,
        "explanation_stability": {
            k: v for k, v in stability.items() if k != "full_ranking"
        },
        "prediction_perturbation": perturbation,
        "fairness": fairness,
    }

    if make_figures:
        fig_dir = Path(root) / "figures"
        plots.plot_permutation_importance(importance, fig_dir / "permutation_importance.png")
        plots.plot_partial_dependence(pdp, fig_dir / "partial_dependence.png")
        plots.plot_local_explanation(
            local["highest_risk"], "highest-risk test case",
            fig_dir / "local_explanation_highest_risk.png",
        )
        plots.plot_local_explanation(
            local["borderline"], "borderline test case",
            fig_dir / "local_explanation_borderline.png",
        )
        sex_table = fairness_table(model, test_df, "sex_group", threshold=0.5)
        age_table = fairness_table(model, test_df, "age_group", threshold=0.5)
        plots.plot_fairness(sex_table, "sex group", fig_dir / "fairness_by_sex.png")
        plots.plot_fairness(age_table, "age group", fig_dir / "fairness_by_age.png")
        plots.plot_stability(stability, fig_dir / "explanation_stability.png")
        plots.plot_roc_and_calibration(
            test_df["bad_credit"].to_numpy(), proba_test,
            fig_dir / "roc_and_calibration.png",
        )

    reports_dir = Path(root) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (reports_dir / "audit_report.md").write_text(
        build_audit_report(results), encoding="utf-8"
    )
    return results


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def build_audit_report(r: dict) -> str:
    m = r["test_metrics"]
    top = r["permutation_importance"][:5]
    stab = r["explanation_stability"]
    pert = r["prediction_perturbation"]
    sex_gaps = r["fairness"]["sex"]["gaps"]
    age_gaps = r["fairness"]["age"]["gaps"]
    lines = [
        "# Explainable AI audit report: German credit risk",
        "",
        "Generated by `python run_audit.py` from the actual model run. "
        "Every number below comes from that run (seed "
        f"{r['dataset']['seed']}).",
        "",
        "## Decision and data",
        "",
        f"- Decision: approve or decline a credit application. The model estimates "
        f"the probability that an applicant is a bad credit risk.",
        f"- Dataset: {r['dataset']['name']} from the {r['dataset']['source']} "
        f"({r['dataset']['url']}), {r['dataset']['n_rows']} applicants, "
        f"{_pct(r['dataset']['bad_credit_rate'])} bad credit.",
        f"- Split: {r['dataset']['n_train']} train, {r['dataset']['n_test']} test, "
        "stratified, seed fixed.",
        "- Sensitive attributes (personal status and sex, foreign worker) are "
        "excluded from model inputs and used only for fairness slicing.",
        "",
        "## Model selection (5-fold cross-validation on the train set)",
        "",
    ]
    for name, scores in r["model_selection_cv_roc_auc"].items():
        marker = " (selected)" if name == r["selected_model"] else ""
        lines.append(
            f"- {name}: ROC AUC {scores['mean']:.3f} (std {scores['std']:.3f}){marker}"
        )
    cm = m["confusion_matrix"]
    lines += [
        "",
        "## Test performance at threshold 0.50",
        "",
        f"- ROC AUC {m['roc_auc']:.3f}, accuracy {_pct(m['accuracy'])}, "
        f"Brier score {m['brier_score']:.3f}.",
        f"- Approval rate {_pct(m['approval_rate'])}. Of actual bad cases, "
        f"{_pct(m['recall_bad'])} were flagged; of flagged cases, "
        f"{_pct(m['precision_bad'])} were actually bad.",
        f"- Confusion matrix (bad is positive): TP {cm['tp']}, FP {cm['fp']}, "
        f"FN {cm['fn']}, TN {cm['tn']}.",
        f"- Cost per applicant under the dataset cost matrix (approving a bad "
        f"applicant costs 5, rejecting a good applicant costs 1): "
        f"{m['cost_per_applicant']:.3f}.",
        "",
        "## Global explanation: grouped permutation importance",
        "",
        "Shuffling one original feature at a time on the test set and measuring "
        "the drop in ROC AUC (10 repeats). Top five:",
        "",
    ]
    for item in top:
        lines.append(
            f"- {PRETTY_NAMES.get(item['feature'], item['feature'])}: "
            f"AUC drop {item['importance_mean']:.3f} (std {item['importance_std']:.3f})"
        )
    lines += ["", "## Local explanations (local surrogate, not SHAP)", ""]
    for label, local in r["local_explanations"].items():
        drivers = ", ".join(
            f"{PRETTY_NAMES.get(c['feature'], c['feature'])} "
            f"({c['contribution']:+.3f})"
            for c in local["contributions"][:3]
        )
        lines.append(
            f"- {label.replace('_', ' ')} case: predicted probability of bad "
            f"credit {local['case_probability_bad']:.3f}, actual bad credit "
            f"{local['actual_bad_credit']}, surrogate fidelity R squared "
            f"{local['surrogate_fidelity_r2']:.3f}. Largest local contributions: "
            f"{drivers}."
        )
    lines += [
        "",
        "## Explanation and prediction stability",
        "",
        f"- Bootstrap explanation stability ({stab['n_bootstraps']} resamples of "
        f"the test set): mean Spearman rank correlation of permutation "
        f"importance rankings {stab['mean_spearman_rank_correlation']:.3f}, "
        f"minimum {stab['min_spearman_rank_correlation']:.3f}.",
        f"- Prediction perturbation (Gaussian noise at 5% of each numeric "
        f"feature standard deviation): mean absolute probability change "
        f"{pert['mean_abs_probability_change']:.3f}, decision flip rate at "
        f"threshold 0.50 {_pct(pert['decision_flip_rate_at_0_5'])}.",
        "",
        "## Fairness slices (test set, threshold 0.50)",
        "",
    ]
    for key, title in [("sex", "Sex group"), ("age", "Age group")]:
        lines.append(f"### {title}")
        lines.append("")
        for row in r["fairness"][key]["table"]:
            lines.append(
                f"- {row['group']} (n={row['n']}): actual bad rate "
                f"{_pct(row['actual_bad_rate'])}, approval rate "
                f"{_pct(row['approval_rate'])}, bad cases caught "
                f"{_pct(row['true_positive_rate_bad'])}, good cases rejected "
                f"{_pct(row['false_positive_rate_bad'])}, ROC AUC "
                f"{row['roc_auc']:.3f}."
            )
        lines.append("")
    lines += [
        f"Approval rate gap by sex: {_pct(sex_gaps['approval_rate_gap'])}. "
        f"Approval rate gap by age group: {_pct(age_gaps['approval_rate_gap'])}. "
        "Group sizes are small, so these gaps are noisy estimates, not proof "
        "of fairness or unfairness. Excluding sensitive attributes from the "
        "inputs does not remove proxy effects through correlated features.",
        "",
        "## Audit verdict",
        "",
        "The model ranks risk moderately well and its headline drivers are "
        "plausible credit variables, but three cautions follow from the checks "
        "above. First, explanation rankings move under bootstrapping, so only "
        "the top group of drivers should be quoted, not an exact order. "
        "Second, local surrogate explanations are approximations with the "
        "fidelity reported per case; they support review, not proof of why a "
        "decision was made. Third, fairness gaps must be read with group "
        "sizes and base rates, and a real deployment would need a larger, "
        "current, representative sample plus a cost-aware threshold choice.",
        "",
        "## Limitations",
        "",
        "- Historical German credit data in Deutschmarks; not representative of "
        "current UK lending.",
        "- Only 1,000 rows, so test metrics and fairness slices have wide "
        "uncertainty.",
        "- Permutation importance understates correlated features; partial "
        "dependence averages over unrealistic feature combinations.",
        "- No SHAP values are computed; local explanations are weighted "
        "surrogate approximations.",
        "",
    ]
    return "\n".join(lines)
