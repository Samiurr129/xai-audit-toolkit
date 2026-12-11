"""Interactive demo for the Explainable AI audit toolkit.

Run locally:
    streamlit run streamlit_app.py

The app rebuilds the exact selected model (same pipeline, seed and
train split as run_audit.py) and reads the audit results generated in
reports/metrics.json. Moving the threshold slider recomputes approval,
error and fairness rates live from the model probabilities on the
held-out test set. No numbers are hard-coded.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from xai_audit.audit import pick_sample_cases  # noqa: E402
from xai_audit.data import MODEL_FEATURES, PRETTY_NAMES, load_german_credit  # noqa: E402
from xai_audit.explain import predict_proba  # noqa: E402
from xai_audit.fairness import fairness_gaps, fairness_table  # noqa: E402
from xai_audit.model import evaluate, split_data, train_named_model  # noqa: E402

NAVY = "#1B3A5C"
TEAL = "#1F8A8C"
AMBER = "#E8A33D"
CORAL = "#D95D4E"
GREY = "#6B7280"
LIGHT = "#EAF0F5"

st.set_page_config(
    page_title="XAI Audit Toolkit: German Credit Risk",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1240px;}
    .kpi-card {background: #FFFFFF; border: 1px solid #D9E4EC; border-top: 4px solid #1F8A8C;
               border-radius: 10px; padding: 14px 16px; min-height: 104px;}
    .kpi-label {color: #6B7280; font-size: 0.78rem; font-weight: 700;
                letter-spacing: 0.06em; text-transform: uppercase;}
    .kpi-value {color: #1B3A5C; font-size: 1.85rem; font-weight: 800; line-height: 1.15;}
    .kpi-note {color: #6B7280; font-size: 0.82rem;}
    .verdict {background: #EAF0F5; border-left: 5px solid #1B3A5C; border-radius: 8px;
              padding: 14px 18px; color: #1B3A5C;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_results() -> dict:
    path = ROOT / "reports" / "metrics.json"
    if not path.exists():
        st.error("reports/metrics.json is missing. Run `python run_audit.py` first.")
        st.stop()
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_model_and_data(selected_model: str):
    df = load_german_credit()
    train_df, test_df = split_data(df)
    model = train_named_model(selected_model, train_df)
    proba = predict_proba(model, test_df)
    return model, train_df, test_df, proba


def kpi(column, label, value, note):
    column.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, title, height=420):
    fig.update_layout(
        title=dict(text=title, font=dict(color=NAVY, size=16)),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=NAVY, family="DejaVu Sans, sans-serif"),
        margin=dict(l=20, r=20, t=55, b=20),
        height=height,
        legend=dict(orientation="h", y=-0.14),
    )
    fig.update_xaxes(gridcolor=LIGHT, zerolinecolor=GREY)
    fig.update_yaxes(gridcolor=LIGHT, zerolinecolor=GREY)
    return fig


results = load_results()
model, train_df, test_df, proba_test = load_model_and_data(results["selected_model"])

# Sidebar controls
st.sidebar.title("Audit controls")
threshold = st.sidebar.slider(
    "Decision threshold (probability of bad credit)",
    min_value=0.20, max_value=0.70, value=0.50, step=0.01,
    help="Applicants at or above the threshold are declined. Lower values "
         "decline more applicants and catch more bad cases.",
)
case_labels = {
    "Highest-risk case": "highest_risk",
    "Borderline case": "borderline",
    "Lowest-risk case": "lowest_risk",
}
case_choice = st.sidebar.selectbox("Sample case for local explanation", list(case_labels))
subgroup_choice = st.sidebar.selectbox("Fairness subgroup", ["Sex group", "Age group"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Selected model:** {results['selected_model']}  \n"
    f"**Dataset:** {results['dataset']['n_rows']} applicants, "
    f"{results['dataset']['bad_credit_rate']:.0%} bad credit  \n"
    f"**Test set:** {results['dataset']['n_test']} applicants  \n"
    "**Sensitive attributes:** excluded from model inputs, used only for slicing"
)

metrics = evaluate(model, test_df, threshold=threshold)
group_column = "sex_group" if subgroup_choice == "Sex group" else "age_group"
fair_table = fairness_table(model, test_df, group_column, threshold=threshold)
gaps = fairness_gaps(fair_table)

st.title("Explainable AI Audit Toolkit")
st.markdown(
    "Auditing a credit risk model on the UCI Statlog German Credit dataset: "
    "what drives its decisions, whether those explanations are stable, and "
    "whether outcomes differ across groups. Adjust the threshold in the "
    "sidebar and every rate below updates from the real model."
)

cols = st.columns(5)
kpi(cols[0], "ROC AUC (test)", f"{metrics['roc_auc']:.3f}", "Ranking quality, threshold free")
kpi(cols[1], "Accuracy", f"{metrics['accuracy']:.1%}", f"At threshold {threshold:.2f}")
kpi(cols[2], "Approval rate", f"{metrics['approval_rate']:.1%}", "Share of test applicants approved")
kpi(cols[3], "Fairness gap", f"{gaps['approval_rate_gap']:.1%}",
    f"Approval gap, {subgroup_choice.lower()}")
kpi(cols[4], "Cost per applicant", f"{metrics['cost_per_applicant']:.3f}",
    "Approving a bad applicant costs 5, rejecting a good one costs 1")

st.markdown("")
tab_global, tab_local, tab_fair, tab_stability = st.tabs(
    ["Global explanations", "Local case explanation", "Fairness slices", "Stability and verdict"]
)

with tab_global:
    st.subheader("What drives the model overall?")
    importance = pd.DataFrame(results["permutation_importance"]).head(12).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=importance["importance_mean"],
            y=[PRETTY_NAMES.get(f, f) for f in importance["feature"]],
            orientation="h",
            marker_color=TEAL,
            error_x=dict(type="data", array=importance["importance_std"], color=GREY),
            hovertemplate="%{y}<br>AUC drop %{x:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Drop in ROC AUC when the feature is shuffled (10 repeats)")
    st.plotly_chart(style_fig(fig, "Grouped permutation importance (test set)"),
                    width="stretch")
    top = results["permutation_importance"][0]
    st.markdown(
        f"**Reading:** {PRETTY_NAMES[top['feature']]} dominates. Shuffling it drops "
        f"ROC AUC by {top['importance_mean']:.3f}, far more than any other single "
        "feature. Permutation importance can understate correlated features, so "
        "treat small values as weak evidence, not proof of irrelevance."
    )
    pdp_feature = st.selectbox(
        "Partial dependence feature",
        list(results["partial_dependence"].keys()),
        format_func=lambda f: PRETTY_NAMES.get(f, f),
    )
    pdp = results["partial_dependence"][pdp_feature]
    fig = go.Figure(
        go.Scatter(x=pdp["grid"], y=pdp["average_probability"], mode="lines",
                   line=dict(color=NAVY, width=3), fill="tozeroy",
                   fillcolor="rgba(31,138,140,0.15)")
    )
    fig.update_xaxes(title=PRETTY_NAMES.get(pdp_feature, pdp_feature))
    fig.update_yaxes(title="Average predicted probability of bad credit")
    st.plotly_chart(style_fig(fig, "Partial dependence (test set averages)", height=380),
                    width="stretch")

with tab_local:
    st.subheader(f"Why did the model score the {case_choice.lower()} this way?")
    local = results["local_explanations"][case_labels[case_choice]]
    decision = "decline" if local["case_probability_bad"] >= threshold else "approve"
    st.markdown(
        f"Predicted probability of bad credit: **{local['case_probability_bad']:.3f}**. "
        f"At threshold {threshold:.2f} the decision is **{decision}**. "
        f"Actual outcome: **{'bad' if local['actual_bad_credit'] else 'good'} credit**. "
        f"Local surrogate fidelity (R squared): **{local['surrogate_fidelity_r2']:.3f}**."
    )
    contributions = local["contributions"]
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["relative"] * len(contributions) + ["total"],
            x=[PRETTY_NAMES.get(c["feature"], c["feature"]) for c in contributions]
            + ["Net local effect"],
            y=[c["contribution"] for c in contributions]
            + [sum(c["contribution"] for c in contributions)],
            connector=dict(line=dict(color=GREY, dash="dot")),
            increasing=dict(marker=dict(color=CORAL)),
            decreasing=dict(marker=dict(color=TEAL)),
            totals=dict(marker=dict(color=NAVY)),
            hovertemplate="%{x}<br>%{y:+.3f} probability points<extra></extra>",
        )
    )
    fig.update_yaxes(title="Contribution (probability points)")
    fig = style_fig(fig, "Waterfall-style local explanation (surrogate, not SHAP)")
    fig.update_layout(margin=dict(l=75, r=20, t=55, b=20))
    st.plotly_chart(fig, width="stretch")
    cases = pick_sample_cases(test_df, proba_test)
    case_row = cases[case_labels[case_choice]][0]
    profile = pd.DataFrame(
        {
            "Feature": [PRETTY_NAMES.get(f, f) for f in MODEL_FEATURES],
            "Case value": [str(case_row[f]) for f in MODEL_FEATURES],
        }
    )
    with st.expander("Case profile (model input features only)"):
        st.dataframe(profile, width="stretch", hide_index=True)
    st.caption(
        "Contributions come from a weighted linear surrogate fitted around this "
        "case. They are a local approximation for review, not exact attributions "
        "and not SHAP values."
    )

with tab_fair:
    st.subheader(f"Outcomes by {subgroup_choice.lower()} at threshold {threshold:.2f}")
    fig = go.Figure()
    for metric, label, colour in [
        ("approval_rate", "Approval rate", TEAL),
        ("true_positive_rate_bad", "Bad cases caught", NAVY),
        ("false_positive_rate_bad", "Good cases rejected", AMBER),
    ]:
        fig.add_bar(
            x=[f"{g} (n={n})" for g, n in zip(fair_table["group"], fair_table["n"])],
            y=fair_table[metric], name=label, marker_color=colour,
            hovertemplate="%{x}<br>" + label + " %{y:.1%}<extra></extra>",
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Rate", range=[0, 1], tickformat=".0%")
    st.plotly_chart(style_fig(fig, f"Fairness slices: {subgroup_choice.lower()}"),
                    width="stretch")
    display = fair_table.copy()
    for col in ["actual_bad_rate", "approval_rate", "true_positive_rate_bad",
                "false_positive_rate_bad"]:
        display[col] = display[col].map(lambda v: f"{v:.1%}")
    display["roc_auc"] = display["roc_auc"].map(lambda v: f"{v:.3f}")
    display["mean_probability_bad"] = display["mean_probability_bad"].map(
        lambda v: f"{v:.3f}"
    )
    st.dataframe(display, width="stretch", hide_index=True)
    st.markdown(
        f"Approval gap **{gaps['approval_rate_gap']:.1%}**, bad-cases-caught gap "
        f"**{gaps['true_positive_rate_gap']:.1%}**, good-cases-rejected gap "
        f"**{gaps['false_positive_rate_gap']:.1%}**. Read these with group sizes "
        "and actual bad rates: small groups give noisy gaps, and excluding "
        "sensitive attributes from the inputs does not remove proxy effects."
    )

with tab_stability:
    st.subheader("Can the explanations be trusted to stay put?")
    stab = results["explanation_stability"]
    pert = results["prediction_perturbation"]
    cols = st.columns(3)
    kpi(cols[0], "Bootstrap rank stability",
        f"{stab['mean_spearman_rank_correlation']:.3f}",
        f"Mean Spearman correlation over {stab['n_bootstraps']} resamples")
    kpi(cols[1], "Worst bootstrap ranking",
        f"{stab['min_spearman_rank_correlation']:.3f}", "Minimum Spearman correlation")
    kpi(cols[2], "Decision flips under noise",
        f"{pert['decision_flip_rate_at_0_5']:.1%}",
        "Small numeric noise, threshold 0.50")
    st.markdown("")
    freq = sorted(stab["top5_frequency"].items(), key=lambda kv: kv[1], reverse=True)[:10]
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in freq][::-1],
            y=[PRETTY_NAMES.get(f, f) for f, _ in freq][::-1],
            orientation="h", marker_color=AMBER,
            hovertemplate="%{y}<br>In top five in %{x:.0%} of bootstraps<extra></extra>",
        )
    )
    fig.update_xaxes(title="Share of bootstrap samples in the top five", range=[0, 1],
                     tickformat=".0%")
    st.plotly_chart(style_fig(fig, "Explanation stability: top-five frequency"),
                    width="stretch")
    st.markdown(
        '<div class="verdict"><strong>Audit verdict.</strong> The model ranks risk '
        "moderately well and its headline drivers are plausible credit variables, "
        "but only the top group of drivers should be quoted, not an exact order. "
        "Local explanations are approximations with reported fidelity. Fairness "
        "gaps need group sizes and base rates beside them, and the threshold is a "
        "business cost decision: at 0.50 many bad cases are approved, which the "
        "dataset cost matrix penalises heavily. Try a lower threshold in the "
        "sidebar and watch approval, cost and fairness gaps move together.</div>",
        unsafe_allow_html=True,
    )

st.markdown("---")
st.caption(
    "Assumptions and limitations: historical German credit data in Deutschmarks "
    "(1,000 applicants) from the UCI Machine Learning Repository; not "
    "representative of current UK lending. Test set of 250, so metrics and "
    "fairness slices are uncertain. Permutation importance understates "
    "correlated features; partial dependence averages over some unrealistic "
    "feature combinations. Local explanations are weighted surrogate "
    "approximations, not SHAP values. Full method and numbers: README.md and "
    "reports/audit_report.md, regenerated by python run_audit.py."
)
