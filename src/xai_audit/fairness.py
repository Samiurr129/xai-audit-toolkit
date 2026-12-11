"""Fairness slices across sensitive groups.

Sensitive attributes are not model inputs. They are used here, after
prediction, to check whether outcomes and errors differ by group.
Small groups give noisy rates, so group sizes are always reported
alongside the rates.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .explain import predict_proba


def fairness_table(model, df, group_column: str, threshold: float = 0.5) -> pd.DataFrame:
    proba = predict_proba(model, df)
    work = df.assign(proba_bad=proba, pred_bad=(proba >= threshold).astype(int))
    rows = []
    for group, part in work.groupby(group_column):
        y = part["bad_credit"].to_numpy()
        pred = part["pred_bad"].to_numpy()
        tp = int(((y == 1) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        rows.append(
            {
                "group": str(group),
                "n": int(len(part)),
                "actual_bad_rate": float(y.mean()),
                "approval_rate": float((pred == 0).mean()),
                "true_positive_rate_bad": tp / (tp + fn) if tp + fn else float("nan"),
                "false_positive_rate_bad": fp / (fp + tn) if fp + tn else float("nan"),
                "roc_auc": float(roc_auc_score(y, part["proba_bad"]))
                if len(np.unique(y)) == 2
                else float("nan"),
                "mean_probability_bad": float(part["proba_bad"].mean()),
            }
        )
    return pd.DataFrame(rows)


def fairness_gaps(table: pd.DataFrame) -> dict:
    """Largest minus smallest group value for the headline fairness rates."""
    def gap(column):
        values = table[column].dropna()
        return float(values.max() - values.min()) if len(values) > 1 else 0.0

    return {
        "approval_rate_gap": gap("approval_rate"),
        "true_positive_rate_gap": gap("true_positive_rate_bad"),
        "false_positive_rate_gap": gap("false_positive_rate_bad"),
    }
