"""Entry point: run the full XAI audit and regenerate figures and reports.

Usage:
    python run_audit.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from xai_audit.audit import run_audit  # noqa: E402


def main() -> None:
    results = run_audit()
    m = results["test_metrics"]
    print(f"Selected model: {results['selected_model']}")
    print(
        f"Test ROC AUC {m['roc_auc']:.3f} | accuracy {m['accuracy']:.3f} | "
        f"approval rate {m['approval_rate']:.3f} | "
        f"cost per applicant {m['cost_per_applicant']:.3f}"
    )
    print("Wrote figures/ (8 PNG charts), reports/metrics.json, reports/audit_report.md")


if __name__ == "__main__":
    main()
