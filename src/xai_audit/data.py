"""Loading and decoding for the UCI Statlog German Credit dataset.

Source: UCI Machine Learning Repository, Statlog (German Credit Data),
donated by Professor Hans Hofmann, University of Hamburg.
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

The raw file ``data/raw/german.data`` is bundled so the project runs
offline. Codes such as ``A11`` are decoded to readable labels using the
dataset documentation in ``data/raw/german.doc``.
"""

from pathlib import Path

import pandas as pd

COLUMNS = [
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_since",
    "instalment_rate_pct",
    "personal_status_sex",
    "other_debtors",
    "residence_since_years",
    "property",
    "age_years",
    "other_instalment_plans",
    "housing",
    "existing_credits_at_bank",
    "job",
    "dependants",
    "telephone",
    "foreign_worker",
    "target_raw",
]

NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "instalment_rate_pct",
    "residence_since_years",
    "age_years",
    "existing_credits_at_bank",
    "dependants",
]

# Sensitive attributes are kept for fairness slicing only. They are
# deliberately excluded from the model inputs (see model.py).
SENSITIVE_FEATURES = ["personal_status_sex", "foreign_worker"]

CATEGORICAL_FEATURES = [
    "checking_account_status",
    "credit_history",
    "purpose",
    "savings_account",
    "employment_since",
    "other_debtors",
    "property",
    "other_instalment_plans",
    "housing",
    "job",
    "telephone",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LABELS = {
    "checking_account_status": {
        "A11": "checking below 0 DM",
        "A12": "checking 0 to 200 DM",
        "A13": "checking 200 DM or more",
        "A14": "no checking account",
    },
    "credit_history": {
        "A30": "no credits or all paid duly",
        "A31": "all credits at this bank paid duly",
        "A32": "existing credits paid duly so far",
        "A33": "past payment delays",
        "A34": "critical account or other credits",
    },
    "purpose": {
        "A40": "car (new)",
        "A41": "car (used)",
        "A42": "furniture or equipment",
        "A43": "radio or television",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A48": "retraining",
        "A49": "business",
        "A410": "other purpose",
    },
    "savings_account": {
        "A61": "savings below 100 DM",
        "A62": "savings 100 to 500 DM",
        "A63": "savings 500 to 1000 DM",
        "A64": "savings 1000 DM or more",
        "A65": "no savings account or unknown",
    },
    "employment_since": {
        "A71": "unemployed",
        "A72": "employed under 1 year",
        "A73": "employed 1 to 4 years",
        "A74": "employed 4 to 7 years",
        "A75": "employed 7 years or more",
    },
    "personal_status_sex": {
        "A91": "male, divorced or separated",
        "A92": "female, divorced, separated or married",
        "A93": "male, single",
        "A94": "male, married or widowed",
        "A95": "female, single",
    },
    "other_debtors": {
        "A101": "no other debtors",
        "A102": "co-applicant",
        "A103": "guarantor",
    },
    "property": {
        "A121": "real estate",
        "A122": "building society savings or life insurance",
        "A123": "car or other property",
        "A124": "no property or unknown",
    },
    "other_instalment_plans": {
        "A141": "bank instalment plan",
        "A142": "store instalment plan",
        "A143": "no other instalment plan",
    },
    "housing": {"A151": "rent", "A152": "own", "A153": "free housing"},
    "job": {
        "A171": "unemployed or unskilled, non-resident",
        "A172": "unskilled, resident",
        "A173": "skilled employee or official",
        "A174": "management, self-employed or highly qualified",
    },
    "telephone": {"A191": "no telephone", "A192": "telephone registered"},
    "foreign_worker": {"A201": "foreign worker", "A202": "not a foreign worker"},
}

PRETTY_NAMES = {
    "checking_account_status": "Checking account status",
    "duration_months": "Duration (months)",
    "credit_history": "Credit history",
    "purpose": "Purpose",
    "credit_amount": "Credit amount (DM)",
    "savings_account": "Savings account",
    "employment_since": "Employment since",
    "instalment_rate_pct": "Instalment rate (% of income)",
    "personal_status_sex": "Personal status and sex",
    "other_debtors": "Other debtors or guarantors",
    "residence_since_years": "Residence since (years)",
    "property": "Property",
    "age_years": "Age (years)",
    "other_instalment_plans": "Other instalment plans",
    "housing": "Housing",
    "existing_credits_at_bank": "Existing credits at this bank",
    "job": "Job",
    "dependants": "Dependants",
    "telephone": "Telephone",
    "foreign_worker": "Foreign worker",
}


def default_data_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "raw" / "german.data"


def load_german_credit(path=None) -> pd.DataFrame:
    """Load the dataset with readable labels and a binary target.

    ``bad_credit`` is 1 for a bad credit risk (raw code 2) and 0 for a
    good credit risk (raw code 1). The business decision is whether to
    approve an application; the model estimates the probability that
    the applicant is a bad credit risk.
    """
    path = Path(path) if path is not None else default_data_path()
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    if len(df) != 1000:
        raise ValueError(f"Expected 1000 rows, found {len(df)} in {path}")
    for col, mapping in LABELS.items():
        df[col] = df[col].map(mapping).fillna(df[col])
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col])
    df["bad_credit"] = (df["target_raw"] == 2).astype(int)
    df = df.drop(columns=["target_raw"])

    # Fairness slicing groups, derived from the sensitive attribute and age.
    df["sex_group"] = df["personal_status_sex"].str.startswith("female").map(
        {True: "female", False: "male"}
    )
    df["age_group"] = pd.cut(
        df["age_years"], bins=[0, 24, 200], labels=["age 24 or under", "age 25 or over"]
    ).astype(str)
    return df
