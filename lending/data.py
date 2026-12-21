"""Load the Lending Club CSV into model features. Target: default = 1 if the loan was Charged Off.

Only fields known at origination are used (no payment history), so the score is usable at decision time.
"""
from __future__ import annotations

import pandas as pd

NUMERIC = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "open_acc", "pub_rec", "revol_bal",
           "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies", "term_months", "emp_years", "grade_num"]
CATEGORICAL = ["home_ownership", "verification_status", "purpose", "application_type", "initial_list_status"]
FEATURES = NUMERIC + CATEGORICAL
GRADES = "ABCDEFG"


def parse_emp_years(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return float("nan")
    s = str(s)
    if s.startswith("<"):
        return 0.0
    if s.startswith("10"):
        return 10.0
    return float(s.split()[0])


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Raw rows (CSV columns or API payload) -> model features. Missing values stay NaN; the pipeline imputes them."""
    out = pd.DataFrame(index=df.index)
    for c in ("loan_amnt", "int_rate", "installment", "annual_inc", "dti", "open_acc", "pub_rec", "revol_bal",
              "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies"):
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else float("nan")
    out["term_months"] = pd.to_numeric(df["term"].astype(str).str.extract(r"(\d+)")[0], errors="coerce") if "term" in df else float("nan")
    out["emp_years"] = df["emp_length"].map(parse_emp_years) if "emp_length" in df else float("nan")
    out["grade_num"] = df["grade"].astype(str).str.strip().str.upper().str[:1].map({g: i for i, g in enumerate(GRADES)}) if "grade" in df else float("nan")
    for c in CATEGORICAL:
        out[c] = df[c].astype(str).str.strip() if c in df else "unknown"
    return out[FEATURES]


def load_csv(path: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Returns (X, y, issue_date). Rows with an unknown outcome are dropped; ordered by issue date."""
    df = pd.read_csv(path)
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    # the Kaggle file uses "Jan-15"; other exports use "Jan-2015"
    d = df["issue_d"].astype(str)
    df["_date"] = pd.to_datetime(d, format="%b-%y", errors="coerce").fillna(pd.to_datetime(d, format="%b-%Y", errors="coerce"))
    df = df.dropna(subset=["_date"]).sort_values("_date")
    y = (df["loan_status"] == "Charged Off").astype(int)
    return featurize(df), y, df["_date"]
