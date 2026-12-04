"""Application-time features for unsecured personal loan PD modelling.

Only information known at the point of application is used. LendingClub's own
grade and interest rate are deliberately excluded so the model is an
independent scorecard (they are used later only as a benchmark and for pricing).
"""
import numpy as np
import pandas as pd

BAD_STATUSES = ("Charged Off", "Default")
NUMERIC = ["loan_amnt", "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths", "open_acc",
           "pub_rec", "revol_bal", "revol_util", "total_acc", "emp_years", "credit_hist_months",
           "loan_to_income", "revol_to_income"]
CATEGORICAL = ["home_ownership", "verification_status", "purpose"]


def months_between(later, earlier):
    return (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)


def label_bad(status: pd.Series) -> pd.Series:
    return status.str.contains("|".join(BAD_STATUSES)).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["loan_amnt"] = df["loan_amnt"].astype(float)
    out["annual_inc"] = df["annual_inc"].clip(lower=1)
    out["dti"] = df["dti"].clip(0, 60)
    for c in ["delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "total_acc"]:
        out[c] = df[c]
    out["revol_bal"] = df["revol_bal"].astype(float)
    out["revol_util"] = df["revol_util"].clip(0, 1.5)
    emp = df["emp_length"].replace({"10+ years": "10", "< 1 year": "0", "n/a": np.nan})
    out["emp_years"] = pd.to_numeric(emp.str.extract(r"(\d+)")[0], errors="coerce")
    out["credit_hist_months"] = months_between(df["issue_d"], df["earliest_cr_line"])
    out["loan_to_income"] = out["loan_amnt"] / out["annual_inc"]
    out["revol_to_income"] = out["revol_bal"] / out["annual_inc"]
    for c in CATEGORICAL:
        out[c] = df[c].fillna("UNKNOWN").astype("category")
    return out
