"""Loan-level economics: expected (ex-ante) NPV and realised (ex-post) NPV.

Assumptions are deliberately simple and stated up front so they can be challenged:
  * cost of funds 5% a year, used as the discount rate
  * acquisition cost $100 per funded loan
  * servicing cost 1% a year of the average outstanding balance
"""
import numpy as np
import pandas as pd

COST_OF_FUNDS = 0.05
ACQUISITION_COST = 100.0
SERVICING_RATE = 0.01
MONTHLY = COST_OF_FUNDS / 12


def annuity_factor(n_months, r=MONTHLY):
    n_months = np.asarray(n_months, dtype=float)
    return (1 - (1 + r) ** (-n_months)) / r


def servicing_cost(amount, n_months):
    # average balance on an amortising loan is roughly half the original amount
    return SERVICING_RATE * amount * 0.5 * (n_months / 12)


def realised_npv(df: pd.DataFrame) -> pd.Series:
    """Discounted cash actually received minus amount lent and costs.

    Cash received (total_pymnt, net of collection fees) is spread evenly between the
    first month and the month of the last payment.
    """
    n = ((df["last_pymnt_d"].dt.year - df["issue_d"].dt.year) * 12
         + (df["last_pymnt_d"].dt.month - df["issue_d"].dt.month)).clip(lower=1).fillna(1)
    cash = (df["total_pymnt"] - df["collection_recovery_fee"]).clip(lower=0)
    pv = cash / n * annuity_factor(n)
    return pv - df["funded_amnt"] - ACQUISITION_COST - servicing_cost(df["funded_amnt"], n)


def default_cash_ratio(train: pd.DataFrame, bad: pd.Series) -> float:
    """Average PV of cash recovered from defaulting loans per $ lent (1 - this ~ economic LGD)."""
    d = train[bad == 1]
    n = ((d["last_pymnt_d"].dt.year - d["issue_d"].dt.year) * 12
         + (d["last_pymnt_d"].dt.month - d["issue_d"].dt.month)).clip(lower=1).fillna(1)
    cash = (d["total_pymnt"] - d["collection_recovery_fee"]).clip(lower=0)
    return float((cash / n * annuity_factor(n)).sum() / d["funded_amnt"].sum())


def expected_npv(pd_hat, amount, installment, term, k_default):
    """E[NPV] = (1-PD) * PV(scheduled payments) + PD * PV(cash from a defaulter) - amount - costs."""
    pv_perform = installment * annuity_factor(term)
    pv_default = k_default * amount
    exp_life = (1 - pd_hat) * term + pd_hat * 14  # defaulters stop paying after ~14 months on average
    return (1 - pd_hat) * pv_perform + pd_hat * pv_default - amount - ACQUISITION_COST - servicing_cost(amount, exp_life)


def breakeven_apr(pd_hat, amount, term, k_default, lo=0.0, hi=0.6):
    """Lowest APR at which E[NPV] >= 0 (bisection)."""
    for _ in range(50):
        mid = (lo + hi) / 2
        r = mid / 12
        inst = amount * r / (1 - (1 + r) ** (-term))
        if expected_npv(pd_hat, amount, inst, term, k_default) >= 0:
            hi = mid
        else:
            lo = mid
    return hi
