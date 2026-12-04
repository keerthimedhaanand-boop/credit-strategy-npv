"""End-to-end pipeline: PD model -> expected NPV -> underwriting cut-off -> pricing grid.

Usage:  python run_pipeline.py data/lc_all.parquet
"""
import json, sys
from pathlib import Path
import duckdb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import CATEGORICAL, NUMERIC, build_features, label_bad  # noqa: E402
from npv import breakeven_apr, default_cash_ratio, expected_npv, realised_npv  # noqa: E402

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
gini = lambda y, p: 2 * roc_auc_score(y, p) - 1

# ---------------------------------------------------------------- data
raw = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "data/lc_all.parquet")
for c in ["issue_d", "last_pymnt_d", "earliest_cr_line"]:
    raw[c] = pd.to_datetime(raw[c], errors="coerce")
# 36-month loans issued up to mid-2014: almost all have reached a final outcome by the Nov-2017 snapshot
df = raw[(raw.term.astype(int) == 36) & (raw.issue_d <= "2014-06-01")
         & raw.loan_status.str.contains("Fully Paid|Charged Off|Default")].copy()
df["bad"] = label_bad(df.loan_status)
X = build_features(df)
train_mask = df.issue_d < "2013-01-01"           # out-of-time split
tr, te = df[train_mask], df[~train_mask]
Xtr, Xte, ytr, yte = X[train_mask], X[~train_mask], tr.bad, te.bad

# ---------------------------------------------------------------- PD models
lr = Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
         NUMERIC + []),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200), CATEGORICAL)])),
    ("clf", LogisticRegression(max_iter=2000, C=0.5))])
Xtr_lr = Xtr.copy(); Xte_lr = Xte.copy()
for c in ["annual_inc", "revol_bal"]:
    Xtr_lr[c] = np.log1p(Xtr_lr[c]); Xte_lr[c] = np.log1p(Xte_lr[c])
lr.fit(Xtr_lr, ytr)
p_lr = lr.predict_proba(Xte_lr)[:, 1]

gbm = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=200,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
gbm.fit(Xtr, ytr)
p_gbm = gbm.predict_proba(Xte)[:, 1]
# benchmark: LendingClub's own sub-grade (A1 best ... G5 worst) used as a rank score
subgrade_rank = te.sub_grade.rank(method="dense")

metrics = {
    "n_train": int(len(tr)), "n_test": int(len(te)),
    "train_period": f"{tr.issue_d.min():%b %Y} - {tr.issue_d.max():%b %Y}",
    "test_period": f"{te.issue_d.min():%b %Y} - {te.issue_d.max():%b %Y}",
    "bad_rate_train": float(ytr.mean()), "bad_rate_test": float(yte.mean()),
    "auc_logistic": roc_auc_score(yte, p_lr), "gini_logistic": gini(yte, p_lr),
    "auc_lightgbm": roc_auc_score(yte, p_gbm), "gini_lightgbm": gini(yte, p_gbm),
    "gini_lendingclub_subgrade": gini(yte, subgrade_rank),
    "mean_pd_lightgbm": float(p_gbm.mean()),
}

# ---------------------------------------------------------------- economics
k_def = default_cash_ratio(tr, ytr)
te = te.assign(pd_hat=p_gbm)
te["exp_npv"] = expected_npv(te.pd_hat.values, te.funded_amnt.values, te.installment.values, 36, k_def)
te["real_npv"] = realised_npv(te)
te["band"] = pd.qcut(te.pd_hat, 10, labels=[f"B{i:02d}" for i in range(1, 11)])  # B01 lowest risk
metrics["default_cash_ratio"] = k_def

# champion = book everything (what LendingClub did); challenger = only approve E[NPV] > 0
champ = te; chall = te[te.exp_npv > 0]
def book(d):
    return {"loans": int(len(d)), "approval_rate": len(d) / len(te), "bad_rate": float(d.bad.mean()),
            "lent_gbp": float(d.funded_amnt.sum()), "realised_npv_gbp": float(d.real_npv.sum()),
            "npv_per_100_lent": float(100 * d.real_npv.sum() / d.funded_amnt.sum())}
strategy = {"champion_book_all": book(champ), "challenger_npv_cutoff": book(chall),
            "declined": book(te[te.exp_npv <= 0])}

# ---------------------------------------------------------------- SQL band summary (DuckDB)
con = duckdb.connect()
con.register("scored", te[["band", "pd_hat", "bad", "int_rate", "funded_amnt", "exp_npv", "real_npv"]]
             .assign(band=lambda d: d.band.astype(str)))
band_sql = (Path(__file__).parent / "sql" / "band_summary.sql").read_text()
bands = con.execute(band_sql).df()
bands["breakeven_apr"] = [breakeven_apr(p, 10000, 36, k_def) for p in bands.avg_pd]
bands["apr_gap_pts"] = 100 * (bands.avg_apr - bands.breakeven_apr)
bands.to_csv(OUT / "band_summary.csv", index=False)

# ---------------------------------------------------------------- charts
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(bands.band, bands.avg_pd * 100, "o-", label="Predicted PD")
ax[0].plot(bands.band, bands.bad_rate * 100, "s--", label="Actual bad rate")
ax[0].set_title("Calibration by risk band (out-of-time test)"); ax[0].set_ylabel("%"); ax[0].legend()
ax[1].bar(bands.band, bands.realised_npv_per_100, color=["tab:green" if v > 0 else "tab:red" for v in bands.realised_npv_per_100])
ax[1].set_title("Realised NPV per $100 lent by risk band"); ax[1].axhline(0, color="k", lw=0.8)
for a in ax: a.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.savefig(OUT / "bands.png", dpi=130)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(bands.band, bands.avg_apr * 100, "o-", label="Actual APR charged")
ax.plot(bands.band, bands.breakeven_apr * 100, "s--", label="Break-even APR (E[NPV]=0)")
ax.set_title("Risk-based pricing grid"); ax.set_ylabel("APR %"); ax.legend(); ax.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.savefig(OUT / "pricing_grid.png", dpi=130)

imp = pd.Series(gbm.booster_.feature_importance("gain"), index=Xtr.columns).sort_values(ascending=False)
imp.to_csv(OUT / "feature_importance.csv")
json.dump({"metrics": metrics, "strategy": strategy}, open(OUT / "results.json", "w"), indent=2, default=float)
print(json.dumps({"metrics": metrics, "strategy": strategy}, indent=2, default=float))
print(bands.to_string()); print(imp.head(8))
