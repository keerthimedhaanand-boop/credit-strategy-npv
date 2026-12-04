# credit-strategy-npv

**Underwriting strategy and cohort NPV model for unsecured personal loans, built on 247,000 real LendingClub loans.**

This project answers the questions a credit analyst on a lending team works on every day:

1. How risky is each applicant? (probability-of-default model)
2. Is each loan worth writing at the price we charge? (loan-level and cohort **NPV**)
3. Where should the approval cut-off sit, and what does it cost in growth? (champion vs challenger)
4. Is each risk band priced correctly? (risk-based **pricing grid** and break-even APR)

## Data

Public LendingClub loan book (1.65M loans issued 2007–2017, snapshot Nov 2017), via the
[`LendingClubData`](https://github.com/kuhnrl30/LendingClubData) archive. The modelling set is every
**36-month loan issued Jun 2007 – Jun 2014 that has reached a final outcome** (247,379 loans), so the
outcomes are real rather than censored.

* **Bad** = Charged Off or Default.
* **Out-of-time split:** train on loans issued 2007–2012 (75,004 loans), test on 2013 – Jun 2014 (172,375 loans).
* Only application-time information is used. LendingClub's own grade and interest rate are kept out of the model,
  so it is an **independent scorecard**; the grade is used only as a benchmark.

## Results (out-of-time test, 172,375 loans)

### 1. PD model

| Model | AUC | Gini |
|---|---|---|
| Logistic regression (scorecard-style) | 0.629 | 0.259 |
| **LightGBM** | **0.636** | **0.271** |
| Benchmark: LendingClub sub-grade (uses bureau score, which this data does not include) | – | 0.298 |

* The model is well calibrated across the book: mean predicted PD 13.0% vs actual bad rate 12.7%.
* Calibration drifts in the riskiest band (B10: predicted 27.5% vs actual 22.7%), a clear candidate for recalibration.
* Strongest drivers: revolving utilisation, income, loan-to-income, credit history length, loan purpose, recent searches.

![bands](outputs/bands.png)

### 2. Economics

Assumptions (deliberately simple and easy to challenge in `src/npv.py`): 5% cost of funds used as the discount rate,
$100 acquisition cost per loan, 1% a year servicing cost on the average balance.

* A defaulting loan returns on average **$0.57 per $1 lent** in present value (economic LGD ≈ 43%).
* **Every risk band was profitable in reality**, from $1.18 per $100 lent (riskiest band) to $3.43 (middle band).
* For bands B01–B09, expected NPV lands within about $0.70 per $100 of realised NPV.

### 3. Underwriting strategy: champion vs challenger

| Strategy | Approval rate | Bad rate | Lent | Realised NPV | NPV per $100 lent |
|---|---|---|---|---|---|
| Champion: book every loan | 100% | 12.7% | $2.19bn | $57.7m | $2.64 |
| **Challenger: approve only if E[NPV] > 0** | **69%** | 13.7% | $1.51bn | $54.7m | **$3.61 (+37%)** |
| Loans the challenger declines | 31% | 10.4% | $0.67bn | $3.0m | $0.44 |

**Key finding:** the NPV cut-off earns **37% more per $ lent** while keeping **95% of total profit** with 31% less capital.
It does not decline mainly on risk: it declines thin-margin loans (low APR and small balances where the fixed $100
acquisition cost dominates), which is why the challenger's bad rate is slightly higher. The trade-off is growth versus
return on capital. A lender with capital to spare would keep booking the declined loans, since they are still marginally positive.

### 4. Risk-based pricing grid

![pricing](outputs/pricing_grid.png)

The break-even APR (the rate at which expected NPV = 0 for a $10,000, 36-month loan) rises from 7.9% in the safest band to
17.3% in the riskiest. LendingClub priced bands B01–B09 1.5–2.8 percentage points above break-even, but **the riskiest
band was priced 0.9 points below its expected break-even**, so either that band needs repricing or the PD model needs
recalibrating for the tail. Full numbers are in [`outputs/band_summary.csv`](outputs/band_summary.csv).

## How it works

| File | What it does |
|---|---|
| `src/features.py` | Application-time features (loan-to-income, credit history length, utilisation…) |
| `src/npv.py` | Expected NPV, realised NPV, default cash ratio and break-even APR |
| `sql/band_summary.sql` | DuckDB SQL that rolls loan-level scores up to risk bands |
| `run_pipeline.py` | Runs everything end to end and writes `outputs/` |

```bash
pip install -r requirements.txt
bash scripts/get_data.sh            # downloads and converts the public data
python run_pipeline.py data/lc_all.parquet
```

## Limitations

* US peer-to-peer loans, not UK bank lending; UK affordability rules (FCA CONC 5.2A) and Consumer Duty would add
  affordability and fair-value checks on top of a pure NPV rule.
* No bureau score in the public data, which caps model power.
* Accepted loans only, so the model has not seen applicants LendingClub declined (reject inference not attempted).
* Cash flows are spread evenly between issue and last payment, which is an approximation of the true timing.



Companion project: [lending-portfolio-monitor](https://github.com/keerthimedhaanand-boop/lending-portfolio-monitor) (SQL vintage curves, arrears and actual-vs-expected monitoring).

*Author: Keerthi Medha Anand, MSc Advanced Data Science & AI, University of Liverpool*
