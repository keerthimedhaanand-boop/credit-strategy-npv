"""Convert the LendingClubData .rda files into one parquet file with the columns used here."""
import glob, sys
import pandas as pd, pyreadr

KEEP = ['id','loan_amnt','funded_amnt','term','int_rate','installment','grade','sub_grade','emp_length','home_ownership',
'annual_inc','verification_status','issue_d','loan_status','purpose','addr_state','dti','delinq_2yrs','earliest_cr_line',
'inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','total_pymnt','total_rec_prncp','total_rec_int',
'total_rec_late_fee','recoveries','collection_recovery_fee','last_pymnt_d','out_prncp','mort_acc','pub_rec_bankruptcies']

src, dst = sys.argv[1], sys.argv[2]
frames = []
for f in sorted(glob.glob(f"{src}/*.rda")):
    d = list(pyreadr.read_r(f).values())[0]
    frames.append(d[[c for c in KEEP if c in d.columns]])
df = pd.concat(frames, ignore_index=True)
for c in ["issue_d", "last_pymnt_d", "earliest_cr_line"]:
    df[c] = pd.to_datetime(df[c], errors="coerce")
df["term"] = df["term"].astype(int)
df.to_parquet(dst)
print(df.shape)
