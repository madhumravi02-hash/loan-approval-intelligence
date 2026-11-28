"""Dataset inspection, cleaning, and synthetic educational demo data."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/loan_applications.csv"
PROCESSED = ROOT / "data/processed/loan_applications.csv"
INPUT_COLUMNS = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History", "Property_Area"]
# Gender is retained in cleaned data for audit only and is excluded from model features.
FEATURES = ["Married", "Dependents", "Education", "Self_Employed", "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History", "Property_Area", "TotalIncome"]
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History", "TotalIncome"]
CATEGORICAL = ["Married", "Dependents", "Education", "Self_Employed", "Property_Area"]

def make_demo(path: Path = RAW, n: int = 800, seed: int = 17, overwrite: bool = False) -> pd.DataFrame:
    """Generate synthetic examples solely to smoke-test the workflow."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing data: {path}. Move it or pass --force-demo explicitly.")
    rng = np.random.default_rng(seed)
    income = np.clip(rng.lognormal(8.45, .55, n).astype(int), 1000, 100000)
    co = np.where(rng.random(n) < .38, 0, np.clip(rng.lognormal(7.9,.7,n).astype(int),500,70000))
    credit = rng.choice([1.0,0.0,np.nan],n,p=[.72,.18,.10])
    d = pd.DataFrame({"Gender":rng.choice(["Male","Female"],n,p=[.79,.21]),"Married":rng.choice(["Yes","No"],n,p=[.65,.35]),
      "Dependents":rng.choice(["0","1","2","3+"],n,p=[.56,.17,.17,.10]),"Education":rng.choice(["Graduate","Not Graduate"],n,p=[.78,.22]),
      "Self_Employed":rng.choice(["No","Yes"],n,p=[.86,.14]),"ApplicantIncome":income,"CoapplicantIncome":co,
      "LoanAmount":np.clip((income+co)*rng.uniform(.001,.006,n),20,700).round(1),"Loan_Amount_Term":rng.choice([120,180,240,300,360,480],n,p=[.03,.06,.08,.12,.68,.03]),
      "Credit_History":credit,"Property_Area":rng.choice(["Urban","Semiurban","Rural"],n)})
    # Artificial outcome recipe; absolutely not a real lending policy.
    score=1.5*(np.nan_to_num(credit,nan=.55)-.5)+.22*d.Property_Area.eq("Semiurban")+.12*d.Education.eq("Graduate")-.18*(d.LoanAmount/np.maximum(income+co,1))
    p=1/(1+np.exp(-score)); d["Loan_Status"]=np.where(rng.random(n)<p,"Y","N")
    if n>=20:
        d.loc[rng.choice(n,max(1,n//25),replace=False),"LoanAmount"]=np.nan
        d.loc[rng.choice(n,max(1,n//35),replace=False),"Gender"]=np.nan
    path.parent.mkdir(parents=True,exist_ok=True); d.to_csv(path,index=False); return d

def prepare(data: pd.DataFrame) -> tuple[pd.DataFrame,dict]:
    d=data.copy(); before=len(d); d.columns=[c.strip() for c in d.columns]
    required=set(INPUT_COLUMNS+["Loan_Status"]); missing=required-set(d.columns)
    if missing: raise ValueError(f"Missing required columns: {sorted(missing)}")
    d=d.drop_duplicates().copy()
    for c in ["Gender"]+CATEGORICAL: d[c]=d[c].astype("string").str.strip().replace({"":pd.NA,"nan":pd.NA})
    for c in ["ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term","Credit_History"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    d["Loan_Status"]=d.Loan_Status.astype("string").str.strip().str.upper().replace({"APPROVED":"Y","REJECTED":"N","YES":"Y","NO":"N"})
    invalid=~d.Loan_Status.isin(["Y","N"]); invalid_count=int(invalid.sum()); d=d.loc[~invalid].copy()
    d["TotalIncome"]=d.ApplicantIncome.fillna(0)+d.CoapplicantIncome.fillna(0)
    report={"rows_before":before,"rows_after":len(d),"exact_duplicates_removed":before-int(data.drop_duplicates().shape[0]),"invalid_target_rows_removed":invalid_count,"missing_by_column":d.isna().sum().astype(int).to_dict(),"outliers_removed":0,"outlier_note":"Preserve extremes pending investigation; an outlier is not automatically an error."}
    return d,report

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",type=Path); p.add_argument("--make-demo",action="store_true"); p.add_argument("--force-demo",action="store_true",help="allow --make-demo to replace the default raw CSV"); a=p.parse_args()
    if a.make_demo:
        make_demo(overwrite=a.force_demo); print(f"Wrote clearly synthetic data: {RAW}"); return
    src=a.input or RAW
    if not src.exists(): raise SystemExit(f"Dataset not found: {src}. Use --make-demo or --input PATH.")
    clean,report=prepare(pd.read_csv(src)); PROCESSED.parent.mkdir(parents=True,exist_ok=True); clean.to_csv(PROCESSED,index=False)
    out=ROOT/"reports/generated"; out.mkdir(parents=True,exist_ok=True)
    import json; (out/"data_quality.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    clean.describe(include="all").transpose().to_csv(out/"descriptive_statistics.csv")
    clean.Loan_Status.value_counts(dropna=False).rename_axis("Loan_Status").to_csv(out/"class_balance.csv")
    print(f"Prepared {len(clean)} rows; reports at {out}")
if __name__=="__main__": main()
