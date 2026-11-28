"""Reproducible EDA figures and a Welch test for the chosen target dataset."""
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind
from src.data import ROOT,PROCESSED

def main():
    if not PROCESSED.exists(): raise SystemExit("Run data preparation first: python -m src.data")
    df=pd.read_csv(PROCESSED); out=ROOT/"reports/generated"; out.mkdir(parents=True,exist_ok=True); sns.set_theme(style="whitegrid")
    fig,ax=plt.subplots(figsize=(6,4)); sns.countplot(data=df,x="Loan_Status",ax=ax); ax.set_title("Loan outcome counts"); fig.tight_layout(); fig.savefig(out/"loan_status_counts.png",dpi=150); plt.close(fig)
    for col in ["Credit_History","Education","Self_Employed","Property_Area"]:
        fig,ax=plt.subplots(figsize=(7,4)); sns.countplot(data=df,x=col,hue="Loan_Status",ax=ax); ax.set_title(f"Loan outcome by {col}"); fig.tight_layout(); fig.savefig(out/f"approval_by_{col.lower()}.png",dpi=150); plt.close(fig)
    for col in ["ApplicantIncome","TotalIncome","LoanAmount"]:
        fig,ax=plt.subplots(figsize=(7,4)); sns.boxplot(data=df,x="Loan_Status",y=col,ax=ax); ax.set_title(f"{col} by loan outcome"); fig.tight_layout(); fig.savefig(out/f"{col.lower()}_by_outcome.png",dpi=150); plt.close(fig)
    # Welch's independent t-test; descriptive association only, not causal evidence.
    approved=df.loc[df.Loan_Status.eq("Y"),"ApplicantIncome"].dropna(); rejected=df.loc[df.Loan_Status.eq("N"),"ApplicantIncome"].dropna()
    stat,p=ttest_ind(approved,rejected,equal_var=False)
    report={"question":"Is mean applicant income different between approved and rejected rows?","H0":"Population mean income is equal across observed outcome groups.","H1":"Population means differ.","test":"Welch independent-samples t-test, two-sided","approved_n":len(approved),"rejected_n":len(rejected),"approved_mean":float(approved.mean()),"rejected_mean":float(rejected.mean()),"t_statistic":float(stat),"p_value":float(p),"alpha":0.05,"interpretation":"Reject H0 at alpha=.05" if p<.05 else "Do not reject H0 at alpha=.05","caveat":"Association in this dataset is not causal; inspect distributions and dataset provenance."}
    (out/"income_hypothesis_test.json").write_text(json.dumps(report,indent=2),encoding="utf-8"); print(json.dumps(report,indent=2))
if __name__=="__main__":main()
