"""Compare, tune, evaluate, and save classical loan outcome classifiers.

The holdout is not used for model selection. All learned imputation, scaling and
encoding live inside each cross-validated pipeline to prevent preprocessing leakage.
"""
import json
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.data import ROOT, FEATURES, NUMERIC, CATEGORICAL, PROCESSED

def build_pipeline(estimator):
    prep=ColumnTransformer([
      ("num",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),NUMERIC),
      ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),CATEGORICAL)])
    return Pipeline([("preprocess",prep),("model",estimator)])

def get_top_features(fitted, limit=8):
    names=fitted.named_steps["preprocess"].get_feature_names_out()
    estimator=fitted.named_steps["model"]
    values=getattr(estimator,"feature_importances_",None)
    if values is None and hasattr(estimator,"coef_"): values=np.abs(estimator.coef_[0])
    if values is None: return []
    ix=np.argsort(np.asarray(values))[-limit:][::-1]
    return [{"feature":str(names[i]),"importance":float(values[i])} for i in ix]

def main():
    if not PROCESSED.exists(): raise SystemExit("First run python -m src.data --make-demo, then python -m src.data")
    df=pd.read_csv(PROCESSED); X=df[FEATURES]; y=df.Loan_Status.map({"N":0,"Y":1})
    if y.isna().any(): raise ValueError("Target must contain only Y/N")
    if y.nunique()!=2 or y.value_counts().min()<5: raise ValueError("Need at least five rows of each target class for stratified 5-fold CV")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    candidates={
      "logistic_regression":LogisticRegression(max_iter=2000,class_weight="balanced"),
      "decision_tree":DecisionTreeClassifier(class_weight="balanced",min_samples_leaf=3,random_state=42),
      "random_forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1),
      "gradient_boosting":GradientBoostingClassifier(random_state=42)}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42); rows=[]; fitted={}
    for name,est in candidates.items():
        pipe=build_pipeline(est); scores=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring="f1",n_jobs=-1); pipe.fit(Xtr,ytr)
        rows.append({"model":name,"stage":"baseline","cv_f1_mean":float(scores.mean()),"cv_f1_std":float(scores.std())}); fitted[name]=pipe
    tuned=[]
    grids={
      "logistic_regression":{"model__C":[.1,1.0,10.0]},
      "random_forest":{"model__n_estimators":[200,350],"model__max_depth":[None,6],"model__min_samples_leaf":[2,5]}}
    for name,grid in grids.items():
        search=GridSearchCV(build_pipeline(candidates[name]),grid,scoring="f1",cv=cv,n_jobs=-1,refit=True)
        search.fit(Xtr,ytr); fitted[name+"_tuned"]=search.best_estimator_
        row={"model":name+"_tuned","stage":"tuned","cv_f1_mean":float(search.best_score_),"cv_f1_std":float(search.cv_results_["std_test_score"][search.best_index_]),"best_params":search.best_params_}
        rows.append(row); tuned.append(row)
    # Compare all baseline and tuned candidates by CV F1 only; holdout metrics
    # remain an unbiased final comparison and never influence selection.
    selected=max(rows,key=lambda r:r["cv_f1_mean"])["model"]
    final=fitted[selected]; prob=final.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
    cm=confusion_matrix(yte,pred,labels=[0,1])
    group_metrics=[]
    groups=df.loc[Xte.index,"Gender"].fillna("Unknown").astype(str)
    for group in sorted(groups.unique()):
        mask=(groups.to_numpy()==group); gy=yte.to_numpy()[mask]; gp=pred[mask]
        group_metrics.append({"audit_attribute":"Gender","group":group,"n":int(mask.sum()),"observed_approval_rate":float(gy.mean()),"predicted_approval_rate":float(gp.mean()),"precision":float(precision_score(gy,gp,zero_division=0)),"recall":float(recall_score(gy,gp,zero_division=0)),"f1":float(f1_score(gy,gp,zero_division=0))})
    metrics={"accuracy":float(accuracy_score(yte,pred)),"precision":float(precision_score(yte,pred,zero_division=0)),"recall":float(recall_score(yte,pred,zero_division=0)),"f1":float(f1_score(yte,pred,zero_division=0)),"roc_auc":float(roc_auc_score(yte,prob)),"confusion_matrix":{"labels":["N","Y"],"rows_actual_columns_predicted":cm.tolist()},"threshold":.5,"gender_subgroup_audit":group_metrics,"audit_note":"Gender is excluded from predictors; subgroup metrics are a limited screening check, do not prove fairness, and may be unstable for small groups."}
    out=ROOT/"models"; out.mkdir(exist_ok=True); joblib.dump(final,out/"best_model.joblib")
    packages={}
    for package in ["pandas","numpy","scikit-learn"]:
        try: packages[package]=version(package)
        except PackageNotFoundError: packages[package]="unknown"
    metadata={"model_version":"1.0.0","training_utc":datetime.now(timezone.utc).isoformat(),"packages":packages,"selected_model":selected,"features":FEATURES,"positive_class":"Y / approved","evaluation":metrics,"cv_results":rows,"top_global_features":get_top_features(final),"selection_note":"Chosen by training-set cross-validation F1. The fixed 0.5 threshold is educational; no business costs were provided.","data_note":"Inspect dataset provenance and limitations. The included demo data is synthetic."}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    reports=ROOT/"reports/generated"; reports.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(reports/"model_comparison.csv",index=False)
    (reports/"holdout_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metadata,indent=2))
if __name__=="__main__": main()
