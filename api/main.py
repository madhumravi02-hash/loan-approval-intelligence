from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from src.database import initialize_database, save_prediction, get_all_predictions
ROOT=Path(__file__).resolve().parents[1]; MODEL=ROOT/"models/best_model.joblib"
META=ROOT/"models/metadata.json"
app=FastAPI(title="Loan Approval Intelligence API",version="1.0.0",description="Educational demonstration only; not a lending decision service.")
@app.on_event("startup")
def startup_event():
    initialize_database()
class Application(BaseModel):
    Married:str|None=None; Dependents:str|None=None; Education:str|None=None; Self_Employed:str|None=None
    ApplicantIncome:float=Field(ge=0); CoapplicantIncome:float=Field(default=0,ge=0); LoanAmount:float|None=Field(default=None,ge=0)
    Loan_Amount_Term:float|None=Field(default=360,gt=0); Credit_History:float|None=Field(default=None,ge=0,le=1); Property_Area:str|None=None
@app.get("/health")
def health(): return {"status":"ok","model_loaded":MODEL.exists(),"educational_demo":True}

@app.get("/predictions")
def prediction_history():
    return get_all_predictions()
@app.post("/predict")
def predict(item: Application):
    if not MODEL.exists():
        raise HTTPException(503, "Model not trained. Run python -m src.data, then python -m src.train.")

    try:
        model = joblib.load(MODEL)
        row = item.model_dump()
        row["TotalIncome"] = (row.get("ApplicantIncome") or 0) + (row.get("CoapplicantIncome") or 0)

        probability = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
        label = "Y" if probability >= 0.5 else "N"

        metadata = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}

        result = {
            "prediction": label,
            "label": "likely approved" if label == "Y" else "likely not approved",
            "approval_probability": round(probability, 4),
            "threshold": 0.5,
            "top_global_features": metadata.get("top_global_features", []),
            "explanation_scope": "Global model associations only; not a case-specific explanation.",
            "notice": "Educational estimate only; not a credit decision or guarantee. Human review is required."
        }

        save_prediction(row, result)

        return result

    except Exception as exc:
        raise HTTPException(500, f"Prediction failed: {type(exc).__name__}") from exc
