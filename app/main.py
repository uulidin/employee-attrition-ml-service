from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier, Pool
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import CAT_COLS, prepare_features

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="ML-сервис оценки риска увольнения сотрудников на базе CatBoost",
    version="1.0.0",
)

MODEL_PATH = Path("models/catboost_attrition.cbm")
model = CatBoostClassifier()
if MODEL_PATH.exists():
    model.load_model(str(MODEL_PATH))


class EmployeeData(BaseModel):
    age: float = Field(..., example=32)
    gender: str = Field(..., example="Female")
    marital_status: str = Field(..., example="Single")
    education_level: str = Field(..., example="Masters")
    department: str = Field(..., example="Engineering")
    job_role: str = Field(..., example="Software Engineer")
    job_level: float = Field(..., example=2)
    work_mode: str = Field(..., example="Onsite")
    monthly_income: float = Field(..., example=5800)
    stock_option_level: float = Field(..., example=0)
    salary_hike_pct: float = Field(..., example=11.0)
    years_at_company: float = Field(..., example=4.0)
    total_working_years: float = Field(..., example=8.0)
    years_since_promotion: float = Field(..., example=3.0)
    num_prior_companies: float = Field(..., example=2)
    commute_minutes: float = Field(..., example=45)
    overtime_hours_per_week: float = Field(..., example=12.0)
    business_travel_days_per_year: float = Field(..., example=10)
    training_hours: float = Field(..., example=16)
    manager_support_score: float = Field(..., example=4.5)
    burnout_score: float = Field(..., example=7.8)
    engagement_score: float = Field(..., example=4.2)
    work_life_balance_score: float = Field(..., example=4.0)
    performance_rating: float = Field(..., example=4)
    last_review_score: float = Field(..., example=8.5)
    perceived_ai_job_risk: float = Field(..., example=6.0)
    uses_ai_tools_at_work: int = Field(..., example=1)


class PredictionResponse(BaseModel):
    attrition_probability: float
    risk_level: str
    hr_recommendation: str


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "model_loaded": str(MODEL_PATH.exists())}


@app.post("/predict", response_model=PredictionResponse)
def predict_attrition(employee: EmployeeData) -> PredictionResponse:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model file not found. Run python -m src.train first.")

    df = pd.DataFrame([employee.model_dump()])
    X = prepare_features(df, for_catboost=True)
    X = X[model.feature_names_]

    pool = Pool(data=X, cat_features=CAT_COLS)
    prob = float(model.predict_proba(pool)[0, 1])

    if prob >= 0.50:
        risk = "HIGH"
        rec = "Критический риск оттока: рекомендуется провести 1-on-1 встречу, снизить переработки и пересмотреть нагрузку."
    elif prob >= 0.25:
        risk = "MEDIUM"
        rec = "Умеренный риск: стоит обсудить карьерный трек, гибридный формат работы и поддержку руководителя."
    else:
        risk = "LOW"
        rec = "Низкий риск увольнения: текущие условия работы и вовлеченность сотрудника в норме."

    return PredictionResponse(
        attrition_probability=round(prob, 4),
        risk_level=risk,
        hr_recommendation=rec,
    )
