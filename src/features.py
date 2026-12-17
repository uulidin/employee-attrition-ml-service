import pandas as pd

CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
]

DROP_COLS = ["id", "attrition"]

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Возвращает список признаков для модели в строгом порядке."""
    return [c for c in df.columns if c not in DROP_COLS]

def prepare_features(df: pd.DataFrame, for_catboost: bool = False) -> pd.DataFrame:
    """
    Очищает признаки и приводит категориальные столбцы к нужному типу
    (str для CatBoost, category для LightGBM и XGBoost).
    """
    feature_cols = get_feature_columns(df)
    data = df[feature_cols].copy()

    for col in CAT_COLS:
        if col in data.columns:
            data[col] = data[col].fillna("Missing").astype(str)
            if not for_catboost:
                data[col] = data[col].astype("category")

    return data
