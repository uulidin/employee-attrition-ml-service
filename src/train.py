import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import xgboost as xgb
import shap
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.features import CAT_COLS, prepare_features

warnings.filterwarnings("ignore")

def main() -> None:
    print("1. Загружаем данные...")
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y = (train["attrition"] == "Yes").astype(int)

    X_cb = prepare_features(train, for_catboost=True)
    X_test_cb = prepare_features(test, for_catboost=True)

    X_tree = prepare_features(train, for_catboost=False)
    X_test_tree = prepare_features(test, for_catboost=False)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_lgb = np.zeros(len(train))
    oof_cb = np.zeros(len(train))
    oof_xgb = np.zeros(len(train))

    test_lgb = np.zeros(len(test))
    test_cb = np.zeros(len(test))
    test_xgb = np.zeros(len(test))

    last_cb_model = None

    print("2. Запускаем обучение 3 моделей на 5 фолдах...")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train, y), 1):
        print(f"\n--- Fold {fold}/5 ---")
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        # 1. LightGBM
        model_lgb = lgb.LGBMClassifier(
            n_estimators=2500,
            learning_rate=0.03,
            num_leaves=45,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model_lgb.fit(
            X_tree.iloc[tr_idx],
            y_tr,
            eval_set=[(X_tree.iloc[va_idx], y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
        )
        oof_lgb[va_idx] = model_lgb.predict_proba(X_tree.iloc[va_idx])[:, 1]
        test_lgb += model_lgb.predict_proba(X_test_tree)[:, 1] / skf.n_splits

        # 2. CatBoost
        model_cb = CatBoostClassifier(
            iterations=1200,
            learning_rate=0.07,
            depth=6,
            eval_metric="AUC",
            cat_features=CAT_COLS,
            thread_count=-1,
            border_count=128,
            random_seed=42 + fold,
            verbose=0,
        )
        model_cb.fit(
            X_cb.iloc[tr_idx],
            y_tr,
            eval_set=(X_cb.iloc[va_idx], y_va),
            early_stopping_rounds=60,
        )
        oof_cb[va_idx] = model_cb.predict_proba(X_cb.iloc[va_idx])[:, 1]
        test_cb += model_cb.predict_proba(X_test_cb)[:, 1] / skf.n_splits
        last_cb_model = model_cb

        # 3. XGBoost (с нативной поддержкой категорий)
        model_xgb = xgb.XGBClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=2.0,
            reg_lambda=5.0,
            eval_metric="auc",
            early_stopping_rounds=60,
            enable_categorical=True,
            tree_method="hist",
            n_jobs=-1,
            random_state=42 + fold,
        )
        model_xgb.fit(
            X_tree.iloc[tr_idx],
            y_tr,
            eval_set=[(X_tree.iloc[va_idx], y_va)],
            verbose=False,
        )
        oof_xgb[va_idx] = model_xgb.predict_proba(X_tree.iloc[va_idx])[:, 1]
        test_xgb += model_xgb.predict_proba(X_test_tree)[:, 1] / skf.n_splits

        print(
            f"LGB: {roc_auc_score(y_va, oof_lgb[va_idx]):.5f} | "
            f"CB: {roc_auc_score(y_va, oof_cb[va_idx]):.5f} | "
            f"XGB: {roc_auc_score(y_va, oof_xgb[va_idx]):.5f}"
        )

    auc_lgb = roc_auc_score(y, oof_lgb)
    auc_cb = roc_auc_score(y, oof_cb)
    auc_xgb = roc_auc_score(y, oof_xgb)

    # Подбираем оптимальные веса ансамбля
    oof_stack = np.column_stack([oof_lgb, oof_cb, oof_xgb])
    res = minimize(
        lambda w: -roc_auc_score(y, oof_stack @ w),
        x0=[1 / 3, 1 / 3, 1 / 3],
        bounds=[(0, 1)] * 3,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    weights = res.x
    oof_blend = oof_stack @ weights
    auc_blend = roc_auc_score(y, oof_blend)

    print("\n==================================================")
    print(f"LightGBM 5-Fold CV ROC-AUC:     {auc_lgb:.5f}")
    print(f"CatBoost 5-Fold CV ROC-AUC:     {auc_cb:.5f}")
    print(f"XGBoost  5-Fold CV ROC-AUC:     {auc_xgb:.5f}")
    print(f"Веса ансамбля (LGB / CB / XGB): {weights[0]:.2f} / {weights[1]:.2f} / {weights[2]:.2f}")
    print(f"FINAL ENSEMBLE CV ROC-AUC:      {auc_blend:.5f}")
    print("==================================================")

    # Сохраняем финальный сабмит для Kaggle
    test_stack = np.column_stack([test_lgb, test_cb, test_xgb])
    final_preds = test_stack @ weights
    pd.DataFrame({"id": test["id"], "attrition": final_preds}).to_csv(
        "data/sub_04_final_ensemble.csv", index=False
    )
    print("Финальный сабмит сохранен: data/sub_04_final_ensemble.csv")

    # Сохраняем модель CatBoost для продакшн API
    last_cb_model.save_model("models/catboost_attrition.cbm")
    print("Модель для API сохранена: models/catboost_attrition.cbm")

    # Строим и сохраняем график SHAP для README.md
    print("3. Генерируем график интерпретации SHAP...")
    sample_X = X_cb.sample(5000, random_state=42)
    explainer = shap.TreeExplainer(last_cb_model)
    shap_values = explainer.shap_values(sample_X)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, sample_X, show=False, max_display=12)
    plt.title("SHAP Feature Importance: Драйверы оттока сотрудников", fontsize=12)
    plt.tight_layout()
    plt.savefig("docs/shap_summary.png", dpi=150)
    plt.close()
    print("График сохранен: docs/shap_summary.png")

if __name__ == "__main__":
    main()
