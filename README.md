# Employee Attrition Prediction ML Service

End-to-end решение задачи прогнозирования оттока сотрудников на базе данных соревнования [Kaggle Playground Series: Predicting Employee Attrition](https://kaggle.com) (~1 млн записей), упакованное в REST API микросервис на **FastAPI** и **Docker**.

---

## Бизнес-задача и ценность
Увольнение ключевого специалиста обходится компании в 3–6 месячных окладов (поиск, онбординг, потеря производительности команды). 
Разработанный сервис оценивает вероятность ухода сотрудника на основе 27 HR- и поведенческих метрик, сегментирует сотрудников по уровням риска (`LOW`, `MEDIUM`, `HIGH`) и формирует адресные рекомендации для HR-менеджеров по удержанию персонала.

---

## Ключевые инсайты из EDA
В ходе разведочного анализа (`notebooks/01_eda.ipynb`) на 700 000 записях выявлены главные факторы оттока:
* **Формат работы (`work_mode`):** сотрудники в офисе (`Onsite`) увольняются более чем в 2 раза чаще (~24%), чем на удаленке (`Remote`, ~11%).
* **Выгорание и переработки:** `burnout_score` (+0.38) и `overtime_hours_per_week` (+0.24) имеют самую сильную положительную корреляцию с увольнением.
* **Факторы удержания:** высокий уровень вовлеченности (`engagement_score`, -0.38) и поддержка руководителя (`manager_support_score`, -0.29) критически снижают риск ухода.
* **Стабильность данных:** `Adversarial Validation` между `train` и `test` показал `ROC-AUC = 0.5075`, что подтверждает однородность распределений и надежность локальной кросс-валидации.

---

## Эксперименты и валидация
Для оценки качества использовалась стратифицированная 5-фолдовая кросс-валидация (`StratifiedKFold`, метрика **ROC-AUC**):

| Итерация | Модель / Подход | 5-Fold CV ROC-AUC | Прирост к Baseline |
| :--- | :--- | :---: | :---: |
| 1. Baseline | CatBoost (default, 5 folds) | `0.83570` | — |
| 2. Feature Selection | Forward Selection (доменные признаки, z-score, PCA) | `0.83559` | `-0.00011` *(отклонено)* |
| 3. Single Models | XGBoost / LightGBM / CatBoost (tuned) | `0.83579` | `+0.00009` |
| **4. Final Ensemble** | **Blending (`0.33*LGB + 0.33*CB + 0.33*XGB`)** | **`0.83613`** | **`+0.00043`** |

> **Вывод по отбору признаков:** проверка гипотез через *Forward Feature Selection* показала, что на синтетическом распределении в 700k строк чистые 27 признаков превосходят искусственные комбинации, а главный прирост качества достигается за счет ансамблирования трех различных семейств бустинга.
* **Результат на Kaggle Leaderboard:** Public Score **`0.83735`** (подтверждение отсутствия переобучения и устойчивости ансамбля).

---

## Интерпретация модели (SHAP)
Анализ вклада признаков подтверждает бизнес-логику задачи:

![SHAP Summary](docs/shap_summary.png)

---

## Структура проекта
```text
employee-attrition-ml-service/
├── app/
│   └── main.py              # REST API сервис на FastAPI + Pydantic валидация
├── docs/
│   └── shap_summary.png     # График важности признаков SHAP
├── notebooks/
│   └── 01_eda.ipynb         # Разведочный анализ данных, проверки аномалий и baseline
├── src/
│   ├── __init__.py
│   ├── features.py          # Модуль подготовки признаков (единый для train и inference)
│   └── train.py             # Обучение 5-fold ансамбля (LGB + CB + XGB) и генерация SHAP
├── Dockerfile               # Контейнеризация сервиса
├── requirements.txt         # Зафиксированные зависимости (Python 3.12)
└── README.md
```

---

## Быстрый запуск

### 1. Локальный запуск API
```bash
git clone https://github.com/uulidin/employee-attrition-ml-service.git
cd employee-attrition-ml-service

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Запуск веб-сервиса (после запуска откройте в браузере localhost на порту 8000 по пути /docs)
uvicorn app.main:app --reload
```

### 2. Запуск через Docker
```bash
docker build -t attrition-api .
docker run -p 8000:8000 attrition-api
```
