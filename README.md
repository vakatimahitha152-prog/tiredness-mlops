# 🧠 Mental Tiredness Score - End-to-End MLOps Pipeline

A reproducible MLOps system that predicts a continuous **mental tiredness score** (0-100) from 17 work-day,
sleep, environment and lifestyle features. It covers the full lifecycle: **data versioning (DVC), multi-model
Bayesian hyper-parameter search (Optuna), experiment tracking (MLflow), multi-criteria champion selection,
test-set quarantine, CI/CD quality gates, Docker serving (Streamlit), drift monitoring and automated retraining.**

> Adapted from the Iris classification MLOps reference project. Because this target is continuous, the
> classification pieces were swapped for regression equivalents (RMSE / MAE / R², Ridge instead of GaussianNB,
> SVR instead of SVC, target-decile stratified split, KS + chi-square drift tests).

## Architecture

```
data/raw/train.csv
   └─ data_ingestion ─► data/ingested/data.csv
        └─ data_preprocessing (dedupe + decile-stratified split) ─► data/processed/train.csv, test.csv
             └─ feature_engineering (X/y split, test quarantined, feature_schema.json)
                  └─ model_building  (Optuna × 6 models, 5-fold CV, MLflow, champion selection) ─► models/model.pkl
                       └─ model_evaluation (one-time test-set scoring) ─► reports/metrics.json

CI (main.yaml):  dvc repro → pytest → quality gate → docker build → smoke test → push
Serving:         app.py (Streamlit) → data/monitoring/inference_logs.csv → src/monitor_drift.py
CT (weekly):     drift check → GitHub issue + webhook → dvc repro --force → quality gate → commit
```

## Models in the competition
Ridge · KNN · Decision Tree · SVR · Random Forest · Gradient Boosting (all wrapped in one sklearn `Pipeline`
with median/mode imputation, `StandardScaler` and one-hot encoding fitted **inside** CV folds → no leakage).

**Champion selection (`params.yaml → selection`)**
1. Hard overfitting filter: `train R² − CV R² < 0.10`
2. Finalists = models within 1 % of the best validation RMSE
3. Lowest `0.4·Size + 0.3·TrainTime + 0.3·Latency` (min-max normalised) wins

## Quickstart
```bash
python -m venv myenv && source myenv/bin/activate        # Windows: myenv\Scripts\activate
pip install -r requirements-dvc.txt

git init && dvc init                                      # first time only
dvc repro                                                 # runs all 5 stages (SVR/GB make it take a few minutes)
dvc metrics show
pytest tests/ -v
python src/quality_gate.py
mlflow ui --backend-store-uri sqlite:///mlflow.db         # browse every Optuna trial
```

**Set the quality gate after your first real run:** open `reports/metrics.json`, then set
`quality_gate.min_test_r2` in `params.yaml` to roughly 0.05 below the `test_r2` you got.

## Drift monitoring
```bash
python src/monitor_drift.py --generate-sample-data   # healthy traffic  → no drift
python src/monitor_drift.py --simulate-drift         # shifted traffic  → alert + reports/drift_alert.md
```
Numeric features use a two-sample **KS test**, categorical features a **chi-square test**, against
`data/processed/train.csv`. Dataset drift = more than 50 % of columns drifted (`monitoring.drift_threshold`).

## App & Docker
```bash
streamlit run app.py                                      # http://localhost:8501
docker build -t tiredness-mlops-app:latest .
docker run -d -p 8501:8501 --name tiredness-app tiredness-mlops-app:latest
```
The image ships only the champion model, the baseline data and the reports (see `.dockerignore`), so run
`dvc repro` **before** `docker build`.

## GitHub setup
| What | Where |
|---|---|
| Docker Hub push | secrets `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` |
| Slack/Discord alert | secret `ALERT_WEBHOOK_URL` (optional) |
| Auto-commit on retrain | Settings → Actions → Workflow permissions → *Read and write* |

Notes: the raw CSV is committed in Git so CI can reproduce the pipeline without a DVC remote. Model binaries
are DVC outputs; to share them between machines add a remote (`dvc remote add -d s3remote s3://bucket/dvcstore`,
`dvc push`). The scheduled workflow currently uses *sample* traffic - swap in a download of your real
`inference_logs.csv` (see the TODO in the workflow) for true production monitoring.

## Project layout
```
.github/workflows/  main.yaml, scheduled_drift_retrain.yaml
data/               raw/train.csv (+ generated ingested/, processed/, monitoring/)
src/                common, data_ingestion, data_preprocessing, feature_engineering,
                    selection, model_building, model_evaluation, quality_gate, monitor_drift
tests/              test_data.py, test_model.py, test_monitoring.py   (22 tests)
app.py  Dockerfile  dvc.yaml  params.yaml  requirements.txt  requirements-dvc.txt
```
