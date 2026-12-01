"""Stage 4 - Optuna Bayesian search over 6 regressors, 5-fold CV, MLflow tracking,
multi-criteria champion selection.
"""
from __future__ import annotations

import io
import json
import time

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.common import (CHAMPION_PATH, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR,
                        build_pipeline, load_params)
from src.selection import select_champion

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------------------------------- search spaces
def suggest(name: str, trial) -> dict:
    if name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if name == "KNN":
        return {"n_neighbors": trial.suggest_int("n_neighbors", 3, 60),
                "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
                "p": trial.suggest_int("p", 1, 2)}
    if name == "DecisionTree":
        return {"max_depth": trial.suggest_int("max_depth", 2, 12),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 60),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 30)}
    if name == "SVR":
        return {"C": trial.suggest_float("C", 0.1, 100.0, log=True),
                "epsilon": trial.suggest_float("epsilon", 0.01, 2.0, log=True),
                "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"])}
    if name == "RandomForest":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
    if name == "GradientBoosting":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30)}
    raise KeyError(name)


def make_estimator(name: str, hp: dict, seed: int):
    if name == "Ridge":
        return Ridge(random_state=seed, **hp)
    if name == "KNN":
        return KNeighborsRegressor(**hp)
    if name == "DecisionTree":
        return DecisionTreeRegressor(random_state=seed, **hp)
    if name == "SVR":
        return SVR(**hp)
    if name == "RandomForest":
        return RandomForestRegressor(random_state=seed, n_jobs=1, **hp)
    if name == "GradientBoosting":
        return GradientBoostingRegressor(random_state=seed, **hp)
    raise KeyError(name)


# --------------------------------------------------------------------------- helpers
def cv_scores(pipe, X, y, cv, n_jobs) -> dict:
    res = cross_validate(pipe, X, y, cv=cv, n_jobs=n_jobs, return_train_score=True,
                         scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"})
    out = {"val_rmse": float(-res["test_rmse"].mean()), "train_rmse": float(-res["train_rmse"].mean()),
           "val_r2": float(res["test_r2"].mean()), "train_r2": float(res["train_r2"].mean())}
    out["r2_gap"] = out["train_r2"] - out["val_r2"]
    return out


def model_size_mb(pipe) -> float:
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    return buf.getbuffer().nbytes / (1024 * 1024)


def latency_ms(pipe, X_row: pd.DataFrame, repeats: int = 50) -> float:
    pipe.predict(X_row)                                    # warm-up
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        pipe.predict(X_row)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- main
def main(params_path=None):
    params = load_params(params_path)
    t = params["training"]
    seed = t["random_state"]

    X = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    y = pd.read_csv(PROCESSED_DIR / "y_train.csv")["target"]
    cv = KFold(n_splits=t["cv_folds"], shuffle=True, random_state=seed)

    mlflow.set_tracking_uri(t["mlflow_tracking_uri"])
    mlflow.set_experiment(t["mlflow_experiment"])
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    results = []
    with mlflow.start_run(run_name="model_building"):
        for name, n_trials in t["n_trials"].items():
            print(f"[model_building] {name}: {n_trials} Optuna trials ...")

            def objective(trial, name=name):
                hp = suggest(name, trial)
                pipe = build_pipeline(make_estimator(name, hp, seed), params)
                s = cv_scores(pipe, X, y, cv, t["n_jobs"])
                for k, v in s.items():
                    trial.set_user_attr(k, v)
                objective_value = s["val_rmse"] + t["overfit_penalty"] * max(0.0, s["val_rmse"] - s["train_rmse"])
                with mlflow.start_run(run_name=f"{name}_trial_{trial.number}", nested=True):
                    mlflow.set_tag("model", name)
                    mlflow.log_params(hp)
                    mlflow.log_metrics({**s, "objective": objective_value})
                return objective_value

            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(objective, n_trials=n_trials)
            best = study.best_trial
            hp, cvm = best.params, best.user_attrs

            # refit best config on the full training split, then measure cost metrics
            pipe = build_pipeline(make_estimator(name, hp, seed), params)
            t0 = time.perf_counter()
            pipe.fit(X, y)
            fit_s = time.perf_counter() - t0
            joblib.dump(pipe, MODELS_DIR / f"{name}.pkl")

            rec = {"model": name, "best_params": hp,
                   "val_rmse": cvm["val_rmse"], "train_rmse": cvm["train_rmse"],
                   "val_r2": cvm["val_r2"], "train_r2": cvm["train_r2"], "r2_gap": cvm["r2_gap"],
                   "train_time_s": fit_s, "latency_ms": latency_ms(pipe, X.iloc[[0]]),
                   "size_mb": model_size_mb(pipe)}
            results.append(rec)
            with mlflow.start_run(run_name=f"{name}_best", nested=True):
                mlflow.set_tag("model", name)
                mlflow.log_params(hp)
                mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, float)})
            print(f"    val_RMSE={rec['val_rmse']:.3f}  val_R2={rec['val_r2']:.3f}  gap={rec['r2_gap']:.3f}")

        selection = select_champion(results, params["selection"])
        champion = selection["champion"]
        joblib.dump(joblib.load(MODELS_DIR / f"{champion}.pkl"), CHAMPION_PATH)

        with open(REPORTS_DIR / "model_selection.json", "w", encoding="utf-8") as f:
            json.dump(selection, f, indent=2)

        cmp_df = pd.DataFrame(results).drop(columns=["best_params"]).round(4)
        cmp_df["champion"] = cmp_df["model"].eq(champion)
        cmp_df = cmp_df.sort_values("val_rmse").reset_index(drop=True)
        cmp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
        with open(REPORTS_DIR / "model_comparison.md", "w", encoding="utf-8") as f:
            f.write(f"### Model comparison (champion: **{champion}**)\n\n{markdown_table(cmp_df)}\n")

        mlflow.set_tag("champion", champion)
        mlflow.log_metrics({"champion_val_rmse": selection["champion_metrics"]["val_rmse"],
                            "champion_val_r2": selection["champion_metrics"]["val_r2"]})
        mlflow.log_artifact(str(REPORTS_DIR / "model_selection.json"))

    print(f"[model_building] Champion: {champion}  (fallback_used={selection['fallback_used']})")


if __name__ == "__main__":
    main()
