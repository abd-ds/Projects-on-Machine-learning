"""Tune and compare classical ML models on a regression or classification task.

Usage:
    python scripts/compare_models.py regression
    python scripts/compare_models.py classification --trials 20
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import pandas as pd
import shap
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

SEED = 42
SCORING = {"regression": "neg_root_mean_squared_error", "classification": "roc_auc"}


def load_data(task):
    if task == "regression":
        return load_diabetes(return_X_y=True, as_frame=True, scaled=False)
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    return X, 1 - y  # make malignant the positive class


def build_model(name, task, params=None):
    params = params or {}
    regression = task == "regression"
    if name == "Dummy":
        return DummyRegressor() if regression else DummyClassifier(strategy="prior")
    if name == "Linear":
        model = LinearRegression() if regression else LogisticRegression(max_iter=5000)
        return make_pipeline(StandardScaler(), model)
    if name == "KNN":
        cls = KNeighborsRegressor if regression else KNeighborsClassifier
        return make_pipeline(StandardScaler(), cls(**params))
    if name == "Random Forest":
        cls = RandomForestRegressor if regression else RandomForestClassifier
        return cls(random_state=SEED, n_jobs=-1, **params)
    if name == "XGBoost":
        cls = XGBRegressor if regression else XGBClassifier
        return cls(random_state=SEED, n_jobs=-1, **params)
    if name == "CatBoost":
        cls = CatBoostRegressor if regression else CatBoostClassifier
        return cls(random_seed=SEED, verbose=False, allow_writing_files=False, **params)
    raise ValueError(f"Unknown model: {name}")


def suggest_params(name, trial):
    if name == "KNN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 40),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }
    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
        }
    boosting = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
    }
    if name == "XGBoost":
        return boosting | {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    return boosting | {"depth": trial.suggest_int("depth", 2, 6)}


def tune(name, task, X, y, trials):
    """Search with 5-fold CV on the training data only."""

    def objective(trial):
        model = build_model(name, task, suggest_params(name, trial))
        return cross_val_score(model, X, y, cv=5, scoring=SCORING[task]).mean()

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials)
    return study.best_params


def evaluate(model, task, X, y):
    predictions = model.predict(X)
    if task == "regression":
        return {
            "RMSE": root_mean_squared_error(y, predictions),
            "MAE": mean_absolute_error(y, predictions),
            "R2": r2_score(y, predictions),
        }
    return {
        "Accuracy": accuracy_score(y, predictions),
        "F1": f1_score(y, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y, model.predict_proba(X)[:, 1]),
    }


def save_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def run(task, trials, output_dir):
    X, y = load_data(task)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y if task == "classification" else None
    )

    rows, models = [], {}
    for name in ["Dummy", "Linear", "KNN", "Random Forest", "XGBoost", "CatBoost"]:
        tuned = name not in ("Dummy", "Linear")
        params = tune(name, task, X_train, y_train, trials) if tuned else {}
        model = build_model(name, task, params)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring=SCORING[task]).mean()
        models[name] = model.fit(X_train, y_train)
        # abs() turns scikit-learn's negated RMSE back into RMSE.
        rows.append({"Model": name, "CV score": abs(cv)} | evaluate(model, task, X_test, y_test))
        print(f"{name}: {params}")

    results = pd.DataFrame(rows).set_index("Model").round(3)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / f"{task}_results.csv")
    print(results)

    # Explain XGBoost: SHAP has a fast exact explainer for tree models.
    explanation = shap.TreeExplainer(models["XGBoost"])(X_test)
    shap.plots.beeswarm(explanation, max_display=10, show=False)
    save_figure(output_dir / f"{task}_shap.png")

    if task == "classification":
        best = results["CV score"].idxmax()
        ConfusionMatrixDisplay.from_estimator(
            models[best], X_test, y_test, display_labels=["benign", "malignant"], cmap="Blues"
        )
        plt.title(best)
        save_figure(output_dir / "classification_confusion_matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=list(SCORING))
    parser.add_argument("--trials", type=int, default=15, help="Optuna trials per model")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run(args.task, args.trials, args.output_dir)
