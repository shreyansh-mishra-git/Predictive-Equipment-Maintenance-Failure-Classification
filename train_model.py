from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from utils.preprocessing import generate_dataset, SENSOR_COLUMNS, FAULT_LABELS, DATA_PATH, MODEL_PATH

RANDOM_STATE = 42

def _make_models():
    return {
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=3.0, gamma="scale", probability=True,
                               class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
            n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=2, random_state=RANDOM_STATE
        )
    }

def _tune_gradient_boosting(X_train, y_train, X_valid, y_valid, n_trials=20):
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 60, 180),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 1, 4),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "random_state": RANDOM_STATE
            }
            model = GradientBoostingClassifier(**params)
            model.fit(X_train, y_train)
            pred = model.predict(X_valid)
            return f1_score(y_valid, pred, average="macro")

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        return study.best_params, study.best_value
    except ImportError:
        # Keeps the project usable if Optuna has not been installed yet.
        return {
            "n_estimators": 120, "learning_rate": 0.08, "max_depth": 2,
            "min_samples_split": 2, "min_samples_leaf": 1, "subsample": 1.0
        }, None

def load_or_train_models(force_retrain=False):
    data = generate_dataset()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA_PATH, index=False)

    X = data[SENSOR_COLUMNS]
    y = data["fault_code"]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train_full
    )

    best_params, best_validation_f1 = _tune_gradient_boosting(X_train, y_train, X_valid, y_valid)
    models = _make_models()
    models["Gradient Boosting"] = GradientBoostingClassifier(
        **best_params, random_state=RANDOM_STATE
    )

    metrics, confusion_matrices = {}, {}
    for name, model in models.items():
        model.fit(X_train_full, y_train_full)
        predictions = model.predict(X_test)
        metrics[name] = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision (macro)": precision_score(y_test, predictions, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, predictions, average="macro", zero_division=0),
            "F1-score (macro)": f1_score(y_test, predictions, average="macro", zero_division=0)
        }
        confusion_matrices[name] = confusion_matrix(y_test, predictions, labels=[0, 1, 2, 3])

    best_name = max(metrics, key=lambda name: metrics[name]["F1-score (macro)"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "best_model_name": best_name}, MODEL_PATH)

    return {
        "data": data,
        "models": models,
        "metrics": metrics,
        "confusion_matrices": confusion_matrices,
        "best_model_name": best_name,
        "best_params": best_params,
        "best_validation_f1": best_validation_f1
    }

if __name__ == "__main__":
    result = load_or_train_models()
    print("Training complete.")
    print("Selected model:", result["best_model_name"])
    print(pd.DataFrame(result["metrics"]).T.round(4))
