import pandas as pd
import numpy as np
import time
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix
)

# ================= MODELS =================

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    LogisticRegression
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)

from xgboost import XGBClassifier, XGBRegressor

from skopt import BayesSearchCV
from skopt.space import Real, Integer

# 🔥 Multi Output Support
from sklearn.multioutput import MultiOutputRegressor, MultiOutputClassifier


# ==========================================================
# SUCCESSIVE HALVING
# ==========================================================

def successive_halving(models, X_train, y_train, X_val, y_val, problem_type):

    print("\n🚀 Stage 1: Quick Evaluation (Successive Halving)")
    scores = []

    for name, model in models.items():

        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        if problem_type == "Classification":

            if len(y_val.shape) > 1:
                score = np.mean([
                    accuracy_score(y_val.iloc[:, i], preds[:, i])
                    for i in range(y_val.shape[1])
                ])
            else:
                score = accuracy_score(y_val, preds)

        else:

            if len(y_val.shape) > 1:
                score = np.mean([
                    np.sqrt(mean_squared_error(y_val.iloc[:, i], preds[:, i]))
                    for i in range(y_val.shape[1])
                ])
            else:
                score = np.sqrt(mean_squared_error(y_val, preds))

        scores.append((name, score))
        print(f"{name:<30} Score: {round(score,4)}")

    # Sort
    if problem_type == "Classification":
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
    else:
        scores = sorted(scores, key=lambda x: x[1])

    top_k = max(2, len(scores)//2)
    selected = dict((name, models[name]) for name, _ in scores[:top_k])

    print("\n🏆 Models selected for Bayesian Optimization:")
    for name in selected.keys():
        print("✔", name)

    return selected


# ==========================================================
# MAIN AUTOML FUNCTION
# ==========================================================

def run_basic_automl(csv_path, target, problem_type, cpu_percent=100):

    print("📥 Loading dataset...")
    data = pd.read_csv(csv_path)

    if len(data) > 100000:
        print("Large dataset detected. Sampling 100,000 rows.")
        data = data.sample(100000, random_state=42)

    total_cores = os.cpu_count()
    usable_cores = max(1, int((cpu_percent / 100) * total_cores))

    print(f"\n🖥 Using {usable_cores}/{total_cores} cores")

    # ======================================================
    # HANDLE MULTIPLE TARGETS
    # ======================================================

    if isinstance(target, list):
        X = data.drop(columns=target)
        y = data[target]
    else:
        X = data.drop(columns=[target])
        y = data[target]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.3, random_state=42
    )

    # ======================================================
    # DEFINE MODELS
    # ======================================================

    if problem_type == "Classification":

        base_models = {
            "Logistic Regression": LogisticRegression(max_iter=500, n_jobs=usable_cores),
            "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=usable_cores),
            "Extra Trees": ExtraTreesClassifier(n_estimators=100, n_jobs=usable_cores),
            "Gradient Boosting": GradientBoostingClassifier(),
            "XGBoost": XGBClassifier(tree_method="hist", n_jobs=usable_cores)
        }

        if isinstance(target, list) and len(target) > 1:
            models = {name: MultiOutputClassifier(model)
                      for name, model in base_models.items()}
        else:
            models = base_models

    else:

        base_models = {
            "Linear Regression": LinearRegression(n_jobs=usable_cores),
            "Ridge": Ridge(),
            "Lasso": Lasso(),
            "Random Forest": RandomForestRegressor(n_estimators=100, n_jobs=usable_cores),
            "Extra Trees": ExtraTreesRegressor(n_estimators=100, n_jobs=usable_cores),
            "Gradient Boosting": GradientBoostingRegressor(),
            "XGBoost": XGBRegressor(tree_method="hist", n_jobs=usable_cores)
        }

        if isinstance(target, list) and len(target) > 1:
            models = {name: MultiOutputRegressor(model)
                      for name, model in base_models.items()}
        else:
            models = base_models

    # ======================================================
    # STAGE 1: SUCCESSIVE HALVING
    # ======================================================

    selected_models = successive_halving(
        models, X_train, y_train, X_val, y_val, problem_type
    )

    print("\n🚀 Stage 2: Bayesian Optimization")

    start_time = time.time()
    final_results = []

    for name, base_model in selected_models.items():

        print(f"\n🔍 Optimizing {name}")

        # Parameter space
        if "Forest" in name or "Trees" in name:
            param_space = {
                "n_estimators": Integer(100, 300),
                "max_depth": Integer(3, 20)
            }
        elif "XGBoost" in name:
            param_space = {
                "n_estimators": Integer(100, 300),
                "max_depth": Integer(3, 10),
                "learning_rate": Real(0.01, 0.3)
            }
        elif "Ridge" in name or "Lasso" in name:
            param_space = {
                "alpha": Real(0.001, 10)
            }
        else:
            param_space = {}

        # If multi-output wrapper, optimize inner estimator
        if isinstance(base_model, (MultiOutputRegressor, MultiOutputClassifier)):
            actual_model = base_model.estimator
        else:
            actual_model = base_model

        if param_space:

            search = BayesSearchCV(
                actual_model,
                param_space,
                n_iter=10,
                cv=2,
                n_jobs=usable_cores,
                random_state=42
            )

            search.fit(X_train_full, y_train_full)
            best_estimator = search.best_estimator_
            best_params = search.best_params_

        else:
            actual_model.fit(X_train_full, y_train_full)
            best_estimator = actual_model
            best_params = {}

        # Re-wrap if needed
        if isinstance(base_model, MultiOutputRegressor):
            best_model = MultiOutputRegressor(best_estimator)
            best_model.fit(X_train_full, y_train_full)
        elif isinstance(base_model, MultiOutputClassifier):
            best_model = MultiOutputClassifier(best_estimator)
            best_model.fit(X_train_full, y_train_full)
        else:
            best_model = best_estimator

        preds = best_model.predict(X_test)

        # ================= Scoring =================

        if problem_type == "Classification":

            if len(y_test.shape) > 1:
                score = np.mean([
                    accuracy_score(y_test.iloc[:, i], preds[:, i])
                    for i in range(y_test.shape[1])
                ])
            else:
                score = accuracy_score(y_test, preds)

        else:

            if len(y_test.shape) > 1:
                score = np.mean([
                    np.sqrt(mean_squared_error(y_test.iloc[:, i], preds[:, i]))
                    for i in range(y_test.shape[1])
                ])
            else:
                score = np.sqrt(mean_squared_error(y_test, preds))

        final_results.append((name, score, best_model, best_params))
        print(f"{name} Final Score: {round(score,4)}")

    # ======================================================
    # SELECT BEST MODEL
    # ======================================================

    if problem_type == "Classification":
        final_results = sorted(final_results, key=lambda x: x[1], reverse=True)
    else:
        final_results = sorted(final_results, key=lambda x: x[1])

    best_name, best_score, best_model, best_params = final_results[0]

    print("\n🏆 BEST MODEL:", best_name)
    print("Best Score:", round(best_score,4))

    # Final metrics
    preds = best_model.predict(X_test)

    if problem_type == "Classification":
        conf_matrix = None
        mae = rmse = r2 = None
    else:
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        conf_matrix = None

    total_time = round(time.time() - start_time, 2)
    print("\n⏱ Total Training Time:", total_time, "seconds")

    return (
        (best_name, best_score),
        [(name, score) for name, score, _, _ in final_results],
        conf_matrix,
        None,
        mae,
        rmse,
        r2,
        None,
        None,
        best_params,
        total_time
    )
