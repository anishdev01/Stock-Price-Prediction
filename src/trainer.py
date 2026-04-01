# ============================================================
# TASK 3: MODEL TRAINER
# Trains multiple machine learning models on stock data
# and evaluates them with standard regression metrics.
# ============================================================

import numpy as np
import pandas as pd
from sklearn.linear_model   import LinearRegression, Ridge
from sklearn.ensemble       import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree           import DecisionTreeRegressor
from sklearn.preprocessing  import StandardScaler
from sklearn.impute         import SimpleImputer
from sklearn.metrics        import mean_squared_error, mean_absolute_error, r2_score


# ── Model definitions ──────────────────────────────────────────────────────
# Kept intentionally small so they train fast on Vercel serverless.
MODELS = {
    "Linear Regression":   LinearRegression(),
    "Ridge":               Ridge(alpha=10.0),
    "Decision Tree":       DecisionTreeRegressor(max_depth=8, random_state=42),
    "Random Forest":       RandomForestRegressor(n_estimators=80, max_depth=10,
                                                  n_jobs=-1, random_state=42),
    "Gradient Boosting":   GradientBoostingRegressor(n_estimators=80, max_depth=4,
                                                      learning_rate=0.1, random_state=42),
}


def train_all_models(X_train: np.ndarray, y_train: np.ndarray,
                     X_test:  np.ndarray, y_test:  np.ndarray):
    """
    Trains every model in MODELS and evaluates on the test set.

    Args:
        X_train, y_train : Training features + target
        X_test,  y_test  : Test features + target

    Returns:
        performance  : pd.DataFrame  — RMSE, MAE, R² for each model
        trained      : dict           — fitted model objects
        predictions  : dict           — test-set predictions per model
    """
    performance_rows = []
    trained          = {}
    test_predictions = {}

    for name, model in MODELS.items():
        # Fit
        model.fit(X_train, y_train)

        # Predict on test set
        y_pred = model.predict(X_test)

        # Metrics
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae  = float(mean_absolute_error(y_test, y_pred))
        r2   = float(r2_score(y_test, y_pred))

        performance_rows.append({"Model": name, "RMSE": rmse, "MAE": mae, "R²": r2})
        trained[name]          = model
        test_predictions[name] = y_pred.tolist()

    performance = (
        pd.DataFrame(performance_rows)
        .set_index("Model")
        .sort_values("RMSE")   # best model first (lowest error)
    )
    return performance, trained, test_predictions


def preprocess(X_train_df: pd.DataFrame, X_test_df: pd.DataFrame):
    """
    Fills missing values (median) and scales features to zero mean / unit variance.
    Fitted only on training data — applied to both train & test.

    Returns:
        X_train_arr, X_test_arr  : numpy arrays ready for sklearn
        scaler                   : fitted StandardScaler (used in prediction)
    """
    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()

    X_train_filled = imputer.fit_transform(X_train_df)
    X_test_filled  = imputer.transform(X_test_df)

    X_train_scaled = scaler.fit_transform(X_train_filled)
    X_test_scaled  = scaler.transform(X_test_filled)

    return X_train_scaled, X_test_scaled, imputer, scaler
