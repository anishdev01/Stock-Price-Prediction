# ============================================================
# TASK 4: PREDICTOR
# Runs the full prediction pipeline:
#   fetch → features → split → train → predict
# Returns everything needed by the frontend.
# ============================================================

import numpy as np
import pandas as pd
from datetime import date

from src.data_fetcher import fetch_stock_data
from src.features     import add_indicators, build_supervised_dataset, time_split
from src.trainer      import train_all_models, preprocess


def run_full_pipeline(
    ticker:          str,
    prediction_date: str   = None,
    lookback_days:   int   = 365,
    test_fraction:   float = 0.2,
    prediction_days: int   = 1,
) -> dict:
    """
    One call to do everything:
      1. Download stock data
      2. Add technical indicators
      3. Split into train / test
      4. Scale features
      5. Train all ML models
      6. Evaluate + predict next price

    Args:
        ticker          : e.g. "RELIANCE.NS"
        prediction_date : "YYYY-MM-DD" (defaults to today)
        lookback_days   : days of history to use
        test_fraction   : fraction of data for testing (0.2 = 20%)
        prediction_days : how many days ahead to predict (1 = tomorrow)

    Returns a dict with keys:
        df              → full DataFrame with indicators
        performance     → model metrics (RMSE, MAE, R²)
        test_predictions → each model's predictions on the test set
        next_prediction  → each model's prediction for the NEXT day
        ensemble         → average of all model predictions
        current_price    → latest known closing price
        train_size / test_size → data counts
        feature_names    → list of feature columns used
    """
    if prediction_date is None:
        prediction_date = str(date.today())

    # ── Step 1: Fetch raw data ─────────────────────────────────
    df_raw = fetch_stock_data(ticker, prediction_date, lookback_days)

    # ── Step 2: Add technical indicators ──────────────────────
    df = add_indicators(df_raw)

    # ── Step 3: Chronological train / test split ───────────────
    train_df, test_df = time_split(df, test_fraction)

    target_col = "adj_close" if "adj_close" in df.columns else "close"
    current_price = float(df[target_col].iloc[-1])

    # Build supervised datasets (X features, y target)
    X_train_df, y_train = build_supervised_dataset(train_df, target_col, prediction_days)
    X_test_df,  y_test  = build_supervised_dataset(test_df,  target_col, prediction_days)

    # Align columns (both must have same features)
    common_cols   = sorted(set(X_train_df.columns) & set(X_test_df.columns))
    X_train_df    = X_train_df[common_cols]
    X_test_df     = X_test_df[common_cols]

    # ── Step 4: Scale / impute ─────────────────────────────────
    X_train, X_test, imputer, scaler = preprocess(X_train_df, X_test_df)

    # ── Step 5: Train all models ───────────────────────────────
    performance, trained_models, test_preds = train_all_models(
        X_train, y_train.values, X_test, y_test.values
    )

    # ── Step 6: Predict next price using the last known row ────
    last_row   = X_test_df.iloc[[-1]]             # last row of test features
    last_row_s = scaler.transform(imputer.transform(last_row))  # scale it

    next_prediction = {}
    for name, model in trained_models.items():
        try:
            next_prediction[name] = round(float(model.predict(last_row_s)[0]), 2)
        except Exception:
            next_prediction[name] = None

    valid_preds = [v for v in next_prediction.values() if v is not None]
    ensemble    = round(float(np.mean(valid_preds)), 2) if valid_preds else None

    return {
        "df":               df.where(pd.notnull(df), None),  # NaN → None for JSON
        "performance":      performance,
        "test_predictions": test_preds,
        "y_test":           y_test.tolist(),
        "next_prediction":  next_prediction,
        "ensemble":         ensemble,
        "current_price":    current_price,
        "train_size":       len(X_train),
        "test_size":        len(X_test),
        "feature_names":    common_cols,
        "target_col":       target_col,
        "test_start_idx":   len(train_df),
    }
