# ============================================================
# TASK 5: CHART BUILDER
# Creates interactive Plotly charts and returns them as JSON
# so the frontend (HTML/JS) can render them with Plotly.js
# ============================================================

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def chart_price_and_indicators(df: pd.DataFrame, stock_name: str) -> str:
    """
    3-panel chart:
      Panel 1 → Price line + SMA lines + Bollinger Bands
      Panel 2 → Volume bars
      Panel 3 → RSI line with 30/70 reference lines
    Returns: Plotly chart as JSON string
    """
    price_col = "adj_close" if "adj_close" in df.columns else "close"
    work = df.copy()

    # Compute missing columns on the fly
    if "sma_20" not in work.columns:
        work["sma_20"] = work[price_col].rolling(20, min_periods=1).mean()
    if "sma_50" not in work.columns:
        work["sma_50"] = work[price_col].rolling(50, min_periods=1).mean()
    if "bb_upper" not in work.columns:
        mid = work[price_col].rolling(20, min_periods=1).mean()
        std = work[price_col].rolling(20, min_periods=1).std()
        work["bb_upper"] = mid + 2 * std
        work["bb_lower"] = mid - 2 * std
    if "rsi" not in work.columns:
        delta = work[price_col].diff()
        gain  = delta.clip(lower=0).rolling(14, min_periods=1).mean()
        loss  = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
        rs    = gain / loss.replace(0, np.nan)
        work["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.03,
        subplot_titles=("Price + Moving Averages + Bollinger Bands", "Volume", "RSI (14)")
    )

    dates = work["date"]

    # Price & averages
    fig.add_trace(go.Scatter(x=dates, y=work[price_col], name="Price",   line=dict(color="#2563eb")),         row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=work["sma_20"],  name="SMA 20",  line=dict(color="#f59e0b")),         row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=work["sma_50"],  name="SMA 50",  line=dict(color="#10b981")),         row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=work["bb_upper"],name="BB Upper",line=dict(color="#6b7280", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=work["bb_lower"],name="BB Lower",line=dict(color="#6b7280", dash="dash"),
                             fill="tonexty", fillcolor="rgba(107,114,128,0.08)"), row=1, col=1)

    # Volume
    if "volume" in work.columns:
        fig.add_trace(go.Bar(x=dates, y=work["volume"], name="Volume", marker_color="rgba(37,99,235,0.35)"), row=2, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=dates, y=work["rsi"], name="RSI", line=dict(color="#7c3aed")), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red",   row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)

    fig.update_layout(title=f"{stock_name} — Price & Indicators", height=820, hovermode="x unified")
    return fig.to_json()


def chart_model_performance(performance_df: pd.DataFrame) -> str:
    """
    Bar chart comparing RMSE, MAE, R² across all trained models.
    Returns: Plotly chart as JSON string
    """
    models = performance_df.index.tolist()
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("RMSE ↓ Lower is better", "MAE ↓ Lower is better", "R² ↑ Higher is better"),
        horizontal_spacing=0.1
    )
    fig.add_trace(go.Bar(x=models, y=performance_df["RMSE"], name="RMSE", marker_color="#ef4444",
                         text=performance_df["RMSE"].round(2), textposition="auto"), row=1, col=1)
    fig.add_trace(go.Bar(x=models, y=performance_df["MAE"],  name="MAE",  marker_color="#3b82f6",
                         text=performance_df["MAE"].round(2),  textposition="auto"), row=1, col=2)
    fig.add_trace(go.Bar(x=models, y=performance_df["R²"],   name="R²",   marker_color="#22c55e",
                         text=performance_df["R²"].round(3),   textposition="auto"), row=1, col=3)
    fig.update_layout(title="Model Performance Comparison", height=420,
                      showlegend=False, xaxis_tickangle=-30, xaxis2_tickangle=-30, xaxis3_tickangle=-30)
    return fig.to_json()


def chart_predictions_overlay(df: pd.DataFrame, test_predictions: dict,
                               test_start_idx: int, stock_name: str) -> str:
    """
    Shows actual price vs each model's predictions on the test window.
    Returns: Plotly chart as JSON string
    """
    price_col = "adj_close" if "adj_close" in df.columns else "close"
    dates     = df["date"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=df[price_col], name="Actual Price", line=dict(color="black", width=2)))

    colors = px.colors.qualitative.Set2
    test_dates = dates.iloc[test_start_idx: test_start_idx + max(len(v) for v in test_predictions.values())]

    for i, (model_name, preds) in enumerate(test_predictions.items()):
        if preds:
            fig.add_trace(go.Scatter(
                x=test_dates[:len(preds)], y=preds,
                name=f"{model_name} (predicted)",
                line=dict(color=colors[i % len(colors)], dash="dash")
            ))

    fig.update_layout(title=f"{stock_name} — Test Predictions vs Actual",
                      height=500, hovermode="x unified", xaxis_title="Date", yaxis_title="Price (₹)")
    return fig.to_json()


def chart_next_price_predictions(next_prediction: dict, current_price: float) -> str:
    """
    Horizontal bar chart showing each model's next-day prediction
    vs the current price.
    Returns: Plotly chart as JSON string
    """
    models = list(next_prediction.keys())
    values = [next_prediction[m] for m in models]
    colors = ["#22c55e" if v and v > current_price else "#ef4444" for v in values]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=models, x=values, orientation="h",
        marker_color=colors,
        text=[f"₹{v:.2f}" if v else "N/A" for v in values],
        textposition="auto", name="Prediction"
    ))
    fig.add_vline(x=current_price, line_dash="dash", line_color="#f59e0b",
                  annotation_text=f"Current ₹{current_price:.2f}", annotation_position="top right")
    fig.update_layout(title="Next-Day Price Predictions by Model",
                      height=380, xaxis_title="Predicted Price (₹)")
    return fig.to_json()
