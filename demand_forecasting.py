"""
Demand Forecasting — Supply Chain ML
======================================
Predicts product demand using three models:
  1. Moving Average (baseline)
  2. Linear Regression with trend + seasonality features
  3. Random Forest Regressor

Outputs: forecast chart, accuracy metrics, CSV with predictions.

Author: Emmanuel Beristain Guzmán
GitHub: https://github.com/net421
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
import os

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

STYLE = {
    "bg":      "#0F1117",
    "panel":   "#161B27",
    "teal":    "#00D4AA",
    "yellow":  "#FFD93D",
    "red":     "#FF6B6B",
    "purple":  "#A78BFA",
    "gray":    "#4A5A7A",
    "white":   "#E8F0FF",
}


# ─────────────────────────────────────────────
#  1. GENERATE SYNTHETIC DEMAND DATA
# ─────────────────────────────────────────────

def generate_demand(n_months: int = 36, seed: int = 42) -> pd.DataFrame:
    """
    Creates realistic monthly demand with:
    - Upward trend
    - Annual seasonality (peak Q4)
    - Random noise
    - Two demand spikes (promotions)
    """
    rng   = np.random.default_rng(seed)
    dates = pd.date_range(start="2022-01-01", periods=n_months, freq="MS")
    t     = np.arange(n_months)

    trend      = 200 + t * 4.5
    seasonality = 60 * np.sin(2 * np.pi * t / 12 - np.pi / 2)
    noise       = rng.normal(0, 25, n_months)

    demand = trend + seasonality + noise
    # Promotion spikes at month 11 (Nov) and 23 (Nov year 2)
    demand[11] *= 1.35
    demand[23] *= 1.30
    demand = np.clip(demand, 100, None).round(0).astype(int)

    return pd.DataFrame({
        "date":        dates,
        "month":       dates.strftime("%b %Y"),
        "month_num":   dates.month,
        "year":        dates.year,
        "t":           t,
        "demand":      demand,
    })


# ─────────────────────────────────────────────
#  2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds lag, rolling, and calendar features for ML models."""
    df = df.copy()

    # Calendar features
    df["sin_month"] = np.sin(2 * np.pi * df["month_num"] / 12)
    df["cos_month"] = np.cos(2 * np.pi * df["month_num"] / 12)
    df["is_q4"]     = df["month_num"].isin([10, 11, 12]).astype(int)

    # Lag features (previous months)
    df["lag_1"]  = df["demand"].shift(1)
    df["lag_2"]  = df["demand"].shift(2)
    df["lag_12"] = df["demand"].shift(12)  # same month last year

    # Rolling statistics
    df["rolling_3_mean"]  = df["demand"].shift(1).rolling(3).mean()
    df["rolling_6_mean"]  = df["demand"].shift(1).rolling(6).mean()
    df["rolling_3_std"]   = df["demand"].shift(1).rolling(3).std()

    return df.dropna().reset_index(drop=True)


# ─────────────────────────────────────────────
#  3. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

def split_data(df: pd.DataFrame, test_months: int = 6):
    """Last N months as test set, rest as train."""
    train = df.iloc[:-test_months].copy()
    test  = df.iloc[-test_months:].copy()
    return train, test


FEATURES = [
    "t", "sin_month", "cos_month", "is_q4",
    "lag_1", "lag_2", "lag_12",
    "rolling_3_mean", "rolling_6_mean", "rolling_3_std",
]


# ─────────────────────────────────────────────
#  4. MODEL 1 — MOVING AVERAGE (baseline)
# ─────────────────────────────────────────────

def moving_average_forecast(train: pd.DataFrame, test: pd.DataFrame,
                              window: int = 3) -> np.ndarray:
    """Simple rolling mean of last N months as forecast."""
    last_values = list(train["demand"].values[-window:])
    preds = []
    for _ in range(len(test)):
        pred = np.mean(last_values[-window:])
        preds.append(round(pred))
        last_values.append(pred)
    return np.array(preds)


# ─────────────────────────────────────────────
#  5. MODEL 2 — LINEAR REGRESSION
# ─────────────────────────────────────────────

def linear_regression_forecast(train: pd.DataFrame,
                                test: pd.DataFrame) -> np.ndarray:
    """Linear regression with trend + seasonality features."""
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURES])
    X_test  = scaler.transform(test[FEATURES])

    model = LinearRegression()
    model.fit(X_train, train["demand"])
    return model.predict(X_test).round(0)


# ─────────────────────────────────────────────
#  6. MODEL 3 — RANDOM FOREST
# ─────────────────────────────────────────────

def random_forest_forecast(train: pd.DataFrame,
                            test: pd.DataFrame) -> np.ndarray:
    """Random Forest with engineered features."""
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train["demand"])
    preds = model.predict(test[FEATURES]).round(0)

    # Return feature importances for analysis
    importances = pd.Series(
        model.feature_importances_, index=FEATURES
    ).sort_values(ascending=False)

    return preds, importances


# ─────────────────────────────────────────────
#  7. METRICS
# ─────────────────────────────────────────────

def evaluate(actual: np.ndarray, predicted: np.ndarray,
             model_name: str) -> dict:
    """Returns MAE, RMSE, MAPE, R² for a model."""
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    r2   = r2_score(actual, predicted)
    return {
        "Model": model_name,
        "MAE":   round(mae, 1),
        "RMSE":  round(rmse, 1),
        "MAPE":  round(mape, 2),
        "R²":    round(r2, 3),
    }


# ─────────────────────────────────────────────
#  8. CHARTS
# ─────────────────────────────────────────────

def plot_forecast(df_raw: pd.DataFrame, train: pd.DataFrame,
                  test: pd.DataFrame, preds_ma: np.ndarray,
                  preds_lr: np.ndarray, preds_rf: np.ndarray,
                  metrics: list, importances: pd.Series,
                  output_path: str = None):
    """Full forecast dashboard — 3 panels."""

    fig = plt.figure(figsize=(16, 12), facecolor=STYLE["bg"])
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])   # full width — main forecast
    ax2 = fig.add_subplot(gs[1, :])   # full width — zoom test period
    ax3 = fig.add_subplot(gs[2, 0])   # metrics bar chart
    ax4 = fig.add_subplot(gs[2, 1])   # feature importance

    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor(STYLE["panel"])
        ax.tick_params(colors=STYLE["gray"], labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1A2540")
        ax.grid(color="#1A2540", linewidth=0.5)

    test_months = test["month"].values

    # ── Panel 1: Full series + forecast ──────────────────────
    ax1.plot(df_raw["month"], df_raw["demand"],
             color=STYLE["white"], linewidth=1.5,
             label="Actual demand", zorder=3)

    ax1.axvspan(test_months[0], test_months[-1],
                alpha=0.07, color=STYLE["teal"], label="Test period")

    ax1.plot(test_months, preds_ma,
             color=STYLE["gray"],   linewidth=1.5, linestyle="--",
             label="Moving average", zorder=4)
    ax1.plot(test_months, preds_lr,
             color=STYLE["yellow"], linewidth=1.8, linestyle="-.",
             label="Linear regression", zorder=4)
    ax1.plot(test_months, preds_rf,
             color=STYLE["teal"],   linewidth=2.2,
             label="Random forest", zorder=5)

    ax1.set_title("Demand Forecast — All Models",
                  color=STYLE["white"], fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Units", color=STYLE["gray"], fontsize=9)
    ax1.legend(facecolor=STYLE["panel"], edgecolor="#1A2540",
               labelcolor=STYLE["white"], fontsize=8, loc="upper left")

    # Rotate x labels
    ax1.set_xticks(range(len(df_raw)))
    ax1.set_xticklabels(df_raw["month"], rotation=45, ha="right", fontsize=7)

    # ── Panel 2: Test period zoom ─────────────────────────────
    ax2.plot(test_months, test["demand"].values,
             color=STYLE["white"], linewidth=2, marker="o",
             markersize=5, label="Actual", zorder=5)
    ax2.plot(test_months, preds_ma,
             color=STYLE["gray"],   linewidth=1.5, linestyle="--",
             marker="s", markersize=4, label="Moving average")
    ax2.plot(test_months, preds_lr,
             color=STYLE["yellow"], linewidth=1.8, linestyle="-.",
             marker="^", markersize=4, label="Linear regression")
    ax2.plot(test_months, preds_rf,
             color=STYLE["teal"],   linewidth=2, linestyle="-",
             marker="D", markersize=4, label="Random forest")

    # Error bands for RF
    error = np.abs(test["demand"].values - preds_rf)
    ax2.fill_between(test_months,
                     preds_rf - error * 0.5,
                     preds_rf + error * 0.5,
                     alpha=0.12, color=STYLE["teal"])

    ax2.set_title("Zoom — Test Period (Last 6 Months)",
                  color=STYLE["white"], fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylabel("Units", color=STYLE["gray"], fontsize=9)
    ax2.legend(facecolor=STYLE["panel"], edgecolor="#1A2540",
               labelcolor=STYLE["white"], fontsize=8)

    # ── Panel 3: Metrics comparison ───────────────────────────
    models    = [m["Model"] for m in metrics]
    mape_vals = [m["MAPE"]  for m in metrics]
    colors    = [STYLE["gray"], STYLE["yellow"], STYLE["teal"]]

    bars = ax3.barh(models, mape_vals, color=colors, height=0.5)
    for bar, val in zip(bars, mape_vals):
        ax3.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", color=STYLE["white"], fontsize=9)

    ax3.set_title("MAPE — Mean Absolute % Error\n(lower = better)",
                  color=STYLE["white"], fontsize=10, fontweight="bold", pad=8)
    ax3.set_xlabel("MAPE (%)", color=STYLE["gray"], fontsize=8)
    ax3.tick_params(axis="y", labelcolor=STYLE["white"], labelsize=9)
    ax3.invert_yaxis()

    # ── Panel 4: Feature importance (RF) ─────────────────────
    top_features = importances.head(7)
    imp_colors   = [STYLE["teal"] if i == 0 else STYLE["purple"]
                    for i in range(len(top_features))]

    ax4.barh(top_features.index[::-1], top_features.values[::-1],
             color=imp_colors[::-1], height=0.5)
    ax4.set_title("Feature Importance — Random Forest",
                  color=STYLE["white"], fontsize=10, fontweight="bold", pad=8)
    ax4.set_xlabel("Importance", color=STYLE["gray"], fontsize=8)
    ax4.tick_params(axis="y", labelcolor=STYLE["white"], labelsize=8)

    plt.suptitle("Supply Chain Demand Forecasting",
                 color=STYLE["white"], fontsize=15, fontweight="bold", y=0.98)

    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Chart saved → {output_path}")

    plt.show()
    plt.close()


# ─────────────────────────────────────────────
#  9. PRINT REPORT
# ─────────────────────────────────────────────

def print_report(metrics: list, importances: pd.Series):
    sep = "─" * 58
    print(f"\n{'═' * 58}")
    print(f"  DEMAND FORECASTING — MODEL COMPARISON REPORT")
    print(f"{'═' * 58}")
    print(f"  {'Model':<22} {'MAE':>6} {'RMSE':>7} {'MAPE':>8} {'R²':>7}")
    print(sep)
    for m in metrics:
        print(f"  {m['Model']:<22} {m['MAE']:>6.1f} {m['RMSE']:>7.1f} "
              f"{m['MAPE']:>7.2f}% {m['R²']:>7.3f}")
    print(sep)

    best = min(metrics, key=lambda x: x["MAPE"])
    print(f"\n  Best model: {best['Model']} (MAPE = {best['MAPE']:.2f}%)")

    print(f"\n  Top 5 features (Random Forest):")
    for feat, val in importances.head(5).items():
        bar = "█" * int(val * 40)
        print(f"  {feat:<20} {bar} {val:.3f}")

    print(f"{'═' * 58}\n")


# ─────────────────────────────────────────────
#  10. EXPORT
# ─────────────────────────────────────────────

def export_results(test: pd.DataFrame, preds_ma: np.ndarray,
                   preds_lr: np.ndarray, preds_rf: np.ndarray,
                   metrics: list):
    """Exports predictions and metrics to CSV."""
    os.makedirs("data", exist_ok=True)

    # Predictions
    df_pred = test[["month", "demand"]].copy()
    df_pred["pred_moving_avg"]   = preds_ma.astype(int)
    df_pred["pred_linear_reg"]   = preds_lr.astype(int)
    df_pred["pred_random_forest"] = preds_rf.astype(int)
    df_pred["error_rf_pct"] = (
        (df_pred["demand"] - df_pred["pred_random_forest"]).abs() /
        df_pred["demand"] * 100
    ).round(2)

    pred_path = "data/forecast_predictions.csv"
    df_pred.to_csv(pred_path, index=False)
    print(f"  Predictions      → {pred_path}")

    # Metrics
    metrics_path = "data/model_metrics.csv"
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    print(f"  Metrics          → {metrics_path}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("\n  Generating demand data...")
    df_raw = generate_demand(n_months=36, seed=42)

    print("  Engineering features...")
    df_feat = add_features(df_raw)

    print("  Splitting train / test (last 6 months)...")
    train, test = split_data(df_feat, test_months=6)
    actual = test["demand"].values

    print("  Training models...")

    # Model 1 — Moving average
    preds_ma = moving_average_forecast(train, test, window=3)

    # Model 2 — Linear regression
    preds_lr = linear_regression_forecast(train, test)

    # Model 3 — Random forest
    preds_rf, importances = random_forest_forecast(train, test)

    # Evaluate
    metrics = [
        evaluate(actual, preds_ma, "Moving Average"),
        evaluate(actual, preds_lr, "Linear Regression"),
        evaluate(actual, preds_rf, "Random Forest"),
    ]

    # Report
    print_report(metrics, importances)

    # Export
    print("  Exporting results...")
    export_results(test, preds_ma, preds_lr, preds_rf, metrics)

    # Chart
    print("\n  Generating forecast chart...")
    plot_forecast(
        df_raw      = df_raw,
        train       = train,
        test        = test,
        preds_ma    = preds_ma,
        preds_lr    = preds_lr,
        preds_rf    = preds_rf,
        metrics     = metrics,
        importances = importances,
        output_path = "data/forecast_chart.png",
    )

    print("  Done. Check /data folder for outputs.\n")
