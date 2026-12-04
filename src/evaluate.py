
"""
Regression Evaluation
=====================
Project: StayWise Airbnb Price Prediction
Course: AML-3303 - Assessment 3

Reusable regression metrics and diagnostic visualizations.
All primary metrics are calculated on the original price scale.
"""

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)


# ============================================================
# 1. REGRESSION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=float
    ).reshape(-1)

    y_pred = np.asarray(
        y_pred,
        dtype=float
    ).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual and predicted lengths do not match."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Cannot evaluate an empty dataset."
        )

    if not np.isfinite(y_true).all():
        raise ValueError(
            "Actual values contain non-finite values."
        )

    if not np.isfinite(y_pred).all():
        raise ValueError(
            "Predictions contain non-finite values."
        )

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    # RMSLE requires non-negative predictions.
    # Clipping is used only for this metric.
    # MAE, RMSE and R2 retain the original predictions.
    nonnegative_predictions = np.maximum(
        y_pred,
        0
    )

    rmsle = np.sqrt(
        np.mean(
            (
                np.log1p(nonnegative_predictions)
                - np.log1p(y_true)
            ) ** 2
        )
    )

    metrics = {
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred
            )
        ),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
        "rmsle_clipped": float(rmsle),
        "median_absolute_error": float(
            median_absolute_error(
                y_true,
                y_pred
            )
        ),
        "mean_prediction_bias": float(
            np.mean(y_pred - y_true)
        ),
        "negative_predictions": int(
            (y_pred < 0).sum()
        ),
        "negative_prediction_percentage": float(
            (y_pred < 0).mean() * 100
        )
    }

    return metrics


# ============================================================
# 2. PREDICTION DATAFRAME
# ============================================================

def create_prediction_dataframe(
    y_true,
    y_pred
):

    actual = np.asarray(
        y_true,
        dtype=float
    )

    predicted = np.asarray(
        y_pred,
        dtype=float
    )

    predictions = pd.DataFrame({
        "actual_price": actual,
        "predicted_price": predicted
    })

    predictions["residual"] = (
        predictions["actual_price"]
        - predictions["predicted_price"]
    )

    predictions["absolute_error"] = (
        predictions["residual"].abs()
    )

    predictions["absolute_percentage_error"] = (
        predictions["absolute_error"]
        / predictions["actual_price"]
        * 100
    )

    return predictions


# ============================================================
# 3. ACTUAL VS PREDICTED PLOT
# ============================================================

def plot_actual_vs_predicted(
    y_true,
    y_pred,
    model_name
):

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    figure, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(
        actual,
        predicted,
        alpha=0.25,
        s=14,
        color="steelblue"
    )

    lower = min(
        actual.min(),
        predicted.min()
    )

    upper = max(
        actual.max(),
        predicted.max()
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="red",
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual nightly price")
    ax.set_ylabel("Predicted nightly price")

    ax.set_title(
        f"{model_name}\nActual vs Predicted"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    figure.tight_layout()

    return figure


# ============================================================
# 4. RESIDUAL PLOT
# ============================================================

def plot_residuals(
    y_true,
    y_pred,
    model_name
):

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    residuals = actual - predicted

    figure, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.scatter(
        predicted,
        residuals,
        alpha=0.25,
        s=14,
        color="steelblue"
    )

    ax.axhline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Predicted nightly price")
    ax.set_ylabel("Actual minus predicted price")

    ax.set_title(
        f"{model_name}\nResidual Analysis"
    )

    ax.grid(alpha=0.2)

    figure.tight_layout()

    return figure


# ============================================================
# 5. ERROR DISTRIBUTION
# ============================================================

def plot_error_distribution(
    y_true,
    y_pred,
    model_name
):

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    errors = actual - predicted

    figure, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.hist(
        errors,
        bins=70,
        color="steelblue",
        edgecolor="white"
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Prediction error")
    ax.set_ylabel("Number of listings")

    ax.set_title(
        f"{model_name}\nError Distribution"
    )

    figure.tight_layout()

    return figure


# ============================================================
# 6. SUBGROUP EVALUATION
# ============================================================

def evaluate_subgroups(
    X,
    y_true,
    y_pred
):
    """
    Evaluate performance across business-relevant groups.

    Especially useful for listings without reviews.
    """

    frame = X.reset_index(
        drop=True
    ).copy()

    frame["actual_price"] = np.asarray(
        y_true
    )

    frame["predicted_price"] = np.asarray(
        y_pred
    )

    records = []

    def add_group(
        feature,
        group_name,
        subset
    ):

        if len(subset) < 2:
            return

        metrics = calculate_metrics(
            subset["actual_price"],
            subset["predicted_price"]
        )

        records.append({
            "group_feature": feature,
            "group": str(group_name),
            "listings": int(len(subset)),
            **metrics
        })

    # Room-type performance
    for group, subset in frame.groupby(
        "room_type",
        dropna=False
    ):

        add_group(
            "room_type",
            group,
            subset
        )

    # New or no-review listings
    review_count = pd.to_numeric(
        frame["number_of_reviews"],
        errors="coerce"
    )

    add_group(
        "review_status",
        "No reviews",
        frame.loc[review_count.eq(0)]
    )

    add_group(
        "review_status",
        "Has reviews",
        frame.loc[review_count.gt(0)]
    )

    # Long-term versus short-term listings
    minimum_nights = pd.to_numeric(
        frame["minimum_nights"],
        errors="coerce"
    )

    add_group(
        "stay_type",
        "Short-term (<28 nights)",
        frame.loc[minimum_nights.lt(28)]
    )

    add_group(
        "stay_type",
        "Long-term (28+ nights)",
        frame.loc[minimum_nights.ge(28)]
    )

    # Fixed price bands for reporting only.
    # Actual prices are not model inputs.
    price_band = pd.cut(
        frame["actual_price"],
        bins=[
            0,
            100,
            200,
            400,
            1000,
            np.inf
        ],
        labels=[
            "Under or equal to 100",
            "100-200",
            "200-400",
            "400-1000",
            "Above 1000"
        ]
    )

    for group, subset in frame.groupby(
        price_band,
        observed=True
    ):

        add_group(
            "actual_price_band",
            group,
            subset
        )

    return pd.DataFrame(records)
