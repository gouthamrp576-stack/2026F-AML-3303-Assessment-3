
"""
Final Model Evaluation and Registration
=======================================

Project: StayWise Airbnb Price Prediction
Course: AML-3303 - Assessment 3

Responsibilities:
1. Load the selected model from MLflow.
2. Verify dataset provenance and host separation.
3. Evaluate the untouched test dataset.
4. Compare against the dummy baseline.
5. Analyze prediction errors across subgroups.
6. Extract LightGBM feature importance.
7. Log final evaluation artifacts to MLflow.
8. Register the selected model.
9. Verify inference using the registered model.

No additional model training is performed.
"""

import os
import sys

# ============================================================
# 1. WINDOWS COMPATIBILITY
# ============================================================

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(
            encoding="utf-8",
            errors="replace"
        )

import json
import time

from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import mlflow.pyfunc

from mlflow.tracking import MlflowClient

from src.train import (
    METRICS_DIR,
    FIGURES_DIR,
    PROCESSED_DIR,
    TRACKING_URI,
    EXPERIMENT_NAME,
    print_section,
    write_json,
    file_sha256,
    configure_mlflow,
    normalize_model_inputs,
    load_preparation_metadata
)

from src.prepare_data import load_prepared_split

from src.feature_engineering import RAW_FEATURES

from src.evaluate import (
    calculate_metrics,
    create_prediction_dataframe,
    evaluate_subgroups,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_error_distribution
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

REGISTERED_MODEL_NAME = os.getenv(
    "MLFLOW_REGISTERED_MODEL_NAME",
    "StayWise-Airbnb-Price-Predictor"
)

MODEL_ALIAS = "champion"

EXPECTED_TEST_ROWS = 2517

EXPECTED_TEST_HOSTS = 1665

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. UTILITY FUNCTIONS
# ============================================================

def read_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_figure(figure, filename):

    path = FIGURES_DIR / filename

    figure.savefig(
        path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved figure:", filename)

    return path


def percentage_improvement(
    baseline,
    selected
):

    if baseline == 0:
        return None

    return float(
        (baseline - selected)
        / baseline
        * 100
    )


# ============================================================
# 4. LOAD AND VERIFY FINAL MODEL SELECTION
# ============================================================

def load_selected_model():

    print_section(
        "1. LOAD FINAL MODEL SELECTION"
    )

    selection_path = (
        METRICS_DIR
        / "final_model_selection.json"
    )

    if not selection_path.exists():

        raise FileNotFoundError(
            "Final model selection is missing. "
            "Run python -m src.tune first."
        )

    selection = read_json(
        selection_path
    )

    if selection["status"] != "SUCCESS":

        raise ValueError(
            "Hyperparameter tuning did not "
            "complete successfully."
        )

    if selection["test_set_used"]:

        raise ValueError(
            "The test set was unexpectedly "
            "used during model selection."
        )

    comparison = pd.read_csv(
        METRICS_DIR
        / "final_model_comparison.csv"
    )

    comparison = comparison.sort_values(
        ["val_rmse", "val_mae"]
    )

    winner = comparison.iloc[0]

    selected = selection["selected_model"]

    assert str(winner["run_id"]) == (
        selected["run_id"]
    )

    assert str(winner["model_uri"]) == (
        selected["model_uri"]
    )

    assert np.isclose(
        winner["val_rmse"],
        selected["validation_rmse"]
    )

    print(
        "Successful experiments:",
        selection[
            "total_successful_experiments"
        ]
    )

    print(
        "Selected model:",
        selected["run_name"]
    )

    print(
        "Model family:",
        selected["model_type"]
    )

    print(
        "Target transformation:",
        selected["target_transform"]
    )

    print(
        "Validation RMSE:",
        selected["validation_rmse"]
    )

    print(
        "Validation MAE:",
        selected["validation_mae"]
    )

    print(
        "Validation R2:",
        selected["validation_r2"]
    )

    print(
        "Source run ID:",
        selected["run_id"]
    )

    print(
        "Source model URI:",
        selected["model_uri"]
    )

    print("\nSelected hyperparameters:")

    print(
        json.dumps(
            selected["parameters"],
            indent=4
        )
    )

    return selection, selected


# ============================================================
# 5. VERIFY DATASET PROVENANCE
# ============================================================

def verify_data_provenance(selection):

    print_section(
        "2. VERIFY DATASET PROVENANCE"
    )

    metadata = load_preparation_metadata()

    dataset_hash = (
        metadata["dataset_metadata"]["sha256"]
    )

    assert dataset_hash == (
        selection["dataset_sha256"]
    )

    current_hashes = {
        "train": file_sha256(
            PROCESSED_DIR / "train.csv"
        ),
        "validation": file_sha256(
            PROCESSED_DIR / "validation.csv"
        )
    }

    assert current_hashes == (
        selection["split_hashes"]
    )

    # Record the test checksum at evaluation time.
    current_hashes["test"] = file_sha256(
        PROCESSED_DIR / "test.csv"
    )

    print("Dataset SHA-256 verified.")
    print("Training split checksum verified.")
    print("Validation split checksum verified.")
    print("Test split checksum recorded.")

    print(
        "Test SHA-256:",
        current_hashes["test"]
    )

    return metadata, current_hashes


# ============================================================
# 6. LOAD AND VERIFY TEST DATA
# ============================================================

def load_test_data(selection):

    print_section(
        "3. LOAD HELD-OUT TEST DATA"
    )

    X_train, y_train, train_groups = (
        load_prepared_split("train")
    )

    X_val, y_val, val_groups = (
        load_prepared_split("validation")
    )

    X_test, y_test, test_groups = (
        load_prepared_split("test")
    )

    X_test = normalize_model_inputs(
        X_test
    )

    train_hosts = set(train_groups)

    val_hosts = set(val_groups)

    test_hosts = set(test_groups)

    overlap = {
        "train_validation": len(
            train_hosts & val_hosts
        ),
        "train_test": len(
            train_hosts & test_hosts
        ),
        "validation_test": len(
            val_hosts & test_hosts
        )
    }

    assert all(
        count == 0
        for count in overlap.values()
    )

    assert len(X_train) == (
        selection["training_rows"]
    )

    assert len(X_val) == (
        selection["validation_rows"]
    )

    assert len(X_test) == (
        EXPECTED_TEST_ROWS
    )

    assert len(test_hosts) == (
        EXPECTED_TEST_HOSTS
    )

    assert list(X_test.columns) == (
        RAW_FEATURES
    )

    assert y_test.gt(0).all()

    assert np.isfinite(y_test).all()

    # Verify listing identifier separation too.
    listing_ids = {}

    for split in (
        "train",
        "validation",
        "test"
    ):

        ids = pd.read_csv(
            PROCESSED_DIR / f"{split}.csv",
            usecols=["id"],
            dtype={"id": "string"}
        )["id"]

        assert ids.notna().all()
        assert ids.is_unique

        listing_ids[split] = set(ids)

    assert not (
        listing_ids["train"]
        & listing_ids["validation"]
    )

    assert not (
        listing_ids["train"]
        & listing_ids["test"]
    )

    assert not (
        listing_ids["validation"]
        & listing_ids["test"]
    )

    print("Training rows:", len(X_train))

    print("Validation rows:", len(X_val))

    print("Test rows:", len(X_test))

    print("Test unique hosts:", len(test_hosts))

    print("Host overlap:", overlap)

    print("Listing ID overlap: 0")

    print(
        "Test input shape:",
        X_test.shape
    )

    # The original DummyRegressor uses
    # the mean of the training targets.
    dummy_constant = float(
        y_train.mean()
    )

    return (
        X_test,
        y_test,
        dummy_constant,
        overlap
    )


# ============================================================
# 7. LOAD EXACT TRAINED MODEL FROM MLFLOW
# ============================================================

def load_winning_pipeline(
    selected,
    client
):

    print_section(
        "4. LOAD WINNING MODEL FROM MLFLOW"
    )

    source_run = client.get_run(
        selected["run_id"]
    )

    if source_run.info.status != "FINISHED":

        raise RuntimeError(
            "Winning MLflow run is not FINISHED."
        )

    logged_rmse = source_run.data.metrics[
        "val_rmse"
    ]

    assert np.isclose(
        logged_rmse,
        selected["validation_rmse"]
    )

    # Load only models from our trusted
    # local MLflow tracking server.
    pipeline = mlflow.sklearn.load_model(
        selected["model_uri"]
    )

    if not hasattr(
        pipeline,
        "named_steps"
    ):

        raise TypeError(
            "Expected a complete sklearn pipeline."
        )

    assert "preprocessing" in (
        pipeline.named_steps
    )

    assert "regressor" in (
        pipeline.named_steps
    )

    feature_names = (
        pipeline
        .named_steps["preprocessing"]
        .get_feature_names_out()
    )

    assert len(feature_names) == (
        selected["transformed_features"]
    )

    print("Winning model loaded successfully.")

    print(
        "Pipeline steps:",
        list(pipeline.named_steps.keys())
    )

    print(
        "Transformed features:",
        len(feature_names)
    )

    print(
        "Additional model fitting performed: NO"
    )

    return pipeline


# ============================================================
# 8. FINAL TEST EVALUATION
# ============================================================

def evaluate_test_dataset(
    pipeline,
    X_test,
    y_test,
    dummy_constant
):

    print_section(
        "5. FINAL TEST EVALUATION"
    )

    start = time.perf_counter()

    predictions = np.asarray(
        pipeline.predict(X_test),
        dtype=float
    ).reshape(-1)

    prediction_seconds = (
        time.perf_counter() - start
    )

    assert len(predictions) == len(y_test)

    assert np.isfinite(predictions).all()

    test_metrics = calculate_metrics(
        y_test,
        predictions
    )

    dummy_predictions = np.full(
        len(y_test),
        dummy_constant,
        dtype=float
    )

    dummy_metrics = calculate_metrics(
        y_test,
        dummy_predictions
    )

    improvements = {
        "rmse_improvement_vs_dummy_pct": (
            percentage_improvement(
                dummy_metrics["rmse"],
                test_metrics["rmse"]
            )
        ),
        "mae_improvement_vs_dummy_pct": (
            percentage_improvement(
                dummy_metrics["mae"],
                test_metrics["mae"]
            )
        )
    }

    print("\nSelected model test metrics:")

    print(
        json.dumps(
            test_metrics,
            indent=4
        )
    )

    print("\nDummy baseline test metrics:")

    print(
        json.dumps(
            dummy_metrics,
            indent=4
        )
    )

    print("\nImprovement over dummy baseline:")

    print(
        json.dumps(
            improvements,
            indent=4
        )
    )

    print(
        "\nTest prediction duration:",
        round(prediction_seconds, 4),
        "seconds"
    )

    predictions_frame = (
        create_prediction_dataframe(
            y_test,
            predictions
        )
    )

    predictions_frame.to_csv(
        METRICS_DIR
        / "final_test_predictions.csv",
        index=False
    )

    comparison = pd.DataFrame([
        {
            "model": "DummyRegressor",
            **dummy_metrics
        },
        {
            "model": "SelectedModel",
            **test_metrics
        }
    ])

    comparison.to_csv(
        METRICS_DIR
        / "final_test_model_comparison.csv",
        index=False
    )

    return (
        predictions,
        predictions_frame,
        test_metrics,
        dummy_metrics,
        improvements,
        prediction_seconds
    )


# ============================================================
# 9. SUBGROUP AND ERROR ANALYSIS
# ============================================================

def analyze_test_errors(
    X_test,
    y_test,
    predictions,
    prediction_frame
):

    print_section(
        "6. TEST ERROR AND SUBGROUP ANALYSIS"
    )

    subgroup_report = evaluate_subgroups(
        X_test,
        y_test,
        predictions
    )

    subgroup_report.to_csv(
        METRICS_DIR
        / "final_test_subgroup_metrics.csv",
        index=False
    )

    display_columns = [
        "group_feature",
        "group",
        "listings",
        "mae",
        "rmse",
        "r2",
        "mean_prediction_bias"
    ]

    print(
        subgroup_report[display_columns]
        .round(4)
        .to_string(index=False)
    )

    errors = (
        prediction_frame["absolute_error"]
    )

    error_summary = {
        "total_test_predictions": int(
            len(prediction_frame)
        ),
        "predictions_within_25": int(
            errors.le(25).sum()
        ),
        "predictions_within_50": int(
            errors.le(50).sum()
        ),
        "predictions_within_100": int(
            errors.le(100).sum()
        ),
        "within_25_percentage": float(
            errors.le(25).mean() * 100
        ),
        "within_50_percentage": float(
            errors.le(50).mean() * 100
        ),
        "within_100_percentage": float(
            errors.le(100).mean() * 100
        ),
        "median_absolute_error": float(
            errors.median()
        ),
        "p90_absolute_error": float(
            errors.quantile(0.90)
        ),
        "p95_absolute_error": float(
            errors.quantile(0.95)
        ),
        "p99_absolute_error": float(
            errors.quantile(0.99)
        ),
        "maximum_absolute_error": float(
            errors.max()
        ),
        "overpredicted_listings": int(
            (
                prediction_frame[
                    "predicted_price"
                ]
                >
                prediction_frame[
                    "actual_price"
                ]
            ).sum()
        ),
        "underpredicted_listings": int(
            (
                prediction_frame[
                    "predicted_price"
                ]
                <
                prediction_frame[
                    "actual_price"
                ]
            ).sum()
        )
    }

    print("\nError summary:")

    print(
        json.dumps(
            error_summary,
            indent=4
        )
    )

    # Do not export host IDs, names,
    # listing URLs or other identifiers.
    largest_errors = (
        prediction_frame
        .nlargest(20, "absolute_error")
        .reset_index(drop=True)
    )

    largest_errors.to_csv(
        METRICS_DIR
        / "final_test_largest_errors.csv",
        index=False
    )

    write_json(
        error_summary,
        METRICS_DIR
        / "final_test_error_summary.json"
    )

    return subgroup_report, error_summary


# ============================================================
# 10. FEATURE IMPORTANCE
# ============================================================

def extract_feature_importance(pipeline):

    print_section(
        "7. MODEL FEATURE IMPORTANCE"
    )

    feature_names = (
        pipeline
        .named_steps["preprocessing"]
        .get_feature_names_out()
    )

    regressor = (
        pipeline.named_steps["regressor"]
    )

    # TransformedTargetRegressor stores
    # the fitted estimator in regressor_.
    estimator = getattr(
        regressor,
        "regressor_",
        regressor
    )

    if hasattr(
        estimator,
        "booster_"
    ):

        importance = (
            estimator.booster_
            .feature_importance(
                importance_type="gain"
            )
        )

        importance_method = (
            "LightGBM split gain"
        )

    elif hasattr(
        estimator,
        "feature_importances_"
    ):

        importance = (
            estimator.feature_importances_
        )

        importance_method = (
            "Native model feature importance"
        )

    elif hasattr(estimator, "coef_"):

        importance = np.abs(
            np.asarray(
                estimator.coef_
            ).reshape(-1)
        )

        importance_method = (
            "Absolute coefficient magnitude"
        )

    else:

        print(
            "Feature importance is unavailable "
            "for this estimator."
        )

        return pd.DataFrame(), None

    importance = np.asarray(
        importance,
        dtype=float
    )

    assert len(feature_names) == (
        len(importance)
    )

    assert np.isfinite(
        importance
    ).all()

    feature_report = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    })

    total_importance = float(
        importance.sum()
    )

    if total_importance > 0:

        feature_report[
            "importance_percentage"
        ] = (
            feature_report["importance"]
            / total_importance
            * 100
        )

    else:

        feature_report[
            "importance_percentage"
        ] = 0.0

    feature_report = (
        feature_report.sort_values(
            "importance",
            ascending=False
        ).reset_index(drop=True)
    )

    feature_report.insert(
        0,
        "rank",
        np.arange(
            1,
            len(feature_report) + 1
        )
    )

    feature_report.to_csv(
        METRICS_DIR
        / "final_feature_importance.csv",
        index=False
    )

    print(
        "Importance method:",
        importance_method
    )

    print("\nTop 20 features:")

    print(
        feature_report.head(20)
        .round(4)
        .to_string(index=False)
    )

    return (
        feature_report,
        importance_method
    )


# ============================================================
# 11. FINAL EVALUATION VISUALIZATIONS
# ============================================================

def generate_final_figures(
    selected,
    y_test,
    predictions,
    test_metrics,
    dummy_metrics,
    subgroup_report,
    feature_report
):

    print_section(
        "8. GENERATE FINAL EVALUATION FIGURES"
    )

    files = []

    model_name = selected["run_name"]

    # Actual versus predicted
    figure = plot_actual_vs_predicted(
        y_test,
        predictions,
        model_name + " - Test"
    )

    files.append(
        save_figure(
            figure,
            "29_final_test_actual_vs_predicted.png"
        )
    )

    # Residual analysis
    figure = plot_residuals(
        y_test,
        predictions,
        model_name + " - Test"
    )

    files.append(
        save_figure(
            figure,
            "30_final_test_residuals.png"
        )
    )

    # Error distribution
    figure = plot_error_distribution(
        y_test,
        predictions,
        model_name + " - Test"
    )

    files.append(
        save_figure(
            figure,
            "31_final_test_error_distribution.png"
        )
    )

    # Feature importance
    if not feature_report.empty:

        top = feature_report.head(20).copy()

        top["display_name"] = (
            top["feature"]
            .str.replace(
                r"^(numeric|skewed|categorical)__",
                "",
                regex=True
            )
        )

        figure, ax = plt.subplots(
            figsize=(12, 9)
        )

        ax.barh(
            top["display_name"],
            top["importance_percentage"],
            color="steelblue"
        )

        ax.invert_yaxis()

        ax.set_xlabel(
            "Relative feature importance (%)"
        )

        ax.set_title(
            "Top 20 Predictive Features"
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

        figure.tight_layout()

        files.append(
            save_figure(
                figure,
                "32_final_feature_importance.png"
            )
        )

    # Final model versus Dummy baseline
    figure, ax = plt.subplots(
        figsize=(10, 6)
    )

    x = np.arange(2)

    width = 0.35

    ax.bar(
        x - width / 2,
        [
            dummy_metrics["rmse"],
            dummy_metrics["mae"]
        ],
        width,
        label="Dummy baseline"
    )

    ax.bar(
        x + width / 2,
        [
            test_metrics["rmse"],
            test_metrics["mae"]
        ],
        width,
        label="Selected model"
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "RMSE",
        "MAE"
    ])

    ax.set_ylabel(
        "Nightly price error"
    )

    ax.set_title(
        "Held-Out Test Performance"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    figure.tight_layout()

    files.append(
        save_figure(
            figure,
            "33_final_test_vs_dummy.png"
        )
    )

    # Price band error analysis
    price_groups = subgroup_report[
        subgroup_report["group_feature"]
        == "actual_price_band"
    ]

    if not price_groups.empty:

        figure, ax = plt.subplots(
            figsize=(12, 7)
        )

        x = np.arange(
            len(price_groups)
        )

        ax.bar(
            x - width / 2,
            price_groups["mae"],
            width,
            label="MAE"
        )

        ax.bar(
            x + width / 2,
            price_groups["rmse"],
            width,
            label="RMSE"
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            price_groups["group"],
            rotation=20,
            ha="right"
        )

        ax.set_ylabel(
            "Nightly price error"
        )

        ax.set_title(
            "Test Errors Across Actual Price Bands"
        )

        ax.legend()

        figure.tight_layout()

        files.append(
            save_figure(
                figure,
                "34_final_test_price_band_errors.png"
            )
        )

    # Listings with and without reviews
    review_groups = subgroup_report[
        subgroup_report["group_feature"]
        == "review_status"
    ]

    if not review_groups.empty:

        figure, ax = plt.subplots(
            figsize=(10, 6)
        )

        x = np.arange(
            len(review_groups)
        )

        ax.bar(
            x - width / 2,
            review_groups["mae"],
            width,
            label="MAE"
        )

        ax.bar(
            x + width / 2,
            review_groups["rmse"],
            width,
            label="RMSE"
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            review_groups["group"]
        )

        ax.set_ylabel(
            "Nightly price error"
        )

        ax.set_title(
            "Performance With and Without Reviews"
        )

        ax.legend()

        figure.tight_layout()

        files.append(
            save_figure(
                figure,
                "35_final_test_review_status.png"
            )
        )

    return files


# ============================================================
# 12. LOG FINAL TEST EVALUATION TO MLFLOW
# ============================================================

def log_final_evaluation(
    selection,
    selected,
    metadata,
    split_hashes,
    test_metrics,
    dummy_metrics,
    improvements,
    error_summary,
    importance_method,
    prediction_seconds,
    figure_paths
):

    print_section(
        "9. LOG FINAL EVALUATION TO MLFLOW"
    )

    # This is an evaluation-only run.
    # The source model remains unchanged.
    with mlflow.start_run(
        run_name="23-Final-Held-Out-Test-Evaluation"
    ) as run:

        evaluation_run_id = (
            run.info.run_id
        )

        mlflow.set_tags({
            "project": "StayWise-Airbnb",
            "course": "AML-3303",
            "assessment": "Assessment-3",
            "phase": "final_evaluation",
            "evaluation_split": "test",
            "source_model_run_id": (
                selected["run_id"]
            ),
            "model_family": (
                selected["model_type"]
            ),
            "target_scale": (
                selected["target_transform"]
            ),
            "additional_training": "false"
        })

        mlflow.log_params({
            "selected_model": (
                selected["run_name"]
            ),
            "source_model_uri": (
                selected["model_uri"]
            ),
            "selection_metric": "val_rmse",
            "training_rows": (
                selection["training_rows"]
            ),
            "validation_rows": (
                selection["validation_rows"]
            ),
            "test_rows": EXPECTED_TEST_ROWS,
            "test_unique_hosts": (
                EXPECTED_TEST_HOSTS
            ),
            "raw_features": len(RAW_FEATURES),
            "transformed_features": (
                selected["transformed_features"]
            ),
            "dataset_sha256": (
                selection["dataset_sha256"]
            ),
            "test_split_sha256": (
                split_hashes["test"]
            ),
            "feature_importance_method": (
                importance_method or "unavailable"
            )
        })

        mlflow.log_params({
            f"model__{key}": value
            for key, value in
            selected["parameters"].items()
        })

        mlflow.log_metrics({
            f"test_{key}": float(value)
            for key, value in
            test_metrics.items()
        })

        mlflow.log_metrics({
            f"dummy_test_{key}": float(value)
            for key, value in
            dummy_metrics.items()
        })

        mlflow.log_metrics({
            key: float(value)
            for key, value in
            improvements.items()
            if value is not None
        })

        mlflow.log_metrics({
            "validation_rmse": (
                selected["validation_rmse"]
            ),
            "validation_mae": (
                selected["validation_mae"]
            ),
            "validation_r2": (
                selected["validation_r2"]
            ),
            "test_prediction_seconds": (
                prediction_seconds
            ),
            "test_within_25_pct": (
                error_summary[
                    "within_25_percentage"
                ]
            ),
            "test_within_50_pct": (
                error_summary[
                    "within_50_percentage"
                ]
            ),
            "test_within_100_pct": (
                error_summary[
                    "within_100_percentage"
                ]
            )
        })

        mlflow.log_dict(
            selected,
            "configuration/selected_model.json"
        )

        mlflow.log_dict(
            metadata["dataset_metadata"],
            "data/dataset_metadata.json"
        )

        mlflow.log_dict(
            split_hashes,
            "data/split_checksums.json"
        )

        mlflow.log_dict(
            {
                "selected_model": test_metrics,
                "dummy_baseline": dummy_metrics,
                "improvements": improvements
            },
            "evaluation/test_metrics.json"
        )

        metric_files = [
            "final_test_predictions.csv",
            "final_test_model_comparison.csv",
            "final_test_subgroup_metrics.csv",
            "final_test_largest_errors.csv",
            "final_test_error_summary.json",
            "final_feature_importance.csv"
        ]

        for filename in metric_files:

            path = METRICS_DIR / filename

            if path.exists():

                mlflow.log_artifact(
                    str(path),
                    artifact_path="evaluation"
                )

        for path in figure_paths:

            mlflow.log_artifact(
                str(path),
                artifact_path="plots"
            )

        print(
            "Final evaluation run ID:",
            evaluation_run_id
        )

    return evaluation_run_id


# ============================================================
# 13. SYNTHETIC NEW LISTINGS FOR INFERENCE
# ============================================================

def create_inference_examples():

    # These are fictional examples, not
    # actual Airbnb listing records.

    common = {
        "latitude": 43.650,
        "longitude": -79.380,
        "neighbourhood_cleansed": (
            "Waterfront Communities-The Island"
        ),
        "host_is_superhost": "f",
        "host_identity_verified": "t",
        "host_has_profile_pic": "t",
        "host_listings_count": 1,
        "hosts_time_as_user_years": 3,
        "hosts_time_as_user_months": 0,
        "hosts_time_as_host_years": 0,
        "hosts_time_as_host_months": 0,
        "minimum_nights": 2,
        "maximum_nights": 365,
        "number_of_reviews": 0,
        "number_of_reviews_ltm": 0,
        "number_of_reviews_l30d": 0,
        "reviews_per_month": 0
    }

    examples = [
        {
            **common,
            "property_type": (
                "Private room in rental unit"
            ),
            "room_type": "Private room",
            "accommodates": 1,
            "bedrooms": 1,
            "beds": 1,
            "bathrooms_text": "1 shared bath",
            "amenities": json.dumps([
                "Wifi",
                "Heating",
                "Smoke alarm"
            ])
        },
        {
            **common,
            "property_type": (
                "Entire rental unit"
            ),
            "room_type": "Entire home/apt",
            "accommodates": 4,
            "bedrooms": 2,
            "beds": 2,
            "bathrooms_text": "1.5 baths",
            "amenities": json.dumps([
                "Wifi",
                "Kitchen",
                "Air conditioning",
                "Washer",
                "Dryer",
                "Dedicated workspace",
                "TV",
                "Heating",
                "Smoke alarm"
            ])
        },
        {
            **common,
            "property_type": "Entire home",
            "room_type": "Entire home/apt",
            "accommodates": 8,
            "bedrooms": 4,
            "beds": 5,
            "bathrooms_text": "3 baths",
            "amenities": json.dumps([
                "Wifi",
                "Kitchen",
                "Air conditioning",
                "Washer",
                "Dryer",
                "Free parking on premises",
                "Hot tub",
                "Pool",
                "Dishwasher",
                "TV",
                "Heating",
                "Smoke alarm"
            ])
        }
    ]

    # All 31 approved input columns
    # are present in the final dataframe.
    # New listings have no review ratings.
    frame = normalize_model_inputs(
        pd.DataFrame(examples)
    )

    assert list(frame.columns) == RAW_FEATURES

    return frame


# ============================================================
# 14. REGISTER THE SELECTED MODEL
# ============================================================

def register_selected_model(
    selected,
    pipeline,
    test_metrics,
    evaluation_run_id,
    client
):

    print_section(
        "10. REGISTER SELECTED MODEL"
    )

    # Avoid duplicate versions if this exact
    # source model was already registered.
    existing_versions = (
        client.search_model_versions(
            f"name = '{REGISTERED_MODEL_NAME}'"
        )
    )

    existing = [
        item
        for item in existing_versions
        if item.tags.get(
            "source_model_uri"
        ) == selected["model_uri"]
        and item.status == "READY"
    ]

    if existing:

        model_version = max(
            existing,
            key=lambda item: int(
                item.version
            )
        )

        print(
            "Reusing existing registered version."
        )

    else:

        model_version = mlflow.register_model(
            model_uri=selected["model_uri"],
            name=REGISTERED_MODEL_NAME,
            await_registration_for=300
        )

    version_number = str(
        model_version.version
    )

    model_version = client.get_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version_number
    )

    if model_version.status != "READY":

        raise RuntimeError(
            "Registered model version is not READY."
        )

    version_uri = (
        f"models:/{REGISTERED_MODEL_NAME}"
        f"/{version_number}"
    )

    client.update_registered_model(
        name=REGISTERED_MODEL_NAME,
        description=(
            "StayWise Toronto Airbnb nightly price "
            "prediction model. Includes feature "
            "engineering, missing value handling, "
            "outlier treatment, categorical encoding, "
            "numerical scaling and regression."
        )
    )

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version_number,
        description=(
            f"Selected experiment: "
            f"{selected['run_name']}\n"
            f"Validation RMSE: "
            f"{selected['validation_rmse']:.4f}\n"
            f"Test RMSE: "
            f"{test_metrics['rmse']:.4f}\n"
            f"Test MAE: "
            f"{test_metrics['mae']:.4f}\n"
            f"Test R2: "
            f"{test_metrics['r2']:.4f}\n"
            "Evaluated on unseen hosts without "
            "additional fitting."
        )
    )

    tags = {
        "source_model_uri": (
            selected["model_uri"]
        ),
        "source_run_id": (
            selected["run_id"]
        ),
        "evaluation_run_id": (
            evaluation_run_id
        ),
        "model_type": (
            selected["model_type"]
        ),
        "target_transform": (
            selected["target_transform"]
        ),
        "validation_rmse": str(
            selected["validation_rmse"]
        ),
        "test_rmse": str(
            test_metrics["rmse"]
        ),
        "test_mae": str(
            test_metrics["mae"]
        ),
        "test_r2": str(
            test_metrics["r2"]
        ),
        "test_rows": str(EXPECTED_TEST_ROWS),
        "evaluation_status": "completed",
        "inference_verified": "false"
    }

    for key, value in tags.items():

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=version_number,
            key=key,
            value=str(value)
        )

    print(
        "Registered model:",
        REGISTERED_MODEL_NAME
    )

    print(
        "Registered version:",
        version_number
    )

    print(
        "Version URI:",
        version_uri
    )

    # Verify registered version before
    # assigning the champion alias.
    example_inputs = (
        create_inference_examples()
    )

    expected_predictions = np.asarray(
        pipeline.predict(example_inputs),
        dtype=float
    ).reshape(-1)

    registered_pipeline = (
        mlflow.sklearn.load_model(
            version_uri
        )
    )

    actual_predictions = np.asarray(
        registered_pipeline.predict(
            example_inputs
        ),
        dtype=float
    ).reshape(-1)

    np.testing.assert_allclose(
        expected_predictions,
        actual_predictions,
        rtol=1e-6,
        atol=1e-6
    )

    assert np.isfinite(
        actual_predictions
    ).all()

    assert (
        actual_predictions > 0
    ).all()

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version_number,
        key="inference_verified",
        value="true"
    )

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=MODEL_ALIAS,
        version=version_number
    )

    alias_uri = (
        f"models:/{REGISTERED_MODEL_NAME}"
        f"@{MODEL_ALIAS}"
    )

    print(
        "Assigned alias:",
        MODEL_ALIAS
    )

    print(
        "Alias URI:",
        alias_uri
    )

    report = {
        "status": "READY",
        "registered_model_name": (
            REGISTERED_MODEL_NAME
        ),
        "registered_version": (
            version_number
        ),
        "alias": MODEL_ALIAS,
        "registered_version_uri": (
            version_uri
        ),
        "registered_alias_uri": (
            alias_uri
        ),
        "source_model_uri": (
            selected["model_uri"]
        ),
        "source_run_id": (
            selected["run_id"]
        ),
        "evaluation_run_id": (
            evaluation_run_id
        ),
        "registered_version_verified": True
    }

    return report


# ============================================================
# 15. VERIFY REGISTERED MODEL INFERENCE
# ============================================================

def verify_registered_inference(
    pipeline,
    registry_report,
    X_test,
    original_test_predictions
):

    print_section(
        "11. VERIFY REGISTERED MODEL INFERENCE"
    )

    # Use the champion alias instead of
    # referencing an individual experiment.
    registered_model = (
        mlflow.pyfunc.load_model(
            registry_report[
                "registered_alias_uri"
            ]
        )
    )

    # Verify a small batch of held-out inputs.
    verification_rows = min(
        20,
        len(X_test)
    )

    verification_predictions = np.asarray(
        registered_model.predict(
            X_test.head(verification_rows)
        ),
        dtype=float
    ).reshape(-1)

    np.testing.assert_allclose(
        verification_predictions,
        original_test_predictions[
            :verification_rows
        ],
        rtol=1e-6,
        atol=1e-6
    )

    # Predict completely fictional new listings.
    examples = create_inference_examples()

    predictions = np.asarray(
        registered_model.predict(examples),
        dtype=float
    ).reshape(-1)

    original_predictions = np.asarray(
        pipeline.predict(examples),
        dtype=float
    ).reshape(-1)

    np.testing.assert_allclose(
        predictions,
        original_predictions,
        rtol=1e-6,
        atol=1e-6
    )

    assert np.isfinite(predictions).all()

    assert (predictions > 0).all()

    results = pd.DataFrame({
        "scenario": [
            "Budget private room",
            "Two-bedroom apartment",
            "Four-bedroom premium home"
        ],
        "room_type": examples["room_type"],
        "accommodates": examples["accommodates"],
        "bedrooms": examples["bedrooms"],
        "number_of_reviews": (
            examples["number_of_reviews"]
        ),
        "predicted_nightly_price": (
            np.round(predictions, 2)
        )
    })

    results.to_csv(
        METRICS_DIR
        / "registered_model_predictions.csv",
        index=False
    )

    examples.to_csv(
        METRICS_DIR
        / "registered_model_example_inputs.csv",
        index=False
    )

    print("\nPredictions for fictional new listings:")

    print(
        results.to_string(index=False)
    )

    report = {
        "status": "SUCCESS",
        "model_uri": (
            registry_report[
                "registered_alias_uri"
            ]
        ),
        "test_rows_verified": (
            verification_rows
        ),
        "synthetic_listings_predicted": (
            len(examples)
        ),
        "all_predictions_finite": True,
        "all_example_predictions_positive": True,
        "original_registered_predictions_match": True,
        "raw_input_features": len(RAW_FEATURES),
        "manual_preprocessing_required": False,
        "predictions": results.to_dict(
            orient="records"
        )
    }

    write_json(
        report,
        METRICS_DIR
        / "registered_model_inference_summary.json"
    )

    print(
        "\nREGISTERED MODEL INFERENCE PASSED"
    )

    return report


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "STAYWISE AIRBNB PRICE PREDICTION "
        "- FINAL EVALUATION AND REGISTRATION"
    )

    overall_start = time.perf_counter()

    selection, selected = (
        load_selected_model()
    )

    metadata, split_hashes = (
        verify_data_provenance(selection)
    )

    configure_mlflow()

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    (
        X_test,
        y_test,
        dummy_constant,
        host_overlap
    ) = load_test_data(selection)

    pipeline = load_winning_pipeline(
        selected,
        client
    )

    (
        predictions,
        prediction_frame,
        test_metrics,
        dummy_metrics,
        improvements,
        prediction_seconds
    ) = evaluate_test_dataset(
        pipeline,
        X_test,
        y_test,
        dummy_constant
    )

    subgroup_report, error_summary = (
        analyze_test_errors(
            X_test,
            y_test,
            predictions,
            prediction_frame
        )
    )

    feature_report, importance_method = (
        extract_feature_importance(
            pipeline
        )
    )

    figures = generate_final_figures(
        selected,
        y_test,
        predictions,
        test_metrics,
        dummy_metrics,
        subgroup_report,
        feature_report
    )

    evaluation_run_id = (
        log_final_evaluation(
            selection,
            selected,
            metadata,
            split_hashes,
            test_metrics,
            dummy_metrics,
            improvements,
            error_summary,
            importance_method,
            prediction_seconds,
            figures
        )
    )

    test_report = {
        "status": "SUCCESS",
        "completed_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
        "selected_model": selected,
        "evaluation_run_id": (
            evaluation_run_id
        ),
        "dataset_sha256": (
            selection["dataset_sha256"]
        ),
        "split_hashes": split_hashes,
        "training_rows": (
            selection["training_rows"]
        ),
        "validation_rows": (
            selection["validation_rows"]
        ),
        "test_rows": len(X_test),
        "test_unique_hosts": (
            EXPECTED_TEST_HOSTS
        ),
        "host_overlap": host_overlap,
        "listing_id_overlap": 0,
        "test_set_used_for_model_selection": False,
        "additional_training_performed": False,
        "test_metrics": test_metrics,
        "dummy_test_metrics": dummy_metrics,
        "improvements_vs_dummy": (
            improvements
        ),
        "test_prediction_seconds": (
            prediction_seconds
        ),
        "error_analysis": error_summary,
        "feature_importance_method": (
            importance_method
        ),
        "top_10_features": (
            feature_report.head(10)
            .to_dict(orient="records")
        ),
        "validation_test_rmse_difference": (
            test_metrics["rmse"]
            - selected["validation_rmse"]
        )
    }

    write_json(
        test_report,
        METRICS_DIR
        / "final_test_evaluation.json"
    )

    # Register the model only after
    # final evaluation succeeds.
    registry_report = register_selected_model(
        selected,
        pipeline,
        test_metrics,
        evaluation_run_id,
        client
    )

    write_json(
        registry_report,
        METRICS_DIR
        / "model_registry_summary.json"
    )

    inference_report = (
        verify_registered_inference(
            pipeline,
            registry_report,
            X_test,
            predictions
        )
    )

    registry_report[
        "alias_inference_verified"
    ] = True

    write_json(
        registry_report,
        METRICS_DIR
        / "model_registry_summary.json"
    )

    # Link the evaluation and registry
    # results to the original winning run.
    client.set_tag(
        selected["run_id"],
        "final_test_evaluated",
        "true"
    )

    client.set_tag(
        selected["run_id"],
        "registered_model_name",
        REGISTERED_MODEL_NAME
    )

    client.set_tag(
        selected["run_id"],
        "registered_model_version",
        registry_report["registered_version"]
    )

    client.set_tag(
        selected["run_id"],
        "evaluation_run_id",
        evaluation_run_id
    )

    # Attach registry evidence to the
    # evaluation-only MLflow run.
    with mlflow.start_run(
        run_id=evaluation_run_id
    ):

        mlflow.set_tags({
            "registered_model_name": (
                REGISTERED_MODEL_NAME
            ),
            "registered_model_version": (
                registry_report[
                    "registered_version"
                ]
            ),
            "registered_model_alias": (
                MODEL_ALIAS
            ),
            "registered_inference_verified": (
                "true"
            )
        })

        for filename in [
            "final_test_evaluation.json",
            "model_registry_summary.json",
            "registered_model_predictions.csv",
            "registered_model_example_inputs.csv",
            "registered_model_inference_summary.json"
        ]:

            mlflow.log_artifact(
                str(METRICS_DIR / filename),
                artifact_path="final_reports"
            )

    total_seconds = (
        time.perf_counter()
        - overall_start
    )

    final_summary = {
        "status": "SUCCESS",
        "project": (
            "StayWise Airbnb Price Prediction"
        ),
        "total_successful_training_experiments": (
            selection[
                "total_successful_experiments"
            ]
        ),
        "selected_model": selected,
        "test_evaluation": test_report,
        "model_registry": registry_report,
        "registered_model_inference": (
            inference_report
        ),
        "execution_seconds": total_seconds
    }

    write_json(
        final_summary,
        METRICS_DIR
        / "final_project_summary.json"
    )

    print_section(
        "FINAL PROJECT RESULTS"
    )

    print(
        "Successful training experiments:",
        selection[
            "total_successful_experiments"
        ]
    )

    print(
        "Selected model:",
        selected["run_name"]
    )

    print(
        "Validation RMSE:",
        round(
            selected["validation_rmse"],
            4
        )
    )

    print(
        "Test RMSE:",
        round(
            test_metrics["rmse"],
            4
        )
    )

    print(
        "Test MAE:",
        round(
            test_metrics["mae"],
            4
        )
    )

    print(
        "Test R2:",
        round(
            test_metrics["r2"],
            4
        )
    )

    print(
        "\nRegistered model:",
        REGISTERED_MODEL_NAME
    )

    print(
        "Registered version:",
        registry_report[
            "registered_version"
        ]
    )

    print(
        "Champion URI:",
        registry_report[
            "registered_alias_uri"
        ]
    )

    print(
        "Registered inference test: PASSED"
    )

    print(
        "Additional model training: NONE"
    )

    print(
        "Total execution duration:",
        round(total_seconds, 2),
        "seconds"
    )

    print_section(
        "FINAL EVALUATION AND "
        "MODEL REGISTRATION COMPLETE"
    )


if __name__ == "__main__":
    main()
