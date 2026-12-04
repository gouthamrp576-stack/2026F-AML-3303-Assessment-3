
"""
Model Development and MLflow Experiment Tracking
================================================

Project: StayWise Airbnb Price Prediction
Course: AML-3303 - Assessment 3

Trains multiple regression models using the prepared
host-grouped training and validation datasets.

The test dataset is not loaded during this phase.
"""

import os
import json
import time
import hashlib
import logging
import tempfile
import traceback
import sys
import argparse

from uuid import uuid4
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version


# Windows console and temporary-directory compatibility.
# Configure this before importing MLflow or creating temporary files.
def configure_runtime():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            temp_root = Path(local_app_data) / "StayWiseMLflowTemp"
            temp_root.mkdir(parents=True, exist_ok=True)
            os.environ["TEMP"] = str(temp_root)
            os.environ["TMP"] = str(temp_root)
            tempfile.tempdir = str(temp_root)


configure_runtime()

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from dotenv import load_dotenv

from threadpoolctl import threadpool_limits

from src.prepare_data import load_prepared_split

from src.feature_engineering import (
    RAW_FEATURES,
    MODEL_FEATURES,
    CATEGORICAL_FEATURES
)

from src.model_factory import (
    get_experiment_configs,
    create_model
)

from src.evaluate import (
    calculate_metrics,
    create_prediction_dataframe,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_error_distribution,
    evaluate_subgroups
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

load_dotenv(
    PROJECT_ROOT / ".env"
)

METRICS_DIR = (
    PROJECT_ROOT / "reports" / "metrics"
)

FIGURES_DIR = (
    PROJECT_ROOT / "reports" / "figures"
)

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "StayWise-Airbnb-Price-Prediction"
)

RANDOM_STATE = int(
    os.getenv("RANDOM_STATE", "42")
)

N_JOBS = min(
    4,
    os.cpu_count() or 1
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def write_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def file_sha256(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


# ============================================================
# 3. LOAD DATA PREPARATION METADATA
# ============================================================

def load_preparation_metadata():

    path = (
        METRICS_DIR
        / "data_preparation_summary.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            "Data preparation summary is missing. "
            "Run python -m src.prepare_data first."
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if report.get("status") != "SUCCESS":

        raise ValueError(
            "Data preparation has not completed "
            "successfully."
        )

    return report


# ============================================================
# 4. CANONICAL MODEL INPUT TYPES
# ============================================================

def normalize_model_inputs(X):
    """
    Keep a consistent raw input schema for training,
    MLflow signatures and future model inference.
    """

    result = X.reindex(
        columns=RAW_FEATURES
    ).copy()

    text_columns = set(
        CATEGORICAL_FEATURES
        + [
            "bathrooms_text",
            "amenities"
        ]
    )

    for column in RAW_FEATURES:

        if column in text_columns:

            values = result[column].astype(
                "string"
            )

            result[column] = (
                values.astype(object)
                .where(values.notna(), None)
            )

        else:

            result[column] = pd.to_numeric(
                result[column],
                errors="coerce"
            ).astype("float64")

    return result


# ============================================================
# 5. LOAD TRAINING AND VALIDATION DATA
# ============================================================

def load_training_data():

    print_section(
        "1. LOAD PREPARED DATASETS"
    )

    (
        X_train,
        y_train,
        train_groups
    ) = load_prepared_split("train")

    (
        X_val,
        y_val,
        val_groups
    ) = load_prepared_split("validation")

    X_train = normalize_model_inputs(
        X_train
    )

    X_val = normalize_model_inputs(
        X_val
    )

    assert list(X_train.columns) == RAW_FEATURES
    assert list(X_val.columns) == RAW_FEATURES

    assert not (
        set(train_groups)
        & set(val_groups)
    )

    assert y_train.gt(0).all()
    assert y_val.gt(0).all()

    assert np.isfinite(y_train).all()
    assert np.isfinite(y_val).all()

    print(
        "Training input:",
        X_train.shape
    )

    print(
        "Validation input:",
        X_val.shape
    )

    print(
        "Training unique hosts:",
        train_groups.nunique()
    )

    print(
        "Validation unique hosts:",
        val_groups.nunique()
    )

    print("Host overlap: 0")

    print(
        "Test dataset: RESERVED "
        "(not loaded)"
    )

    return (
        X_train,
        y_train,
        X_val,
        y_val
    )


# ============================================================
# 6. MLflow SETUP
# ============================================================

def configure_mlflow():

    print_section(
        "2. CONFIGURE MLFLOW"
    )

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    mlflow.set_registry_uri(
        TRACKING_URI
    )

    # Explicit logging keeps our experiments
    # consistent across model implementations.
    mlflow.autolog(disable=True)

    experiment = mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print("Tracking URI:", TRACKING_URI)

    print(
        "Experiment:",
        experiment.name
    )

    print(
        "Experiment ID:",
        experiment.experiment_id
    )

    print(
        "Artifact location:",
        experiment.artifact_location
    )

    return experiment


# ============================================================
# 7. MODEL DEPENDENCIES
# ============================================================

def get_model_requirements():

    packages = [
        "mlflow",
        "scikit-learn",
        "numpy",
        "pandas",
        "scipy",
        "cloudpickle",
        "joblib",
        "threadpoolctl",
        "xgboost",
        "lightgbm"
    ]

    return [
        f"{package}=={version(package)}"
        for package in packages
    ]


# ============================================================
# 8. LOG COMMON PARAMETERS
# ============================================================

def log_experiment_parameters(
    config,
    preparation_metadata,
    X_train,
    X_val,
    split_hashes
):

    dataset_metadata = (
        preparation_metadata[
            "dataset_metadata"
        ]
    )

    mlflow.log_params({
        "model_type": config["model_type"],
        "target_transform": (
            config["target_transform"]
        ),
        "random_state": RANDOM_STATE,
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "raw_features": len(RAW_FEATURES),
        "engineered_features": len(
            MODEL_FEATURES
        ),
        "split_method": "GroupShuffleSplit",
        "group_column": "host_id",
        "numeric_imputation": "median",
        "numeric_scaling": "StandardScaler",
        "categorical_encoding": "OneHotEncoder",
        "min_category_frequency": 10,
        "lower_clipping_quantile": 0.01,
        "upper_clipping_quantile": 0.99,
        "target_outliers_removed": 0,
        "selection_metric": "val_rmse",
        "dataset_sha256": (
            dataset_metadata["sha256"]
        ),
        "dataset_s3_uri": (
            dataset_metadata["s3_uri"]
        ),
        "train_split_sha256": (
            split_hashes["train"]
        ),
        "validation_split_sha256": (
            split_hashes["validation"]
        ),
        "n_jobs": N_JOBS
    })

    # Log configured model hyperparameters.
    mlflow.log_params({
        f"model__{key}": value
        for key, value in (
            config["parameters"].items()
        )
    })


# ============================================================
# 9. LOG DIAGNOSTIC ARTIFACTS
# ============================================================

def log_run_artifacts(
    config,
    X_val,
    y_val,
    val_predictions,
    train_metrics,
    val_metrics,
    preparation_metadata
):

    model_name = config["run_name"]

    prediction_frame = (
        create_prediction_dataframe(
            y_val,
            val_predictions
        )
    )

    subgroup_report = evaluate_subgroups(
        X_val,
        y_val,
        val_predictions
    )

    with tempfile.TemporaryDirectory() as directory:

        directory = Path(directory)

        predictions_path = (
            directory
            / "validation_predictions.csv"
        )

        prediction_frame.to_csv(
            predictions_path,
            index=False
        )

        mlflow.log_artifact(
            str(predictions_path),
            artifact_path="evaluation"
        )

        subgroup_path = (
            directory
            / "validation_subgroup_metrics.csv"
        )

        subgroup_report.to_csv(
            subgroup_path,
            index=False
        )

        mlflow.log_artifact(
            str(subgroup_path),
            artifact_path="evaluation"
        )

    mlflow.log_dict(
        {
            "training_metrics": train_metrics,
            "validation_metrics": val_metrics
        },
        "evaluation/metrics.json"
    )

    mlflow.log_dict(
        config,
        "configuration/model_config.json"
    )

    mlflow.log_dict(
        {
            "raw_features": RAW_FEATURES,
            "engineered_features": MODEL_FEATURES,
            "preprocessing": (
                preparation_metadata[
                    "preprocessing"
                ]
            )
        },
        "configuration/preprocessing.json"
    )

    mlflow.log_dict(
        preparation_metadata[
            "dataset_metadata"
        ],
        "data/dataset_metadata.json"
    )

    # Actual versus predicted prices.
    figure = plot_actual_vs_predicted(
        y_val,
        val_predictions,
        model_name
    )

    mlflow.log_figure(
        figure,
        "plots/actual_vs_predicted.png"
    )

    plt.close(figure)

    # Residual analysis.
    figure = plot_residuals(
        y_val,
        val_predictions,
        model_name
    )

    mlflow.log_figure(
        figure,
        "plots/residual_analysis.png"
    )

    plt.close(figure)

    # Prediction error distribution.
    figure = plot_error_distribution(
        y_val,
        val_predictions,
        model_name
    )

    mlflow.log_figure(
        figure,
        "plots/error_distribution.png"
    )

    plt.close(figure)


# ============================================================
# 10. TRAIN ONE EXPERIMENT
# ============================================================

def train_single_experiment(
    config,
    X_train,
    y_train,
    X_val,
    y_val,
    preparation_metadata,
    split_hashes,
    batch_id
):

    print_section(
        f"TRAINING: {config['run_name']}"
    )

    print(
        "Model:",
        config["model_type"]
    )

    print(
        "Target transformation:",
        config["target_transform"]
    )

    print(
        "Hyperparameters:",
        json.dumps(
            config["parameters"],
            indent=4
        )
    )

    with mlflow.start_run(
        run_name=config["run_name"]
    ) as run:

        run_id = run.info.run_id

        mlflow.set_tags({
            "project": "StayWise-Airbnb",
            "course": "AML-3303",
            "assessment": "Assessment-3",
            "phase": config.get("phase", "baseline"),
            "batch_id": batch_id,
            "model_family": config["model_type"],
            "target_scale": (
                config["target_transform"]
            ),
            "evaluation_split": "validation"
        })

        log_experiment_parameters(
            config=config,
            preparation_metadata=(
                preparation_metadata
            ),
            X_train=X_train,
            X_val=X_val,
            split_hashes=split_hashes
        )

        pipeline = create_model(
            config=config,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        )

        # ----------------------------------------------------
        # Model training
        # ----------------------------------------------------

        print("\nFitting model pipeline...")

        start = time.perf_counter()

        with threadpool_limits(
            limits=N_JOBS
        ):

            pipeline.fit(
                X_train,
                y_train
            )

        training_seconds = (
            time.perf_counter() - start
        )

        print(
            "Training completed in:",
            round(training_seconds, 2),
            "seconds"
        )

        # ----------------------------------------------------
        # Training predictions
        # ----------------------------------------------------

        train_predictions = pipeline.predict(
            X_train
        )

        # ----------------------------------------------------
        # Validation predictions
        # ----------------------------------------------------

        start = time.perf_counter()

        val_predictions = pipeline.predict(
            X_val
        )

        prediction_seconds = (
            time.perf_counter() - start
        )

        # ----------------------------------------------------
        # Calculate metrics
        # ----------------------------------------------------

        train_metrics = calculate_metrics(
            y_train,
            train_predictions
        )

        val_metrics = calculate_metrics(
            y_val,
            val_predictions
        )

        mlflow.log_metrics({
            f"train_{key}": value
            for key, value in (
                train_metrics.items()
            )
        })

        mlflow.log_metrics({
            f"val_{key}": value
            for key, value in (
                val_metrics.items()
            )
        })

        mlflow.log_metrics({
            "training_seconds": (
                training_seconds
            ),
            "validation_prediction_seconds": (
                prediction_seconds
            ),
            "rmse_generalization_gap": (
                val_metrics["rmse"]
                - train_metrics["rmse"]
            )
        })

        # Log actual transformed feature dimensions.
        transformed_features = (
            pipeline
            .named_steps["preprocessing"]
            .get_feature_names_out()
        )

        mlflow.log_param(
            "transformed_features",
            len(transformed_features)
        )

        print("\nTraining metrics:")

        print(
            json.dumps(
                train_metrics,
                indent=4
            )
        )

        print("\nValidation metrics:")

        print(
            json.dumps(
                val_metrics,
                indent=4
            )
        )

        # ----------------------------------------------------
        # Log artifacts
        # ----------------------------------------------------

        print(
            "\nLogging evaluation artifacts..."
        )

        log_run_artifacts(
            config=config,
            X_val=X_val,
            y_val=y_val,
            val_predictions=val_predictions,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            preparation_metadata=(
                preparation_metadata
            )
        )

        mlflow.log_dict(
            {
                "transformed_feature_names": (
                    transformed_features.tolist()
                )
            },
            "configuration/transformed_features.json"
        )

        # ----------------------------------------------------
        # Log complete trained model
        # ----------------------------------------------------

        print(
            "Logging complete trained model..."
        )

        signature = infer_signature(
            X_train,
            train_predictions
        )

        # Stage only inference source files. Copy contents rather
        # than metadata to avoid OneDrive read-only attributes.
        with tempfile.TemporaryDirectory(
            prefix="airbnb_model_code_"
        ) as staging_directory:

            staged_src = Path(staging_directory) / "src"
            staged_src.mkdir(parents=True, exist_ok=True)

            for filename in (
                "__init__.py",
                "feature_engineering.py",
                "preprocessing.py"
            ):
                source_file = PROJECT_ROOT / "src" / filename
                destination_file = staged_src / filename
                destination_file.write_bytes(source_file.read_bytes())

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                serialization_format="cloudpickle",
                code_paths=[str(staged_src)],
                pip_requirements=get_model_requirements()
            )

        model_uri = model_info.model_uri

        print("Run ID:", run_id)
        print("Model URI:", model_uri)

        # ----------------------------------------------------
        # Save experiment comparison record
        # ----------------------------------------------------

        result = {
            "batch_id": batch_id,
            "run_name": config["run_name"],
            "model_type": config["model_type"],
            "target_transform": (
                config["target_transform"]
            ),
            "run_id": run_id,
            "model_uri": model_uri,
            "training_seconds": (
                training_seconds
            ),
            "prediction_seconds": (
                prediction_seconds
            ),
            "transformed_features": (
                len(transformed_features)
            ),
            "model_parameters": json.dumps(
                config["parameters"],
                sort_keys=True
            ),
            **{
                f"train_{key}": value
                for key, value in (
                    train_metrics.items()
                )
            },
            **{
                f"val_{key}": value
                for key, value in (
                    val_metrics.items()
                )
            }
        }

        return result


# ============================================================
# 11. SAVE MODEL COMPARISON TABLE
# ============================================================

def save_comparison(results):

    comparison = pd.DataFrame(
        results
    )

    comparison = comparison.sort_values(
        ["val_rmse", "val_mae"],
        ascending=True
    ).reset_index(
        drop=True
    )

    comparison.insert(
        0,
        "rank",
        np.arange(
            1,
            len(comparison) + 1
        )
    )

    dummy = comparison.loc[
        comparison["model_type"]
        == "DummyRegressor"
    ]

    if not dummy.empty:

        baseline_rmse = float(
            dummy.iloc[0]["val_rmse"]
        )

        if baseline_rmse > 0:

            comparison[
                "rmse_improvement_vs_dummy_pct"
            ] = (
                (
                    baseline_rmse
                    - comparison["val_rmse"]
                )
                / baseline_rmse
                * 100
            )

    comparison[
        "rmse_generalization_gap"
    ] = (
        comparison["val_rmse"]
        - comparison["train_rmse"]
    )

    path = (
        METRICS_DIR
        / "model_comparison.csv"
    )

    comparison.to_csv(
        path,
        index=False
    )

    return comparison


# ============================================================
# 12. MODEL COMPARISON VISUALIZATIONS
# ============================================================

def generate_comparison_figures(
    comparison
):

    print_section(
        "4. MODEL COMPARISON VISUALIZATIONS"
    )

    labels = comparison["run_name"]

    metric_settings = [
        (
            "val_rmse",
            "Validation RMSE",
            "19_model_comparison_rmse.png"
        ),
        (
            "val_mae",
            "Validation MAE",
            "20_model_comparison_mae.png"
        ),
        (
            "val_r2",
            "Validation R²",
            "21_model_comparison_r2.png"
        ),
        (
            "training_seconds",
            "Training duration (seconds)",
            "22_model_training_duration.png"
        )
    ]

    for metric, label, filename in (
        metric_settings
    ):

        figure, ax = plt.subplots(
            figsize=(12, 8)
        )

        ax.barh(
            labels,
            comparison[metric],
            color="steelblue"
        )

        ax.invert_yaxis()

        ax.set_xlabel(label)

        ax.set_title(
            f"Regression Model Comparison — {label}"
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

        figure.tight_layout()

        path = FIGURES_DIR / filename

        figure.savefig(
            path,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(figure)

        print("Saved:", filename)

    # Training versus validation performance.
    figure, ax = plt.subplots(
        figsize=(15, 8)
    )

    x = np.arange(
        len(comparison)
    )

    width = 0.38

    ax.bar(
        x - width / 2,
        comparison["train_rmse"],
        width,
        label="Training RMSE"
    )

    ax.bar(
        x + width / 2,
        comparison["val_rmse"],
        width,
        label="Validation RMSE"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    ax.set_ylabel("RMSE")

    ax.set_title(
        "Training vs Validation Generalization"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR
        / "23_train_validation_rmse.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(figure)

    # Original versus log-target performance.
    target_comparison = (
        comparison.pivot_table(
            index="model_type",
            columns="target_transform",
            values="val_rmse",
            aggfunc="min"
        )
        .dropna(
            subset=["original", "log1p"],
            how="any"
        )
    )

    if not target_comparison.empty:

        ax = target_comparison.plot(
            kind="bar",
            figsize=(12, 7),
            rot=20
        )

        ax.set_ylabel(
            "Validation RMSE"
        )

        ax.set_title(
            "Original vs Log-Transformed Targets"
        )

        ax.legend(
            title="Target transformation"
        )

        figure = ax.get_figure()

        figure.tight_layout()

        figure.savefig(
            FIGURES_DIR
            / "24_target_transformation_comparison.png",
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(figure)

        target_comparison.to_csv(
            METRICS_DIR
            / "target_transformation_comparison.csv"
        )


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "STAYWISE AIRBNB PRICE PREDICTION "
        "- MODEL DEVELOPMENT"
    )

    overall_start = time.perf_counter()

    batch_id = uuid4().hex

    print("Experiment batch:", batch_id)

    preparation_metadata = (
        load_preparation_metadata()
    )

    (
        X_train,
        y_train,
        X_val,
        y_val
    ) = load_training_data()

    experiment = configure_mlflow()

    split_hashes = {
        "train": file_sha256(
            PROCESSED_DIR / "train.csv"
        ),
        "validation": file_sha256(
            PROCESSED_DIR / "validation.csv"
        )
    }

    configs = get_experiment_configs()

    results = []
    failed_runs = []

    print_section(
        "3. EXECUTE REGRESSION EXPERIMENTS"
    )

    print(
        "Total planned experiments:",
        len(configs)
    )

    for index, config in enumerate(
        configs,
        start=1
    ):

        print(
            f"\nExperiment "
            f"{index}/{len(configs)}"
        )

        try:

            result = train_single_experiment(
                config=config,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                preparation_metadata=(
                    preparation_metadata
                ),
                split_hashes=split_hashes,
                batch_id=batch_id
            )

            results.append(result)

            # Save successful results after every run.
            save_comparison(results)

        except Exception as error:

            failure = {
                "run_name": config["run_name"],
                "error": str(error),
                "traceback": (
                    traceback.format_exc()
                )
            }

            failed_runs.append(failure)

            print(
                "Experiment failed:",
                config["run_name"]
            )

            traceback.print_exc()

            write_json(
                failed_runs,
                METRICS_DIR
                / "failed_experiments.json"
            )

    # Always record the batch's failure status.
    write_json(
        failed_runs,
        METRICS_DIR / "failed_experiments.json"
    )

    if not results:

        raise RuntimeError(
            "All model experiments failed. "
            "Review failed_experiments.json."
        )

    comparison = save_comparison(
        results
    )

    if (
        "original"
        in comparison["target_transform"].values
        and "log1p"
        in comparison["target_transform"].values
    ):

        generate_comparison_figures(
            comparison
        )

    best = comparison.iloc[0]

    overall_seconds = (
        time.perf_counter()
        - overall_start
    )

    summary = {
        "status": (
            "SUCCESS"
            if not failed_runs
            else "PARTIAL_SUCCESS"
        ),
        "batch_id": batch_id,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": (
            experiment.experiment_id
        ),
        "tracking_uri": TRACKING_URI,
        "completed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "planned_experiments": len(configs),
        "successful_experiments": len(results),
        "failed_experiments": len(failed_runs),
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_set_used": False,
        "selection_metric": "val_rmse",
        "dataset_sha256": (
            preparation_metadata[
                "dataset_metadata"
            ]["sha256"]
        ),
        "split_hashes": split_hashes,
        "total_execution_seconds": (
            overall_seconds
        ),
        "best_baseline_model": {
            "run_name": str(best["run_name"]),
            "model_type": str(
                best["model_type"]
            ),
            "target_transform": str(
                best["target_transform"]
            ),
            "run_id": str(best["run_id"]),
            "model_uri": str(
                best["model_uri"]
            ),
            "validation_rmse": float(
                best["val_rmse"]
            ),
            "validation_mae": float(
                best["val_mae"]
            ),
            "validation_r2": float(
                best["val_r2"]
            ),
            "training_rmse": float(
                best["train_rmse"]
            ),
            "parameters": json.loads(
                best["model_parameters"]
            )
        }
    }

    write_json(
        summary,
        METRICS_DIR
        / "model_training_summary.json"
    )

    display_columns = [
        "rank",
        "run_name",
        "train_rmse",
        "val_rmse",
        "val_mae",
        "val_r2",
        "training_seconds"
    ]

    print_section(
        "5. FINAL BASELINE MODEL COMPARISON"
    )

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print_section(
        "6. BEST BASELINE MODEL"
    )

    print(
        json.dumps(
            summary["best_baseline_model"],
            indent=4
        )
    )

    print("\nSuccessful experiments:",
          len(results))

    print("Failed experiments:",
          len(failed_runs))

    print(
        "Total execution time:",
        round(overall_seconds, 2),
        "seconds"
    )

    print("Test dataset accessed: NO")

    print(
        "\nModel comparison saved to:",
        METRICS_DIR
        / "model_comparison.csv"
    )

    print(
        "MLflow experiment:",
        EXPERIMENT_NAME
    )

    print_section(
        "BASELINE MODEL DEVELOPMENT COMPLETE"
    )


def smoke_test():
    """Train, log, reload and verify one model without replacing batch reports."""
    print_section("MLFLOW MODEL LOGGING SMOKE TEST")

    metadata = load_preparation_metadata()
    X_train, y_train, X_val, y_val = load_training_data()
    configure_mlflow()

    split_hashes = {
        "train": file_sha256(PROCESSED_DIR / "train.csv"),
        "validation": file_sha256(PROCESSED_DIR / "validation.csv")
    }

    config = get_experiment_configs()[0].copy()
    config["run_name"] = "00-Logging-Smoke-Test"
    config["phase"] = "smoke_test"

    result = train_single_experiment(
        config=config,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        preparation_metadata=metadata,
        split_hashes=split_hashes,
        batch_id="smoke-" + uuid4().hex
    )

    loaded_model = mlflow.sklearn.load_model(result["model_uri"])
    predictions = loaded_model.predict(X_val.head(5))
    expected = np.full(5, y_train.mean(), dtype=float)

    if not np.isfinite(predictions).all():
        raise ValueError("Reloaded model returned non-finite predictions.")
    np.testing.assert_allclose(predictions, expected, rtol=1e-8, atol=1e-8)

    print_section("MODEL LOGGING TEST PASSED")
    print("Run ID:", result["run_id"])
    print("Model URI:", result["model_uri"])
    print("Reloaded predictions:", predictions)
    print("Comparison reports were not overwritten.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StayWise regression training")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Train, log and reload only the dummy baseline for diagnostics."
    )
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test()
    else:
        main()
