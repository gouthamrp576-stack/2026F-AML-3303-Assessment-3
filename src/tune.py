
"""
Hyperparameter Tuning and Model Selection
=========================================

Project: StayWise Airbnb Price Prediction
Course: AML-3303 - Assessment 3

Responsibilities:
1. Load existing baseline experiment results.
2. Validate dataset provenance and split integrity.
3. Tune the three strongest model families.
4. Log every tuning experiment to MLflow.
5. Compare baseline and tuned models.
6. Select the best model using validation RMSE.

The held-out test dataset is never loaded.
"""

import os
import sys

# Windows console compatibility.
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
import traceback

from uuid import uuid4
from copy import deepcopy
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from mlflow.tracking import MlflowClient

from src.train import (
    METRICS_DIR,
    FIGURES_DIR,
    PROCESSED_DIR,
    TRACKING_URI,
    EXPERIMENT_NAME,
    RANDOM_STATE,
    print_section,
    write_json,
    file_sha256,
    load_preparation_metadata,
    load_training_data,
    configure_mlflow,
    train_single_experiment
)

from src.model_factory import get_experiment_configs


# ============================================================
# 1. TUNING CONFIGURATIONS
# ============================================================

def get_tuning_configs():

    baseline_configs = {
        config["run_name"]: config
        for config in get_experiment_configs()
    }

    configs = []

    def add_config(
        baseline_name,
        new_name,
        parameter_updates
    ):

        config = deepcopy(
            baseline_configs[baseline_name]
        )

        config["run_name"] = new_name

        config["parameters"].update(
            parameter_updates
        )

        configs.append(config)

    # --------------------------------------------------------
    # LIGHTGBM TUNING
    # --------------------------------------------------------

    add_config(
        "12-LightGBM-Log",
        "13-LightGBM-Log-Regularized",
        {
            "n_estimators": 400,
            "learning_rate": 0.035,
            "num_leaves": 15,
            "max_depth": 5,
            "min_child_samples": 30,
            "reg_alpha": 0.5,
            "reg_lambda": 5.0
        }
    )

    add_config(
        "12-LightGBM-Log",
        "14-LightGBM-Log-Slow-Learning",
        {
            "n_estimators": 650,
            "learning_rate": 0.025,
            "num_leaves": 31,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0
        }
    )

    add_config(
        "12-LightGBM-Log",
        "15-LightGBM-Log-Larger-Trees",
        {
            "n_estimators": 350,
            "learning_rate": 0.04,
            "num_leaves": 63,
            "max_depth": 8,
            "min_child_samples": 30,
            "reg_alpha": 0.5,
            "reg_lambda": 5.0,
            "subsample": 0.85,
            "colsample_bytree": 0.85
        }
    )

    # --------------------------------------------------------
    # XGBOOST TUNING
    # --------------------------------------------------------

    add_config(
        "10-XGBoost-Log",
        "16-XGBoost-Log-Shallow",
        {
            "n_estimators": 450,
            "learning_rate": 0.04,
            "max_depth": 3,
            "min_child_weight": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0
        }
    )

    add_config(
        "10-XGBoost-Log",
        "17-XGBoost-Log-Slow-Learning",
        {
            "n_estimators": 650,
            "learning_rate": 0.025,
            "max_depth": 5,
            "min_child_weight": 5,
            "reg_alpha": 0.2,
            "reg_lambda": 2.0
        }
    )

    add_config(
        "10-XGBoost-Log",
        "18-XGBoost-Log-Regularized",
        {
            "n_estimators": 400,
            "learning_rate": 0.04,
            "max_depth": 4,
            "min_child_weight": 10,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "subsample": 0.85,
            "colsample_bytree": 0.85
        }
    )

    # --------------------------------------------------------
    # RIDGE REGRESSION TUNING
    # --------------------------------------------------------

    add_config(
        "04-Ridge-Log",
        "19-Ridge-Log-Alpha-0.1",
        {
            "alpha": 0.1
        }
    )

    add_config(
        "04-Ridge-Log",
        "20-Ridge-Log-Alpha-1",
        {
            "alpha": 1.0
        }
    )

    add_config(
        "04-Ridge-Log",
        "21-Ridge-Log-Alpha-50",
        {
            "alpha": 50.0
        }
    )

    add_config(
        "04-Ridge-Log",
        "22-Ridge-Log-Alpha-100",
        {
            "alpha": 100.0
        }
    )

    return configs


# ============================================================
# 2. LOAD BASELINE RESULTS
# ============================================================

def load_baseline_results():

    comparison_path = (
        METRICS_DIR / "model_comparison.csv"
    )

    summary_path = (
        METRICS_DIR / "model_training_summary.json"
    )

    if not comparison_path.exists():
        raise FileNotFoundError(
            "Baseline comparison report is missing."
        )

    if not summary_path.exists():
        raise FileNotFoundError(
            "Baseline training summary is missing."
        )

    comparison = pd.read_csv(
        comparison_path
    )

    with open(
        summary_path,
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    if summary["status"] != "SUCCESS":
        raise ValueError(
            "Baseline training did not complete successfully."
        )

    if len(comparison) != summary[
        "successful_experiments"
    ]:
        raise ValueError(
            "Baseline report contains an unexpected "
            "number of experiments."
        )

    if set(comparison["batch_id"]) != {
        summary["batch_id"]
    }:
        raise ValueError(
            "Baseline batch IDs are inconsistent."
        )

    if summary["test_set_used"]:
        raise ValueError(
            "The test dataset was unexpectedly used."
        )

    comparison["experiment_phase"] = "baseline"

    print(
        "Successful baseline experiments:",
        len(comparison)
    )

    print(
        "Baseline batch ID:",
        summary["batch_id"]
    )

    print(
        "Best baseline model:",
        summary["best_baseline_model"]["run_name"]
    )

    return comparison, summary


# ============================================================
# 3. VERIFY DATASET PROVENANCE
# ============================================================

def validate_data_provenance(
    baseline_summary,
    preparation_metadata
):

    current_dataset_hash = (
        preparation_metadata[
            "dataset_metadata"
        ]["sha256"]
    )

    if current_dataset_hash != baseline_summary[
        "dataset_sha256"
    ]:
        raise ValueError(
            "Dataset checksum has changed since "
            "baseline model development."
        )

    current_split_hashes = {
        "train": file_sha256(
            PROCESSED_DIR / "train.csv"
        ),
        "validation": file_sha256(
            PROCESSED_DIR / "validation.csv"
        )
    }

    if current_split_hashes != baseline_summary[
        "split_hashes"
    ]:
        raise ValueError(
            "Training or validation data has changed "
            "since baseline model development."
        )

    print("Original dataset checksum verified.")
    print("Training split checksum verified.")
    print("Validation split checksum verified.")
    print("Experiment comparability verified.")

    return current_split_hashes


# ============================================================
# 4. RANK MODEL RESULTS
# ============================================================

def rank_results(dataframe, baseline_rmse):

    results = dataframe.copy()

    results = results.drop(
        columns=["rank"],
        errors="ignore"
    )

    results = results.sort_values(
        ["val_rmse", "val_mae"],
        ascending=True
    ).reset_index(drop=True)

    results.insert(
        0,
        "rank",
        np.arange(1, len(results) + 1)
    )

    results[
        "rmse_improvement_vs_dummy_pct"
    ] = (
        (baseline_rmse - results["val_rmse"])
        / baseline_rmse
        * 100
    )

    results[
        "rmse_generalization_gap"
    ] = (
        results["val_rmse"]
        - results["train_rmse"]
    )

    return results


# ============================================================
# 5. SAVE TUNING AND COMBINED RESULTS
# ============================================================

def save_results(
    baseline_results,
    tuning_results,
    dummy_rmse
):

    tuning_frame = pd.DataFrame(
        tuning_results
    )

    if not tuning_frame.empty:

        tuning_frame[
            "experiment_phase"
        ] = "tuning"

        ranked_tuning = rank_results(
            tuning_frame,
            dummy_rmse
        )

        ranked_tuning.to_csv(
            METRICS_DIR / "tuning_comparison.csv",
            index=False
        )

        combined = pd.concat(
            [
                baseline_results,
                tuning_frame
            ],
            ignore_index=True
        )

    else:

        combined = baseline_results.copy()

        # Remove stale tuning comparison from
        # any unsuccessful previous execution.
        stale_path = (
            METRICS_DIR / "tuning_comparison.csv"
        )

        if stale_path.exists():
            stale_path.unlink()

    ranked_combined = rank_results(
        combined,
        dummy_rmse
    )

    ranked_combined.to_csv(
        METRICS_DIR / "final_model_comparison.csv",
        index=False
    )

    return ranked_combined


# ============================================================
# 6. MODEL COMPARISON FIGURES
# ============================================================

def generate_tuning_figures(comparison):

    print_section(
        "GENERATE FINAL COMPARISON FIGURES"
    )

    colors = [
        "#2E8B57"
        if phase == "tuning"
        else "#4682B4"
        for phase in comparison["experiment_phase"]
    ]

    # --------------------------------------------------------
    # All model validation RMSE values
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(13, 11)
    )

    ax.barh(
        comparison["run_name"],
        comparison["val_rmse"],
        color=colors
    )

    ax.invert_yaxis()

    ax.set_xlabel("Validation RMSE")

    ax.set_title(
        "Final Comparison of All Regression Experiments"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / "25_final_model_comparison_rmse.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Top 10 validation models
    # --------------------------------------------------------

    top = comparison.head(10)

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.barh(
        top["run_name"],
        top["val_rmse"],
        color="steelblue"
    )

    ax.invert_yaxis()

    ax.set_xlabel("Validation RMSE")

    ax.set_title(
        "Top 10 Regression Models"
    )

    for index, value in enumerate(
        top["val_rmse"]
    ):

        ax.text(
            value + 0.3,
            index,
            f"{value:.2f}",
            va="center"
        )

    ax.set_xlim(
        0,
        top["val_rmse"].max() * 1.12
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / "26_top_10_models.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Baseline vs tuned performance by model family
    # --------------------------------------------------------

    selected_families = [
        "LightGBM",
        "XGBoost",
        "Ridge"
    ]

    subset = comparison[
        comparison["model_type"].isin(
            selected_families
        )
    ]

    family_comparison = (
        subset.pivot_table(
            index="model_type",
            columns="experiment_phase",
            values="val_rmse",
            aggfunc="min"
        )
    )

    family_comparison.to_csv(
        METRICS_DIR
        / "baseline_vs_tuned_models.csv"
    )

    if "tuning" in family_comparison.columns:

        ax = family_comparison.plot(
            kind="bar",
            figsize=(10, 6),
            rot=0
        )

        ax.set_ylabel("Validation RMSE")

        ax.set_title(
            "Best Baseline vs Best Tuned Configuration"
        )

        fig = ax.get_figure()

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR
            / "27_baseline_vs_tuned.png",
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    # --------------------------------------------------------
    # RMSE versus MAE
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for phase, group in comparison.groupby(
        "experiment_phase"
    ):

        ax.scatter(
            group["val_mae"],
            group["val_rmse"],
            label=phase.capitalize(),
            s=65,
            alpha=0.8
        )

    winner = comparison.iloc[0]

    ax.annotate(
        winner["run_name"],
        (
            winner["val_mae"],
            winner["val_rmse"]
        ),
        xytext=(10, -15),
        textcoords="offset points",
        fontsize=9
    )

    ax.set_xlabel("Validation MAE")
    ax.set_ylabel("Validation RMSE")

    ax.set_title(
        "Validation RMSE versus MAE"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / "28_model_error_tradeoff.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 7. FINAL MODEL SELECTION
# ============================================================

def select_best_model(
    comparison,
    baseline_summary,
    tuning_batch_id,
    successful_tuning_runs,
    failed_tuning_runs,
    planned_tuning_runs,
    execution_seconds,
    client
):

    print_section(
        "FINAL MODEL SELECTION"
    )

    winner = comparison.iloc[0]

    # Make sure the winning run really completed.
    winning_run = client.get_run(
        str(winner["run_id"])
    )

    if winning_run.info.status != "FINISHED":

        raise RuntimeError(
            "The selected model's MLflow run "
            "is not marked FINISHED."
        )

    best_baseline_rmse = float(
        baseline_summary[
            "best_baseline_model"
        ]["validation_rmse"]
    )

    dummy = comparison.loc[
        comparison["model_type"]
        == "DummyRegressor"
    ].iloc[0]

    dummy_rmse = float(
        dummy["val_rmse"]
    )

    dummy_mae = float(
        dummy["val_mae"]
    )

    winning_rmse = float(
        winner["val_rmse"]
    )

    winning_mae = float(
        winner["val_mae"]
    )

    improvement_vs_best_baseline = (
        (
            best_baseline_rmse - winning_rmse
        )
        / best_baseline_rmse
        * 100
    )

    summary = {
        "status": (
            "SUCCESS"
            if failed_tuning_runs == 0
            else "PARTIAL_SUCCESS"
        ),
        "completed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "tracking_uri": TRACKING_URI,
        "experiment_name": EXPERIMENT_NAME,
        "baseline_batch_id": (
            baseline_summary["batch_id"]
        ),
        "tuning_batch_id": tuning_batch_id,
        "baseline_experiments": int(
            baseline_summary[
                "successful_experiments"
            ]
        ),
        "planned_tuning_experiments": (
            planned_tuning_runs
        ),
        "successful_tuning_experiments": (
            successful_tuning_runs
        ),
        "failed_tuning_experiments": (
            failed_tuning_runs
        ),
        "total_successful_experiments": int(
            len(comparison)
        ),
        "selection_metric": "val_rmse",
        "secondary_selection_metric": "val_mae",
        "random_state": RANDOM_STATE,
        "training_rows": int(
            baseline_summary["training_rows"]
        ),
        "validation_rows": int(
            baseline_summary["validation_rows"]
        ),
        "test_set_used": False,
        "dataset_sha256": (
            baseline_summary["dataset_sha256"]
        ),
        "split_hashes": (
            baseline_summary["split_hashes"]
        ),
        "tuning_execution_seconds": (
            execution_seconds
        ),
        "dummy_baseline": {
            "validation_rmse": dummy_rmse,
            "validation_mae": dummy_mae
        },
        "best_baseline_model": (
            baseline_summary["best_baseline_model"]
        ),
        "selected_model": {
            "run_name": str(
                winner["run_name"]
            ),
            "model_type": str(
                winner["model_type"]
            ),
            "target_transform": str(
                winner["target_transform"]
            ),
            "experiment_phase": str(
                winner["experiment_phase"]
            ),
            "run_id": str(
                winner["run_id"]
            ),
            "model_uri": str(
                winner["model_uri"]
            ),
            "parameters": json.loads(
                winner["model_parameters"]
            ),
            "training_rmse": float(
                winner["train_rmse"]
            ),
            "validation_rmse": winning_rmse,
            "validation_mae": winning_mae,
            "validation_r2": float(
                winner["val_r2"]
            ),
            "validation_rmsle": float(
                winner["val_rmsle_clipped"]
            ),
            "training_seconds": float(
                winner["training_seconds"]
            ),
            "transformed_features": int(
                winner["transformed_features"]
            ),
            "rmse_improvement_vs_dummy_pct": (
                (dummy_rmse - winning_rmse)
                / dummy_rmse
                * 100
            ),
            "mae_improvement_vs_dummy_pct": (
                (dummy_mae - winning_mae)
                / dummy_mae
                * 100
            ),
            "rmse_improvement_vs_best_baseline_pct": (
                improvement_vs_best_baseline
            )
        }
    }

    write_json(
        summary,
        METRICS_DIR
        / "final_model_selection.json"
    )

    # Identify the winning run in MLflow.
    client.set_tag(
        str(winner["run_id"]),
        "selected_for_final_evaluation",
        "true"
    )

    print(
        json.dumps(
            summary["selected_model"],
            indent=4
        )
    )

    print(
        "\nTotal successful experiments:",
        len(comparison)
    )

    print(
        "Best baseline RMSE:",
        round(best_baseline_rmse, 4)
    )

    print(
        "Selected model RMSE:",
        round(winning_rmse, 4)
    )

    print(
        "Improvement over best baseline:",
        round(
            improvement_vs_best_baseline,
            4
        ),
        "%"
    )

    print(
        "Test dataset accessed: NO"
    )

    return summary


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "STAYWISE AIRBNB PRICE PREDICTION "
        "- HYPERPARAMETER TUNING"
    )

    start = time.perf_counter()

    tuning_batch_id = uuid4().hex

    print(
        "Tuning batch ID:",
        tuning_batch_id
    )

    # --------------------------------------------------------
    # Load previous results.
    # --------------------------------------------------------

    baseline_results, baseline_summary = (
        load_baseline_results()
    )

    preparation_metadata = (
        load_preparation_metadata()
    )

    split_hashes = validate_data_provenance(
        baseline_summary,
        preparation_metadata
    )

    # --------------------------------------------------------
    # Load training and validation data only.
    # --------------------------------------------------------

    (
        X_train,
        y_train,
        X_val,
        y_val
    ) = load_training_data()

    configure_mlflow()

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    # Verify all original baseline runs.
    for run_id in baseline_results["run_id"]:

        run = client.get_run(str(run_id))

        if run.info.status != "FINISHED":
            raise RuntimeError(
                f"Baseline run {run_id} is not FINISHED."
            )

    dummy_rmse = float(
        baseline_results.loc[
            baseline_results["model_type"]
            == "DummyRegressor",
            "val_rmse"
        ].iloc[0]
    )

    configs = get_tuning_configs()

    results = []
    failures = []

    # Clear previous tuning results from the local
    # comparison output, without deleting MLflow runs.
    save_results(
        baseline_results,
        results,
        dummy_rmse
    )

    selection_path = (
        METRICS_DIR
        / "final_model_selection.json"
    )

    if selection_path.exists():
        selection_path.unlink()

    print_section(
        "EXECUTE HYPERPARAMETER EXPERIMENTS"
    )

    print(
        "Planned tuning experiments:",
        len(configs)
    )

    # --------------------------------------------------------
    # Execute all tuning experiments.
    # --------------------------------------------------------

    for index, config in enumerate(
        configs,
        start=1
    ):

        print(
            f"\nTuning experiment "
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
                batch_id=tuning_batch_id
            )

        except Exception as error:

            failures.append({
                "run_name": config["run_name"],
                "error": str(error),
                "traceback": (
                    traceback.format_exc()
                )
            })

            print(
                "Tuning experiment failed:",
                config["run_name"]
            )

            traceback.print_exc()

            write_json(
                failures,
                METRICS_DIR
                / "failed_tuning_experiments.json"
            )

            continue

        # Existing training module initially tags
        # runs as baseline. Correct that tag here.
        client.set_tag(
            result["run_id"],
            "phase",
            "tuning"
        )

        result["experiment_phase"] = "tuning"

        results.append(result)

        # Save intermediate results after each run.
        save_results(
            baseline_results,
            results,
            dummy_rmse
        )

    # --------------------------------------------------------
    # Save final reports.
    # --------------------------------------------------------

    write_json(
        failures,
        METRICS_DIR
        / "failed_tuning_experiments.json"
    )

    comparison = save_results(
        baseline_results,
        results,
        dummy_rmse
    )

    generate_tuning_figures(comparison)

    elapsed = time.perf_counter() - start

    summary = select_best_model(
        comparison=comparison,
        baseline_summary=baseline_summary,
        tuning_batch_id=tuning_batch_id,
        successful_tuning_runs=len(results),
        failed_tuning_runs=len(failures),
        planned_tuning_runs=len(configs),
        execution_seconds=elapsed,
        client=client
    )

    print_section(
        "COMPLETE MODEL COMPARISON"
    )

    display_columns = [
        "rank",
        "run_name",
        "experiment_phase",
        "train_rmse",
        "val_rmse",
        "val_mae",
        "val_r2"
    ]

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nSuccessful tuning experiments:",
        len(results)
    )

    print(
        "Failed tuning experiments:",
        len(failures)
    )

    print(
        "Total successful experiments:",
        len(comparison)
    )

    print(
        "Total tuning execution time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "\nSelected model:",
        summary["selected_model"]["run_name"]
    )

    print(
        "Selected model URI:",
        summary["selected_model"]["model_uri"]
    )

    print(
        "\nFinal reports saved to:",
        METRICS_DIR
    )

    print_section(
        "HYPERPARAMETER TUNING COMPLETE"
    )


if __name__ == "__main__":
    main()
