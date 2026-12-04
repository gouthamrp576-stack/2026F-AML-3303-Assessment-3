
"""
Model Factory
=============
Project: StayWise Airbnb Price Prediction

Defines reproducible regression experiment configurations.
Supports original-price and log-transformed-price models.
"""

import numpy as np

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.compose import (
    TransformedTargetRegressor
)

from xgboost import XGBRegressor

from lightgbm import LGBMRegressor

from src.preprocessing import build_model_pipeline


# ============================================================
# 1. EXPERIMENT CONFIGURATIONS
# ============================================================

def get_experiment_configs():

    return [

        # ----------------------------------------------------
        # 01. Dummy baseline
        # ----------------------------------------------------

        {
            "run_name": "01-Dummy-Baseline",
            "model_type": "DummyRegressor",
            "target_transform": "original",
            "parameters": {
                "strategy": "mean"
            }
        },

        # ----------------------------------------------------
        # 02. Linear regression
        # ----------------------------------------------------

        {
            "run_name": "02-Linear-Regression",
            "model_type": "LinearRegression",
            "target_transform": "original",
            "parameters": {
                "fit_intercept": True
            }
        },

        # ----------------------------------------------------
        # 03. Ridge - original target
        # ----------------------------------------------------

        {
            "run_name": "03-Ridge-Original",
            "model_type": "Ridge",
            "target_transform": "original",
            "parameters": {
                "alpha": 10.0
            }
        },

        # ----------------------------------------------------
        # 04. Ridge - log target
        # ----------------------------------------------------

        {
            "run_name": "04-Ridge-Log",
            "model_type": "Ridge",
            "target_transform": "log1p",
            "parameters": {
                "alpha": 10.0
            }
        },

        # ----------------------------------------------------
        # 05. Random forest - original target
        # ----------------------------------------------------

        {
            "run_name": "05-Random-Forest-Original",
            "model_type": "RandomForest",
            "target_transform": "original",
            "parameters": {
                "n_estimators": 150,
                "max_depth": 16,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "max_features": 0.5
            }
        },

        # ----------------------------------------------------
        # 06. Random forest - log target
        # ----------------------------------------------------

        {
            "run_name": "06-Random-Forest-Log",
            "model_type": "RandomForest",
            "target_transform": "log1p",
            "parameters": {
                "n_estimators": 150,
                "max_depth": 16,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "max_features": 0.5
            }
        },

        # ----------------------------------------------------
        # 07. Gradient boosting - original target
        # ----------------------------------------------------

        {
            "run_name": "07-Gradient-Boosting-Original",
            "model_type": "GradientBoosting",
            "target_transform": "original",
            "parameters": {
                "n_estimators": 150,
                "learning_rate": 0.05,
                "max_depth": 3,
                "min_samples_leaf": 5,
                "subsample": 0.8,
                "loss": "squared_error"
            }
        },

        # ----------------------------------------------------
        # 08. Gradient boosting - log target
        # ----------------------------------------------------

        {
            "run_name": "08-Gradient-Boosting-Log",
            "model_type": "GradientBoosting",
            "target_transform": "log1p",
            "parameters": {
                "n_estimators": 150,
                "learning_rate": 0.05,
                "max_depth": 3,
                "min_samples_leaf": 5,
                "subsample": 0.8,
                "loss": "squared_error"
            }
        },

        # ----------------------------------------------------
        # 09. XGBoost - original target
        # ----------------------------------------------------

        {
            "run_name": "09-XGBoost-Original",
            "model_type": "XGBoost",
            "target_transform": "original",
            "parameters": {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 5,
                "min_child_weight": 5,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "objective": "reg:squarederror",
                "tree_method": "hist"
            }
        },

        # ----------------------------------------------------
        # 10. XGBoost - log target
        # ----------------------------------------------------

        {
            "run_name": "10-XGBoost-Log",
            "model_type": "XGBoost",
            "target_transform": "log1p",
            "parameters": {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 5,
                "min_child_weight": 5,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "objective": "reg:squarederror",
                "tree_method": "hist"
            }
        },

        # ----------------------------------------------------
        # 11. LightGBM - original target
        # ----------------------------------------------------

        {
            "run_name": "11-LightGBM-Original",
            "model_type": "LightGBM",
            "target_transform": "original",
            "parameters": {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "max_depth": -1,
                "min_child_samples": 20,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "objective": "regression"
            }
        },

        # ----------------------------------------------------
        # 12. LightGBM - log target
        # ----------------------------------------------------

        {
            "run_name": "12-LightGBM-Log",
            "model_type": "LightGBM",
            "target_transform": "log1p",
            "parameters": {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "max_depth": -1,
                "min_child_samples": 20,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "objective": "regression"
            }
        }
    ]


# ============================================================
# 2. CREATE BASE ESTIMATOR
# ============================================================

def create_estimator(
    model_type,
    parameters,
    random_state=42,
    n_jobs=4
):

    params = parameters.copy()

    if model_type == "DummyRegressor":

        return DummyRegressor(
            **params
        )

    if model_type == "LinearRegression":

        return LinearRegression(
            **params
        )

    if model_type == "Ridge":

        return Ridge(
            **params
        )

    if model_type == "RandomForest":

        return RandomForestRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            **params
        )

    if model_type == "GradientBoosting":

        return GradientBoostingRegressor(
            random_state=random_state,
            **params
        )

    if model_type == "XGBoost":

        return XGBRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            verbosity=0,
            **params
        )

    if model_type == "LightGBM":

        return LGBMRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            verbosity=-1,
            **params
        )

    raise ValueError(
        f"Unsupported model type: {model_type}"
    )


# ============================================================
# 3. TARGET TRANSFORMATION
# ============================================================

def apply_target_transformation(
    estimator,
    target_transform
):

    if target_transform == "original":

        return estimator

    if target_transform == "log1p":

        return TransformedTargetRegressor(
            regressor=estimator,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=True
        )

    raise ValueError(
        f"Unknown target transformation: "
        f"{target_transform}"
    )


# ============================================================
# 4. COMPLETE END-TO-END MODEL PIPELINE
# ============================================================

def create_model(
    config,
    random_state=42,
    n_jobs=4
):

    estimator = create_estimator(
        model_type=config["model_type"],
        parameters=config["parameters"],
        random_state=random_state,
        n_jobs=n_jobs
    )

    estimator = apply_target_transformation(
        estimator,
        config["target_transform"]
    )

    pipeline = build_model_pipeline(
        estimator=estimator,
        scale_numeric=True
    )

    return pipeline
