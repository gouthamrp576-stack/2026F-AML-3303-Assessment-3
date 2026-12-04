
"""
Preprocessing Pipeline
======================
Project: StayWise Airbnb Price Prediction

Creates a reproducible, leakage-safe pipeline containing:
1. Raw feature engineering
2. Training-only outlier clipping
3. Log transformations for skewed predictors
4. Missing-value imputation
5. Numerical scaling
6. Categorical encoding
"""

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)
from sklearn.utils.validation import check_is_fitted

from src.feature_engineering import (
    AirbnbFeatureEngineer,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


# ============================================================
# 1. NUMERICAL FEATURE GROUPS
# ============================================================

SKEWED_NUMERIC_FEATURES = [
    "host_listings_count",
    "minimum_nights",
    "maximum_nights",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "reviews_per_month"
]

REGULAR_NUMERIC_FEATURES = [
    column
    for column in NUMERIC_FEATURES
    if column not in SKEWED_NUMERIC_FEATURES
]


# ============================================================
# 2. TRAINING-ONLY QUANTILE CLIPPER
# ============================================================

class QuantileClipper(
    BaseEstimator,
    TransformerMixin
):
    """
    Learn lower and upper feature boundaries from
    training data and apply them to unseen data.
    """

    def __init__(
        self,
        lower_quantile=0.01,
        upper_quantile=0.99
    ):

        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):

        if not (
            0 <= self.lower_quantile
            < self.upper_quantile <= 1
        ):
            raise ValueError(
                "Invalid quantile configuration."
            )

        values = np.asarray(
            X,
            dtype=float
        )

        self.n_features_in_ = values.shape[1]

        if hasattr(X, "columns"):

            self.feature_names_in_ = np.asarray(
                X.columns,
                dtype=object
            )

        lower_bounds = []
        upper_bounds = []

        for index in range(
            self.n_features_in_
        ):

            column = values[:, index]

            finite = column[
                np.isfinite(column)
            ]

            if finite.size == 0:

                lower_bounds.append(-np.inf)
                upper_bounds.append(np.inf)

            else:

                lower_bounds.append(
                    np.quantile(
                        finite,
                        self.lower_quantile
                    )
                )

                upper_bounds.append(
                    np.quantile(
                        finite,
                        self.upper_quantile
                    )
                )

        self.lower_bounds_ = np.asarray(
            lower_bounds,
            dtype=float
        )

        self.upper_bounds_ = np.asarray(
            upper_bounds,
            dtype=float
        )

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            [
                "lower_bounds_",
                "upper_bounds_"
            ]
        )

        values = np.asarray(
            X,
            dtype=float
        )

        if values.shape[1] != self.n_features_in_:

            raise ValueError(
                "Unexpected number of features."
            )

        return np.clip(
            values,
            self.lower_bounds_,
            self.upper_bounds_
        )

    def get_feature_names_out(
        self,
        input_features=None
    ):

        check_is_fitted(
            self,
            "n_features_in_"
        )

        if input_features is not None:

            return np.asarray(
                input_features,
                dtype=object
            )

        if hasattr(
            self,
            "feature_names_in_"
        ):

            return self.feature_names_in_

        return np.asarray([
            f"x{i}"
            for i in range(
                self.n_features_in_
            )
        ], dtype=object)


# ============================================================
# 3. BUILD COLUMN PREPROCESSOR
# ============================================================

def build_column_preprocessor(
    scale_numeric=True
):

    # --------------------------------------------------------
    # A. Regular numerical features
    # --------------------------------------------------------

    regular_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True
            )
        )
    ]

    if scale_numeric:

        regular_steps.append(
            (
                "scaler",
                StandardScaler()
            )
        )

    regular_numeric_pipeline = Pipeline(
        steps=regular_steps
    )

    # --------------------------------------------------------
    # B. Skewed numerical features
    # --------------------------------------------------------

    skewed_steps = [
        (
            "clipper",
            QuantileClipper(
                lower_quantile=0.01,
                upper_quantile=0.99
            )
        ),
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True
            )
        )
    ]

    if scale_numeric:

        skewed_steps.append(
            (
                "scaler",
                StandardScaler()
            )
        )

    skewed_numeric_pipeline = Pipeline(
        steps=skewed_steps
    )

    # --------------------------------------------------------
    # C. Categorical features
    # --------------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__",
                    keep_empty_features=True
                )
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                    dtype=np.float64
                )
            )
        ]
    )

    # --------------------------------------------------------
    # D. Combine numerical and categorical transformations
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                regular_numeric_pipeline,
                REGULAR_NUMERIC_FEATURES
            ),
            (
                "skewed",
                skewed_numeric_pipeline,
                SKEWED_NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop",
        verbose_feature_names_out=True,
        sparse_threshold=0.0
    )

    return preprocessor


# ============================================================
# 4. COMPLETE PREPROCESSING PIPELINE
# ============================================================

def build_preprocessing_pipeline(
    scale_numeric=True
):
    """
    Return a fresh, unfitted preprocessing pipeline.

    Feature engineering is performed on raw listing inputs.
    Learned transformations are fitted on training data only.
    """

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                AirbnbFeatureEngineer()
            ),
            (
                "column_preprocessing",
                build_column_preprocessor(
                    scale_numeric=scale_numeric
                )
            )
        ]
    )


# ============================================================
# 5. COMPLETE MODEL PIPELINE
# ============================================================

def build_model_pipeline(
    estimator,
    scale_numeric=True
):
    """
    Combine preprocessing and a regression estimator.

    The returned object can be trained, evaluated and
    registered as one complete MLflow model.
    """

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_preprocessing_pipeline(
                    scale_numeric=scale_numeric
                )
            ),
            (
                "regressor",
                estimator
            )
        ]
    )
