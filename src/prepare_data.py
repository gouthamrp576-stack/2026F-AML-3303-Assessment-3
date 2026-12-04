
"""
Data Preparation
================
Project: StayWise Airbnb Price Prediction

Responsibilities:
1. Load the complete dataset from AWS S3.
2. Validate and clean target prices.
3. Remove duplicate listing identifiers.
4. Select approved model inputs.
5. Create host-grouped train/validation/test datasets.
6. Validate the feature engineering pipeline.
7. Fit preprocessing on training data only.
8. Save reproducible datasets and quality reports.
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

from src.data_ingestion import load_dataset_from_s3

from src.feature_engineering import (
    RAW_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    IDENTIFIER_COLUMNS,
    AirbnbFeatureEngineer
)

from src.preprocessing import (
    build_preprocessing_pipeline,
    SKEWED_NUMERIC_FEATURES
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

METRICS_DIR = (
    PROJECT_ROOT / "reports" / "metrics"
)

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = int(
    os.getenv("RANDOM_STATE", "42")
)

TARGET_COLUMN = "price"

TRAIN_SIZE = 0.70

VALIDATION_SIZE = 0.15

TEST_SIZE = 0.15

logger = logging.getLogger(__name__)


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def write_json(data, filename):

    path = METRICS_DIR / filename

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

    print("Saved:", path.name)


def convert_target(series):

    cleaned = (
        series.astype("string")
        .str.replace(
            r"[$,\s]",
            "",
            regex=True
        )
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce"
    ).astype(float)


# ============================================================
# 3. DATA CLEANING
# ============================================================

def clean_dataset(raw_dataframe):

    print_section("1. DATA CLEANING")

    dataframe = raw_dataframe.copy()

    required_columns = (
        RAW_FEATURES
        + [
            TARGET_COLUMN,
            "id",
            "host_id"
        ]
    )

    missing_required = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_required:

        raise ValueError(
            "Required dataset columns are missing: "
            + str(missing_required)
        )

    initial_rows = len(dataframe)

    # Remove exact duplicate records.
    exact_duplicates = int(
        dataframe.duplicated().sum()
    )

    dataframe = dataframe.drop_duplicates().copy()

    # Remove missing listing identifiers.
    missing_listing_ids = int(
        dataframe["id"].isna().sum()
    )

    dataframe = dataframe.loc[
        dataframe["id"].notna()
    ].copy()

    # Validate unique listing identifiers.
    duplicate_listing_ids = int(
        dataframe["id"].duplicated().sum()
    )

    if duplicate_listing_ids:

        # Conflicting records should be investigated
        # rather than arbitrarily choosing a price.
        raise ValueError(
            f"Found {duplicate_listing_ids} repeated "
            "listing identifiers after removing exact "
            "duplicates. Investigate before continuing."
        )

    # Grouped splitting requires host identifiers.
    missing_host_ids = int(
        dataframe["host_id"].isna().sum()
    )

    dataframe = dataframe.loc[
        dataframe["host_id"].notna()
    ].copy()

    # Convert target prices.
    original_price = dataframe[TARGET_COLUMN].copy()

    prices = convert_target(original_price)

    finite_mask = pd.Series(
        np.isfinite(prices),
        index=prices.index
    )

    valid_mask = (
        prices.notna()
        & finite_mask
        & prices.gt(0)
    )

    target_missing = int(
        original_price.isna().sum()
    )

    unparseable_prices = int(
        (
            original_price.notna()
            & prices.isna()
        ).sum()
    )

    non_finite_prices = int(
        (
            prices.notna()
            & ~finite_mask
        ).sum()
    )

    zero_prices = int(
        prices.eq(0).sum()
    )

    negative_prices = int(
        (
            prices.lt(0)
            & finite_mask
        ).sum()
    )

    invalid_target_rows = int(
        (~valid_mask).sum()
    )

    dataframe[TARGET_COLUMN] = prices

    dataframe = dataframe.loc[
        valid_mask
    ].copy()

    if dataframe.empty:

        raise ValueError(
            "No valid target rows remain."
        )

    # Store identifiers as strings to preserve
    # the original large integer IDs.
    dataframe["id"] = (
        dataframe["id"].astype(str)
    )

    dataframe["host_id"] = (
        dataframe["host_id"].astype(str)
    )

    # Keep only approved inputs, target and
    # identifiers used for grouping and auditing.
    selected_columns = (
        [
            "id",
            "host_id",
            TARGET_COLUMN
        ]
        + RAW_FEATURES
    )

    excluded_columns = [
        column
        for column in raw_dataframe.columns
        if column not in selected_columns
    ]

    cleaned = dataframe[
        selected_columns
    ].reset_index(drop=True)

    report = {
        "original_rows": int(initial_rows),
        "original_columns": int(
            raw_dataframe.shape[1]
        ),
        "exact_duplicate_rows_removed": (
            exact_duplicates
        ),
        "missing_listing_ids_removed": (
            missing_listing_ids
        ),
        "duplicate_listing_ids": (
            duplicate_listing_ids
        ),
        "missing_host_ids_removed": (
            missing_host_ids
        ),
        "missing_target_prices": target_missing,
        "unparseable_target_prices": (
            unparseable_prices
        ),
        "non_finite_target_prices": (
            non_finite_prices
        ),
        "zero_target_prices": zero_prices,
        "negative_target_prices": negative_prices,
        "invalid_target_rows_removed": (
            invalid_target_rows
        ),
        "final_rows": int(len(cleaned)),
        "total_rows_removed": int(
            initial_rows - len(cleaned)
        ),
        "retained_percentage": float(
            len(cleaned) / initial_rows * 100
        ),
        "raw_model_input_features": len(
            RAW_FEATURES
        ),
        "excluded_raw_columns": len(
            excluded_columns
        ),
        "excluded_column_names": excluded_columns,
        "positive_price_outliers_removed": 0,
        "target_outlier_strategy": (
            "Preserve valid positive prices. "
            "Compare raw and log-transformed "
            "targets during model development."
        )
    }

    print(json.dumps(report, indent=4))

    write_json(
        report,
        "data_cleaning_summary.json"
    )

    return cleaned, report


# ============================================================
# 4. FEATURE LEAKAGE VALIDATION
# ============================================================

def validate_feature_selection(dataframe):

    print_section("2. FEATURE LEAKAGE VALIDATION")

    forbidden_features = set(
        LEAKAGE_COLUMNS
        + IDENTIFIER_COLUMNS
    )

    overlap = (
        set(RAW_FEATURES)
        & forbidden_features
    )

    if overlap:

        raise AssertionError(
            f"Forbidden model inputs: {overlap}"
        )

    if len(RAW_FEATURES) != len(set(RAW_FEATURES)):

        raise AssertionError(
            "Duplicate approved feature names."
        )

    X = dataframe[RAW_FEATURES]

    y = dataframe[TARGET_COLUMN]

    assert TARGET_COLUMN not in X.columns

    assert "host_id" not in X.columns

    assert "id" not in X.columns

    assert len(X) == len(y)

    assert y.notna().all()

    assert np.isfinite(y).all()

    assert y.gt(0).all()

    print("Approved raw model features:", X.shape[1])

    print("Target leakage columns excluded: YES")
    print("Listing identifiers excluded: YES")
    print("Host identifiers excluded: YES")

    print("\nApproved feature names:")

    for index, column in enumerate(
        RAW_FEATURES,
        start=1
    ):

        print(f"{index:02d}. {column}")

    return X, y


# ============================================================
# 5. HOST-GROUPED SPLITTING
# ============================================================

def create_grouped_splits(dataframe):

    print_section("3. HOST-GROUPED DATA SPLITTING")

    # First split: approximately 70% training,
    # 30% validation plus testing.
    first_splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE
    )

    train_indices, temporary_indices = next(
        first_splitter.split(
            dataframe,
            groups=dataframe["host_id"]
        )
    )

    train = dataframe.iloc[
        train_indices
    ].copy()

    temporary = dataframe.iloc[
        temporary_indices
    ].copy()

    # Second split: divide the remaining hosts
    # into approximately equal validation/test groups.
    relative_validation_size = (
        VALIDATION_SIZE
        / (VALIDATION_SIZE + TEST_SIZE)
    )

    second_splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=relative_validation_size,
        random_state=RANDOM_STATE
    )

    val_indices, test_indices = next(
        second_splitter.split(
            temporary,
            groups=temporary["host_id"]
        )
    )

    validation = temporary.iloc[
        val_indices
    ].copy()

    test = temporary.iloc[
        test_indices
    ].copy()

    train = train.reset_index(drop=True)

    validation = validation.reset_index(drop=True)

    test = test.reset_index(drop=True)

    # --------------------------------------------------------
    # Host overlap validation
    # --------------------------------------------------------

    train_hosts = set(train["host_id"])

    val_hosts = set(validation["host_id"])

    test_hosts = set(test["host_id"])

    train_val_overlap = (
        train_hosts & val_hosts
    )

    train_test_overlap = (
        train_hosts & test_hosts
    )

    val_test_overlap = (
        val_hosts & test_hosts
    )

    assert len(train_val_overlap) == 0

    assert len(train_test_overlap) == 0

    assert len(val_test_overlap) == 0

    # --------------------------------------------------------
    # Listing overlap validation
    # --------------------------------------------------------

    train_ids = set(train["id"])

    val_ids = set(validation["id"])

    test_ids = set(test["id"])

    assert not train_ids.intersection(val_ids)

    assert not train_ids.intersection(test_ids)

    assert not val_ids.intersection(test_ids)

    assert (
        len(train)
        + len(validation)
        + len(test)
        == len(dataframe)
    )

    # --------------------------------------------------------
    # Split statistics
    # --------------------------------------------------------

    total_rows = len(dataframe)

    split_records = []

    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:

        split_records.append({
            "split": name,
            "rows": int(len(split)),
            "row_percentage": round(
                len(split) / total_rows * 100,
                4
            ),
            "unique_hosts": int(
                split["host_id"].nunique()
            ),
            "raw_features": len(RAW_FEATURES)
        })

    report = {
        "random_state": RANDOM_STATE,
        "split_method": "GroupShuffleSplit",
        "group_column": "host_id",
        "total_rows": int(total_rows),
        "total_unique_hosts": int(
            dataframe["host_id"].nunique()
        ),
        "requested_proportions": {
            "train": TRAIN_SIZE,
            "validation": VALIDATION_SIZE,
            "test": TEST_SIZE
        },
        "splits": split_records,
        "host_overlap": {
            "train_validation": len(
                train_val_overlap
            ),
            "train_test": len(
                train_test_overlap
            ),
            "validation_test": len(
                val_test_overlap
            )
        },
        "listing_id_overlap": 0,
        "all_valid_rows_preserved": True
    }

    split_table = pd.DataFrame(
        split_records
    )

    print(split_table.to_string(index=False))

    print("\nHost overlap:")
    print("Train vs validation: 0")
    print("Train vs test: 0")
    print("Validation vs test: 0")

    print("\nListing ID overlap: 0")

    split_table.to_csv(
        METRICS_DIR / "data_split_summary.csv",
        index=False
    )

    write_json(
        report,
        "data_split_summary.json"
    )

    return train, validation, test, report


# ============================================================
# 6. SAVE REPRODUCIBLE DATASETS
# ============================================================

def save_datasets(
    cleaned,
    train,
    validation,
    test
):

    print_section("4. SAVE PREPARED DATASETS")

    datasets = {
        "cleaned_listings.csv": cleaned,
        "train.csv": train,
        "validation.csv": validation,
        "test.csv": test
    }

    for filename, dataframe in datasets.items():

        path = PROCESSED_DIR / filename

        dataframe.to_csv(
            path,
            index=False
        )

        print(
            filename,
            "| Shape:", dataframe.shape,
            "| Size:", f"{path.stat().st_size:,}",
            "bytes"
        )

    # Keep the exact listing-to-split assignment.
    manifest_frames = []

    for name, dataframe in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:

        manifest = dataframe[
            ["id", "host_id"]
        ].copy()

        manifest["split"] = name

        manifest_frames.append(manifest)

    split_manifest = pd.concat(
        manifest_frames,
        ignore_index=True
    )

    split_manifest.to_csv(
        PROCESSED_DIR / "split_manifest.csv",
        index=False
    )

    print("Saved: split_manifest.csv")


# ============================================================
# 7. FEATURE ENGINEERING VALIDATION
# ============================================================

def validate_feature_engineering(
    train,
    validation
):

    print_section("5. FEATURE ENGINEERING VALIDATION")

    engineer = AirbnbFeatureEngineer()

    X_train = train[RAW_FEATURES]

    X_validation = validation[RAW_FEATURES]

    engineered_train = engineer.fit_transform(
        X_train
    )

    engineered_validation = engineer.transform(
        X_validation
    )

    assert list(
        engineered_train.columns
    ) == MODEL_FEATURES

    assert list(
        engineered_validation.columns
    ) == MODEL_FEATURES

    assert len(engineered_train) == len(train)

    assert len(
        engineered_validation
    ) == len(validation)

    assert not (
        set(engineered_train.columns)
        & set(LEAKAGE_COLUMNS)
    )

    numeric_values = (
        engineered_train[NUMERIC_FEATURES]
        .to_numpy(dtype=float)
    )

    assert not np.isinf(
        numeric_values
    ).any()

    print(
        "Raw training input shape:",
        X_train.shape
    )

    print(
        "Engineered training shape:",
        engineered_train.shape
    )

    print(
        "Engineered validation shape:",
        engineered_validation.shape
    )

    print(
        "\nNumerical features:",
        len(NUMERIC_FEATURES)
    )

    print(
        "Categorical features:",
        len(CATEGORICAL_FEATURES)
    )

    print(
        "Total engineered features:",
        len(MODEL_FEATURES)
    )

    # Training-set feature profile.
    profile = pd.DataFrame({
        "feature": engineered_train.columns,
        "dtype": (
            engineered_train.dtypes
            .astype(str)
            .values
        ),
        "non_null_count": (
            engineered_train.notna()
            .sum()
            .values
        ),
        "missing_count": (
            engineered_train.isna()
            .sum()
            .values
        ),
        "missing_percentage": (
            engineered_train.isna()
            .mean()
            .values * 100
        ),
        "unique_values": (
            engineered_train.nunique()
            .values
        )
    })

    profile.to_csv(
        METRICS_DIR
        / "engineered_feature_profile.csv",
        index=False
    )

    print("\nComplete engineered feature profile:")

    print(
        profile.round(4).to_string(
            index=False
        )
    )

    # Amenity prevalence among training examples.
    amenity_columns = [
        column
        for column in engineered_train.columns
        if column.startswith("has_")
        and column != "has_reviews"
    ]

    prevalence = []

    for column in amenity_columns:

        known = engineered_train[column].notna()

        percentage = (
            float(
                engineered_train[column]
                .mean() * 100
            )
            if known.any()
            else None
        )

        prevalence.append({
            "feature": column,
            "positive_count": int(
                engineered_train[column].eq(1).sum()
            ),
            "known_count": int(known.sum()),
            "percentage_among_known": percentage
        })

    pd.DataFrame(prevalence).to_csv(
        METRICS_DIR
        / "engineered_amenity_prevalence.csv",
        index=False
    )

    report = {
        "raw_input_features": len(
            RAW_FEATURES
        ),
        "engineered_numerical_features": len(
            NUMERIC_FEATURES
        ),
        "engineered_categorical_features": len(
            CATEGORICAL_FEATURES
        ),
        "total_engineered_features": len(
            MODEL_FEATURES
        ),
        "training_rows": int(
            len(engineered_train)
        ),
        "validation_rows": int(
            len(engineered_validation)
        ),
        "training_bathroom_count_recovered": int(
            engineered_train["bathroom_count"]
            .notna()
            .sum()
        ),
        "training_missing_bathroom_count": int(
            engineered_train["bathroom_count"]
            .isna()
            .sum()
        ),
        "training_amenities_parsed": int(
            engineered_train["amenities_count"]
            .notna()
            .sum()
        ),
        "training_no_review_listings": int(
            engineered_train["has_reviews"]
            .eq(0)
            .sum()
        ),
        "training_unlimited_stay_sentinels": int(
            engineered_train[
                "maximum_nights_unlimited"
            ].eq(1).sum()
        ),
        "feature_names": MODEL_FEATURES
    }

    write_json(
        report,
        "feature_engineering_summary.json"
    )

    return report


# ============================================================
# 8. COMPLETE PREPROCESSING VALIDATION
# ============================================================

def validate_preprocessing(
    train,
    validation,
    test
):

    print_section("6. PREPROCESSING PIPELINE VALIDATION")

    X_train = train[RAW_FEATURES]

    X_validation = validation[RAW_FEATURES]

    X_test = test[RAW_FEATURES]

    y_train = train[TARGET_COLUMN]

    # Create a fresh preprocessing pipeline.
    preprocessor = build_preprocessing_pipeline(
        scale_numeric=True
    )

    # Fit exclusively on training inputs.
    train_transformed = (
        preprocessor.fit_transform(X_train)
    )

    # Validation and test only use transform().
    validation_transformed = (
        preprocessor.transform(X_validation)
    )

    test_transformed = (
        preprocessor.transform(X_test)
    )

    # --------------------------------------------------------
    # Data quality assertions
    # --------------------------------------------------------

    assert np.isfinite(
        train_transformed
    ).all()

    assert np.isfinite(
        validation_transformed
    ).all()

    assert np.isfinite(
        test_transformed
    ).all()

    assert (
        train_transformed.shape[1]
        == validation_transformed.shape[1]
        == test_transformed.shape[1]
    )

    assert (
        train_transformed.shape[0]
        == len(train)
    )

    assert (
        validation_transformed.shape[0]
        == len(validation)
    )

    assert (
        test_transformed.shape[0]
        == len(test)
    )

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    assert len(feature_names) == (
        train_transformed.shape[1]
    )

    print("Transformed training shape:",
          train_transformed.shape)

    print("Transformed validation shape:",
          validation_transformed.shape)

    print("Transformed testing shape:",
          test_transformed.shape)

    print("\nRemaining missing values: 0")
    print("Remaining infinite values: 0")
    print("Consistent feature dimensions: YES")
    print("Preprocessing fitted on training only: YES")

    # --------------------------------------------------------
    # Extract learned preprocessing parameters
    # --------------------------------------------------------

    column_preprocessor = (
        preprocessor.named_steps[
            "column_preprocessing"
        ]
    )

    skewed_pipeline = (
        column_preprocessor
        .named_transformers_["skewed"]
    )

    clipper = skewed_pipeline.named_steps[
        "clipper"
    ]

    clipping_report = []

    for column, lower, upper in zip(
        SKEWED_NUMERIC_FEATURES,
        clipper.lower_bounds_,
        clipper.upper_bounds_
    ):

        clipping_report.append({
            "feature": column,
            "lower_quantile": (
                clipper.lower_quantile
            ),
            "upper_quantile": (
                clipper.upper_quantile
            ),
            "lower_bound": (
                float(lower)
                if np.isfinite(lower)
                else None
            ),
            "upper_bound": (
                float(upper)
                if np.isfinite(upper)
                else None
            )
        })

    pd.DataFrame(
        clipping_report
    ).to_csv(
        METRICS_DIR
        / "training_clipping_boundaries.csv",
        index=False
    )

    print("\nTraining-only clipping boundaries:")

    print(
        pd.DataFrame(clipping_report)
        .to_string(index=False)
    )

    # Save transformed feature names.
    pd.DataFrame({
        "feature_index": range(
            len(feature_names)
        ),
        "feature_name": feature_names
    }).to_csv(
        METRICS_DIR
        / "transformed_feature_names.csv",
        index=False
    )

    # --------------------------------------------------------
    # Training-only target outlier analysis
    # --------------------------------------------------------

    q1 = float(y_train.quantile(0.25))

    q3 = float(y_train.quantile(0.75))

    iqr = q3 - q1

    upper_bound = q3 + 1.5 * iqr

    lower_bound = q1 - 1.5 * iqr

    outlier_count = int(
        (
            y_train.gt(upper_bound)
            | y_train.lt(lower_bound)
        ).sum()
    )

    training_target_report = {
        "rows": int(len(y_train)),
        "minimum": float(y_train.min()),
        "maximum": float(y_train.max()),
        "mean": float(y_train.mean()),
        "median": float(y_train.median()),
        "standard_deviation": float(
            y_train.std()
        ),
        "raw_price_skewness": float(
            y_train.skew()
        ),
        "log_price_skewness": float(
            np.log1p(y_train).skew()
        ),
        "iqr_lower_bound": lower_bound,
        "iqr_upper_bound": upper_bound,
        "iqr_outlier_candidates": outlier_count,
        "valid_positive_outliers_removed": 0
    }

    write_json(
        training_target_report,
        "training_target_analysis.json"
    )

    report = {
        "training_raw_shape": list(
            X_train.shape
        ),
        "validation_raw_shape": list(
            X_validation.shape
        ),
        "testing_raw_shape": list(
            X_test.shape
        ),
        "training_transformed_shape": list(
            train_transformed.shape
        ),
        "validation_transformed_shape": list(
            validation_transformed.shape
        ),
        "testing_transformed_shape": list(
            test_transformed.shape
        ),
        "total_transformed_features": int(
            len(feature_names)
        ),
        "remaining_training_missing_values": int(
            np.isnan(train_transformed).sum()
        ),
        "remaining_validation_missing_values": int(
            np.isnan(validation_transformed).sum()
        ),
        "remaining_testing_missing_values": int(
            np.isnan(test_transformed).sum()
        ),
        "all_outputs_finite": True,
        "consistent_feature_dimensions": True,
        "preprocessing_fit_data": "training_only",
        "numeric_imputation": "median",
        "missing_indicators": True,
        "numeric_scaling": "StandardScaler",
        "categorical_encoding": "OneHotEncoder",
        "minimum_category_frequency": 10,
        "unknown_category_handling": (
            "infrequent_if_exist"
        ),
        "predictor_outlier_handling": (
            "Training-only quantile clipping "
            "and log1p transformation for "
            "selected skewed numerical features"
        ),
        "clipping_boundaries": clipping_report
    }

    write_json(
        report,
        "preprocessing_summary.json"
    )

    return report


# ============================================================
# 9. DATASET LOADING FOR FUTURE TRAINING
# ============================================================

def load_prepared_split(split_name):
    """
    Load a saved raw-feature split for model training.

    The regression pipeline will perform feature
    engineering and preprocessing internally.
    """

    if split_name not in {
        "train",
        "validation",
        "test"
    }:

        raise ValueError(
            f"Unknown split: {split_name}"
        )

    path = (
        PROCESSED_DIR
        / f"{split_name}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Prepared split not found: {path}. "
            "Run python -m src.prepare_data first."
        )

    dataframe = pd.read_csv(
        path,
        dtype={
            "id": "string",
            "host_id": "string"
        },
        low_memory=False
    )

    X = dataframe[RAW_FEATURES].copy()

    y = pd.to_numeric(
        dataframe[TARGET_COLUMN],
        errors="raise"
    ).astype(float)

    groups = dataframe["host_id"].copy()

    return X, y, groups


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "STAYWISE AIRBNB PRICE PREDICTION "
        "- DATA PREPARATION"
    )

    raw_dataframe, metadata = (
        load_dataset_from_s3()
    )

    print("Original dataset shape:",
          raw_dataframe.shape)

    print("Dataset SHA-256:",
          metadata["sha256"])

    cleaned, cleaning_report = clean_dataset(
        raw_dataframe
    )

    validate_feature_selection(cleaned)

    (
        train,
        validation,
        test,
        split_report
    ) = create_grouped_splits(cleaned)

    save_datasets(
        cleaned,
        train,
        validation,
        test
    )

    feature_report = (
        validate_feature_engineering(
            train,
            validation
        )
    )

    preprocessing_report = (
        validate_preprocessing(
            train,
            validation,
            test
        )
    )

    # Verify that the serialized splits can be
    # loaded correctly for the modelling stage.
    for name, original in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:

        X, y, groups = load_prepared_split(
            name
        )

        assert len(X) == len(original)

        assert np.allclose(
            y.to_numpy(),
            original[TARGET_COLUMN].to_numpy(),
            rtol=0,
            atol=1e-9
        )

        assert groups.astype(str).tolist() == (
            original["host_id"].astype(str).tolist()
        )

    final_report = {
        "status": "SUCCESS",
        "dataset_metadata": metadata,
        "data_cleaning": cleaning_report,
        "data_splitting": split_report,
        "feature_engineering": feature_report,
        "preprocessing": preprocessing_report
    }

    write_json(
        final_report,
        "data_preparation_summary.json"
    )

    print_section(
        "DATA PREPARATION COMPLETED SUCCESSFULLY"
    )

    print("Original listings:", len(raw_dataframe))
    print("Final valid listings:", len(cleaned))

    print("\nTrain:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    print(
        "\nApproved raw features:",
        len(RAW_FEATURES)
    )

    print(
        "Engineered features:",
        len(MODEL_FEATURES)
    )

    print(
        "Final transformed features:",
        preprocessing_report[
            "total_transformed_features"
        ]
    )

    print("\nHost overlap: 0")
    print("Listing overlap: 0")
    print("Forbidden model inputs: 0")

    print(
        "\nDatasets saved to:",
        PROCESSED_DIR
    )

    print(
        "Reports saved to:",
        METRICS_DIR
    )

    print(
        "\nThe dataset is ready "
        "for regression model training."
    )


if __name__ == "__main__":
    main()
