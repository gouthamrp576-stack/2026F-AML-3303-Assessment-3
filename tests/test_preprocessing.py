
"""
Automated tests for the Airbnb preprocessing pipeline.
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    AirbnbFeatureEngineer,
    parse_bathroom_count,
    parse_amenities,
    haversine_distance,
    RAW_FEATURES,
    MODEL_FEATURES,
    LEAKAGE_COLUMNS,
    IDENTIFIER_COLUMNS
)

from src.preprocessing import (
    QuantileClipper,
    build_preprocessing_pipeline
)

from src.prepare_data import (
    convert_target,
    create_grouped_splits
)


# ============================================================
# 1. BATHROOM PARSING
# ============================================================

@pytest.mark.parametrize(
    "raw_value, expected",
    [
        ("1 bath", 1.0),
        ("2 baths", 2.0),
        ("1 private bath", 1.0),
        ("1 shared bath", 1.0),
        ("1.5 baths", 1.5),
        ("Shared half-bath", 0.5),
        ("Private half-bath", 0.5),
        ("Half-bath", 0.5),
        ("0 baths", 0.0)
    ]
)
def test_bathroom_count(
    raw_value,
    expected
):

    assert parse_bathroom_count(
        raw_value
    ) == expected


def test_missing_bathroom():

    assert np.isnan(
        parse_bathroom_count(np.nan)
    )


# ============================================================
# 2. AMENITIES PARSING
# ============================================================

def test_json_amenities():

    result = parse_amenities(
        '["Wifi", "Kitchen", "Heating"]'
    )

    assert set(result) == {
        "wifi",
        "kitchen",
        "heating"
    }


def test_amenity_deduplication():

    result = parse_amenities(
        '["Wifi", "Wifi", "Kitchen"]'
    )

    assert len(result) == 2


def test_invalid_amenities():

    assert parse_amenities(
        "invalid list"
    ) is None


# ============================================================
# 3. TARGET PRICE CONVERSION
# ============================================================

def test_target_conversion():

    values = pd.Series([
        "$54.26",
        "$1,250.00",
        "$0.00",
        "invalid",
        None
    ])

    result = convert_target(values)

    assert result.iloc[0] == 54.26
    assert result.iloc[1] == 1250.00
    assert result.iloc[2] == 0.00

    assert np.isnan(result.iloc[3])
    assert np.isnan(result.iloc[4])


# ============================================================
# 4. LEAKAGE PROTECTION
# ============================================================

def test_no_forbidden_raw_features():

    forbidden = set(
        LEAKAGE_COLUMNS
        + IDENTIFIER_COLUMNS
    )

    assert not (
        set(RAW_FEATURES) & forbidden
    )


def test_no_forbidden_engineered_features():

    assert not (
        set(MODEL_FEATURES)
        & set(LEAKAGE_COLUMNS)
    )


# ============================================================
# 5. GEOGRAPHIC DISTANCE
# ============================================================

def test_reference_location_distance():

    distance = haversine_distance(
        43.6426,
        -79.3871
    )

    assert np.isclose(
        distance,
        0.0
    )


# ============================================================
# 6. SYNTHETIC LISTING FIXTURE
# ============================================================

@pytest.fixture
def sample_listing():

    return pd.DataFrame([{
        "latitude": 43.65,
        "longitude": -79.38,
        "neighbourhood_cleansed": "Downtown",
        "property_type": "Entire apartment",
        "room_type": "Entire home/apt",
        "accommodates": 4,
        "bedrooms": 2,
        "beds": 2,
        "bathrooms_text": "1.5 baths",
        "amenities": (
            '["Wifi", "Kitchen", '
            '"Free parking on premises", '
            '"Central heating", "Hair dryer", '
            '"Pool table"]'
        ),
        "hosts_time_as_user_years": 5,
        "hosts_time_as_user_months": 3,
        "hosts_time_as_host_years": 2,
        "hosts_time_as_host_months": 6,
        "host_is_superhost": "t",
        "host_identity_verified": "t",
        "host_has_profile_pic": "t",
        "host_listings_count": 1,
        "minimum_nights": 2,
        "maximum_nights": 2147483647,
        "number_of_reviews": 0,
        "number_of_reviews_ltm": 0,
        "number_of_reviews_l30d": 0,
        "reviews_per_month": np.nan,
        "review_scores_rating": np.nan
    }])


# ============================================================
# 7. ENGINEERED FEATURE VALIDATION
# ============================================================

def test_feature_engineering(
    sample_listing
):

    result = (
        AirbnbFeatureEngineer()
        .fit_transform(sample_listing)
    )

    assert result.iloc[0][
        "bathroom_count"
    ] == 1.5

    assert result.iloc[0][
        "amenities_count"
    ] == 6

    assert result.iloc[0][
        "has_wifi"
    ] == 1

    assert result.iloc[0][
        "has_free_parking"
    ] == 1

    assert result.iloc[0][
        "has_heating"
    ] == 1

    # Hair dryer is not a clothes dryer.
    assert result.iloc[0][
        "has_dryer"
    ] == 0

    # Pool table is not a swimming pool.
    assert result.iloc[0][
        "has_pool"
    ] == 0

    assert result.iloc[0][
        "host_experience_months"
    ] == 30

    assert result.iloc[0][
        "beds_per_guest"
    ] == 0.5

    assert result.iloc[0][
        "has_reviews"
    ] == 0

    assert result.iloc[0][
        "reviews_per_month"
    ] == 0

    assert result.iloc[0][
        "rating_missing"
    ] == 1

    assert result.iloc[0][
        "maximum_nights_unlimited"
    ] == 1

    assert np.isnan(
        result.iloc[0]["maximum_nights"]
    )

    assert list(result.columns) == (
        MODEL_FEATURES
    )


# ============================================================
# 8. TRAINING-ONLY OUTLIER CLIPPING
# ============================================================

def test_quantile_clipper():

    training = np.array([
        [1.0],
        [2.0],
        [3.0],
        [4.0],
        [5.0]
    ])

    clipper = QuantileClipper(
        lower_quantile=0.0,
        upper_quantile=1.0
    )

    clipper.fit(training)

    testing = np.array([
        [-100.0],
        [1000.0]
    ])

    transformed = clipper.transform(
        testing
    )

    assert transformed[0, 0] == 1.0
    assert transformed[1, 0] == 5.0

    assert clipper.upper_bounds_[0] == 5.0


# ============================================================
# 9. UNKNOWN CATEGORIES AND MISSING VALUES
# ============================================================

def test_preprocessing_pipeline(
    sample_listing
):

    training = pd.concat(
        [sample_listing] * 20,
        ignore_index=True
    )

    training.loc[
        training.index[:10],
        "review_scores_rating"
    ] = 4.8

    preprocessor = (
        build_preprocessing_pipeline()
    )

    transformed_train = (
        preprocessor.fit_transform(training)
    )

    testing = sample_listing.copy()

    testing["neighbourhood_cleansed"] = (
        "Previously unseen neighbourhood"
    )

    testing["beds"] = np.nan

    transformed_test = (
        preprocessor.transform(testing)
    )

    assert np.isfinite(
        transformed_train
    ).all()

    assert np.isfinite(
        transformed_test
    ).all()

    assert (
        transformed_train.shape[1]
        == transformed_test.shape[1]
    )


# ============================================================
# 10. GROUPED SPLIT VALIDATION
# ============================================================

def test_grouped_split(monkeypatch, tmp_path):

    # Prevent unit tests from overwriting
    # the actual assessment reports.
    monkeypatch.setattr(
        "src.prepare_data.METRICS_DIR",
        tmp_path
    )

    dataframe = pd.DataFrame({
        "id": [
            str(index)
            for index in range(60)
        ],
        "host_id": [
            str(index // 3)
            for index in range(60)
        ],
        "price": [
            float(100 + index)
            for index in range(60)
        ]
    })

    train, validation, test, _ = (
        create_grouped_splits(dataframe)
    )

    train_hosts = set(train["host_id"])

    val_hosts = set(validation["host_id"])

    test_hosts = set(test["host_id"])

    assert not (
        train_hosts & val_hosts
    )

    assert not (
        train_hosts & test_hosts
    )

    assert not (
        val_hosts & test_hosts
    )

    assert (
        len(train)
        + len(validation)
        + len(test)
        == len(dataframe)
    )
