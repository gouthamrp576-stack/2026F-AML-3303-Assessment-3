
"""
Feature Engineering
===================
Project: StayWise Airbnb Price Prediction
Course: AML-3303 - Assessment 3

Converts raw listing attributes into independent numerical
and categorical features.

No target price information is used.
No dataset-level statistics are learned in this module.
"""

import ast
import json
import re

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


# ============================================================
# 1. APPROVED RAW INPUT FEATURES
# ============================================================

RAW_FEATURES = [
    # Location
    "latitude",
    "longitude",
    "neighbourhood_cleansed",

    # Property characteristics
    "property_type",
    "room_type",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_text",
    "amenities",

    # Host characteristics
    "hosts_time_as_user_years",
    "hosts_time_as_user_months",
    "hosts_time_as_host_years",
    "hosts_time_as_host_months",
    "host_is_superhost",
    "host_identity_verified",
    "host_has_profile_pic",
    "host_listings_count",

    # Booking restrictions
    "minimum_nights",
    "maximum_nights",

    # Review characteristics
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "reviews_per_month",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value"
]


# ============================================================
# 2. EXPLICITLY FORBIDDEN MODEL FEATURES
# ============================================================

LEAKAGE_COLUMNS = [
    "price",
    "price_numeric",
    "price_quote_total_price",
    "price_quote_price_per_night",
    "price_quote_raw",
    "price_quote_checkin_date",
    "price_quote_checkout_date",
    "estimated_revenue_l365d"
]

IDENTIFIER_COLUMNS = [
    "id",
    "host_id",
    "host_profile_id",
    "listing_url",
    "host_url",
    "host_profile_url",
    "host_name",
    "scrape_id"
]


# ============================================================
# 3. BASIC NUMERICAL AND CATEGORICAL FEATURES
# ============================================================

BASE_NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "beds",
    "host_listings_count",
    "minimum_nights",
    "maximum_nights",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "reviews_per_month",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value"
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
    "host_is_superhost",
    "host_identity_verified",
    "host_has_profile_pic"
]


# ============================================================
# 4. AMENITY DEFINITIONS
# ============================================================

AMENITY_PATTERNS = {
    "has_wifi": [
        r"\bwi[- ]?fi\b"
    ],
    "has_kitchen": [
        r"\bkitchen\b",
        r"\bkitchenette\b"
    ],
    "has_air_conditioning": [
        r"\bair conditioning\b"
    ],
    "has_heating": [
        r"\bheating\b",
        r"\bheat pump\b"
    ],
    "has_washer": [
        r"\bwasher\b",
        r"\bwashing machine\b"
    ],
    "has_dryer": [
        r"(?<!hair )\bdryer\b"
    ],
    "has_free_parking": [
        r"\bfree parking\b"
    ],
    "has_paid_parking": [
        r"\bpaid parking\b"
    ],
    "has_workspace": [
        r"\bdedicated workspace\b"
    ],
    "has_tv": [
        r"\btv\b",
        r"\btelevision\b"
    ],
    "has_self_checkin": [
        r"\bself check[- ]?in\b"
    ],
    "has_dishwasher": [
        r"\bdishwasher\b"
    ],
    "has_microwave": [
        r"\bmicrowave\b"
    ],
    "has_refrigerator": [
        r"\brefrigerator\b",
        r"\bfridge\b"
    ],
    "has_oven": [
        r"\boven\b"
    ],
    "has_pool": [
        r"\bpool\b(?!\s+table)"
    ],
    "has_hot_tub": [
        r"\bhot tub\b",
        r"\bjacuzzi\b"
    ],
    "has_gym": [
        r"\bgym\b",
        r"\bfitness center\b"
    ],
    "has_elevator": [
        r"\belevator\b"
    ],
    "has_bathtub": [
        r"\bbathtub\b"
    ],
    "has_private_entrance": [
        r"\bprivate entrance\b"
    ],
    "has_smoke_alarm": [
        r"\bsmoke alarm\b"
    ],
    "has_carbon_monoxide_alarm": [
        r"\bcarbon monoxide alarm\b"
    ],
    "has_fire_extinguisher": [
        r"\bfire extinguisher\b"
    ],
    "has_long_term_stays": [
        r"\blong term stays allowed\b"
    ]
}

COMPILED_AMENITY_PATTERNS = {
    name: re.compile(
        "|".join(patterns),
        flags=re.IGNORECASE
    )
    for name, patterns in AMENITY_PATTERNS.items()
}


# ============================================================
# 5. ENGINEERED FEATURE DEFINITIONS
# ============================================================

ENGINEERED_NUMERIC_FEATURES = [
    "bathroom_count",
    "bathroom_missing",
    "is_shared_bathroom",
    "is_private_bathroom",
    "amenities_count",
    "amenities_missing",
    "host_experience_months",
    "host_account_age_months",
    "beds_per_guest",
    "bedrooms_per_guest",
    "bathrooms_per_guest",
    "has_reviews",
    "rating_missing",
    "maximum_nights_unlimited",
    "is_long_term_listing",
    "distance_to_downtown_km"
] + list(AMENITY_PATTERNS.keys())

NUMERIC_FEATURES = (
    BASE_NUMERIC_FEATURES
    + ENGINEERED_NUMERIC_FEATURES
)

MODEL_FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)


# ============================================================
# 6. NUMERICAL CONVERSION
# ============================================================

def numeric(series):

    result = pd.to_numeric(
        series,
        errors="coerce"
    ).astype(float)

    return result.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ============================================================
# 7. BATHROOM TEXT PARSING
# ============================================================

def parse_bathroom_count(value):

    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()

    # Handle values such as:
    # Half-bath
    # Shared half-bath
    # Private half-bath
    if re.search(r"\bhalf[- ]?bath", text):
        return 0.5

    match = re.search(
        r"(\d+(?:\.\d+)?)",
        text
    )

    if match:
        return float(match.group(1))

    return np.nan


def bathroom_indicator(value, keyword):

    if pd.isna(value):
        return np.nan

    text = str(value).lower()

    return float(keyword in text)


# ============================================================
# 8. AMENITIES PARSING
# ============================================================

def parse_amenities(value):

    if isinstance(value, (list, tuple, set)):

        return sorted({
            str(item).strip().lower()
            for item in value
            if str(item).strip()
        })

    if pd.isna(value):
        return None

    text = str(value).strip()

    if not text:
        return None

    for parser in (json.loads, ast.literal_eval):

        try:

            parsed = parser(text)

            if isinstance(
                parsed,
                (list, tuple, set)
            ):

                return sorted({
                    str(item).strip().lower()
                    for item in parsed
                    if str(item).strip()
                })

        except (
            ValueError,
            TypeError,
            SyntaxError
        ):
            continue

    return None


def amenity_indicator(amenities, pattern):

    if amenities is None:
        return np.nan

    return float(
        any(
            pattern.search(item)
            for item in amenities
        )
    )


# ============================================================
# 9. SAFE RATIOS
# ============================================================

def safe_ratio(numerator, denominator):

    denominator = denominator.where(
        denominator > 0,
        np.nan
    )

    return (
        numerator / denominator
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


# ============================================================
# 10. GEOGRAPHIC FEATURE ENGINEERING
# ============================================================

def haversine_distance(
    latitude,
    longitude,
    reference_latitude=43.6426,
    reference_longitude=-79.3871
):
    """
    Calculate straight-line geographic distance in km.

    The CN Tower area is used as a fixed downtown
    Toronto reference point.

    This reference is a modelling design choice,
    not a claim about the exact city centre.
    """

    earth_radius_km = 6371.0088

    lat1 = np.radians(latitude)
    lon1 = np.radians(longitude)

    lat2 = np.radians(reference_latitude)
    lon2 = np.radians(reference_longitude)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    c = 2 * np.arcsin(np.sqrt(a))

    return earth_radius_km * c


# ============================================================
# 11. SCIKIT-LEARN FEATURE ENGINEERING TRANSFORMER
# ============================================================

class AirbnbFeatureEngineer(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "AirbnbFeatureEngineer requires "
                "a pandas DataFrame."
            )

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        # Only approved inputs are permitted.
        # Missing input columns are represented by NaN.
        raw = X.reindex(
            columns=RAW_FEATURES
        ).copy()

        features = pd.DataFrame(
            index=raw.index
        )

        # ----------------------------------------------------
        # A. Base numerical features
        # ----------------------------------------------------

        for column in BASE_NUMERIC_FEATURES:

            features[column] = numeric(
                raw[column]
            )

        # Capacity should be positive.
        features["accommodates"] = (
            features["accommodates"].where(
                features["accommodates"] > 0
            )
        )

        for column in [
            "bedrooms",
            "beds",
            "host_listings_count",
            "number_of_reviews",
            "number_of_reviews_ltm",
            "number_of_reviews_l30d",
            "reviews_per_month"
        ]:

            features[column] = (
                features[column].where(
                    features[column] >= 0
                )
            )

        # Geographic validity.
        features["latitude"] = (
            features["latitude"].where(
                features["latitude"].between(-90, 90)
            )
        )

        features["longitude"] = (
            features["longitude"].where(
                features["longitude"].between(-180, 180)
            )
        )

        # Ratings are on a five-point scale.
        for column in BASE_NUMERIC_FEATURES:

            if column.startswith("review_scores_"):

                features[column] = (
                    features[column].where(
                        features[column].between(0, 5)
                    )
                )

        # ----------------------------------------------------
        # B. Bathroom feature engineering
        # ----------------------------------------------------

        features["bathroom_count"] = (
            raw["bathrooms_text"]
            .apply(parse_bathroom_count)
            .astype(float)
        )

        features["bathroom_missing"] = (
            features["bathroom_count"]
            .isna()
            .astype(int)
        )

        features["is_shared_bathroom"] = (
            raw["bathrooms_text"].apply(
                lambda value: bathroom_indicator(
                    value,
                    "shared"
                )
            )
        )

        features["is_private_bathroom"] = (
            raw["bathrooms_text"].apply(
                lambda value: bathroom_indicator(
                    value,
                    "private"
                )
            )
        )

        # ----------------------------------------------------
        # C. Amenities feature engineering
        # ----------------------------------------------------

        parsed_amenities = raw["amenities"].apply(
            parse_amenities
        )

        features["amenities_count"] = (
            parsed_amenities.apply(
                lambda items:
                len(items)
                if items is not None
                else np.nan
            )
        )

        features["amenities_missing"] = (
            parsed_amenities.isna().astype(int)
        )

        for feature_name, pattern in (
            COMPILED_AMENITY_PATTERNS.items()
        ):

            features[feature_name] = (
                parsed_amenities.apply(
                    lambda items: amenity_indicator(
                        items,
                        pattern
                    )
                )
            )

        # ----------------------------------------------------
        # D. Host experience
        # ----------------------------------------------------

        host_years = numeric(
            raw["hosts_time_as_host_years"]
        )

        host_months = numeric(
            raw["hosts_time_as_host_months"]
        )

        user_years = numeric(
            raw["hosts_time_as_user_years"]
        )

        user_months = numeric(
            raw["hosts_time_as_user_months"]
        )

        features["host_experience_months"] = (
            host_years * 12 + host_months
        )

        features["host_account_age_months"] = (
            user_years * 12 + user_months
        )

        # ----------------------------------------------------
        # E. Capacity ratios
        # ----------------------------------------------------

        features["beds_per_guest"] = safe_ratio(
            features["beds"],
            features["accommodates"]
        )

        features["bedrooms_per_guest"] = safe_ratio(
            features["bedrooms"],
            features["accommodates"]
        )

        features["bathrooms_per_guest"] = safe_ratio(
            features["bathroom_count"],
            features["accommodates"]
        )

        # ----------------------------------------------------
        # F. Review handling
        # ----------------------------------------------------

        review_count = features["number_of_reviews"]

        no_reviews = review_count.eq(0)

        features["has_reviews"] = (
            review_count.gt(0)
            .astype(float)
            .where(
                review_count.notna(),
                np.nan
            )
        )

        features["rating_missing"] = (
            features["review_scores_rating"]
            .isna()
            .astype(int)
        )

        # Zero review frequency is appropriate
        # when no reviews actually exist.
        features.loc[
            no_reviews,
            "reviews_per_month"
        ] = 0.0

        # Ratings themselves remain missing.
        # They will be imputed using training statistics.

        # ----------------------------------------------------
        # G. Booking restrictions
        # ----------------------------------------------------

        minimum_nights = features["minimum_nights"]

        features["minimum_nights"] = (
            minimum_nights.where(
                minimum_nights > 0
            )
        )

        maximum_nights = features["maximum_nights"]

        unlimited = maximum_nights.eq(2147483647)

        features["maximum_nights_unlimited"] = (
            unlimited.astype(float)
            .where(
                maximum_nights.notna(),
                np.nan
            )
        )

        # The suspected unlimited-stay sentinel
        # is not a genuine numerical stay duration.
        features["maximum_nights"] = (
            maximum_nights.where(
                (maximum_nights > 0)
                & ~unlimited
            )
        )

        features["is_long_term_listing"] = (
            features["minimum_nights"]
            .ge(28)
            .astype(float)
            .where(
                features["minimum_nights"].notna(),
                np.nan
            )
        )

        # ----------------------------------------------------
        # H. Geographic distance
        # ----------------------------------------------------

        features["distance_to_downtown_km"] = (
            haversine_distance(
                features["latitude"],
                features["longitude"]
            )
        )

        # ----------------------------------------------------
        # I. Categorical features
        # ----------------------------------------------------

        for column in CATEGORICAL_FEATURES:

            values = raw[column].astype("string")

            values = values.str.strip()

            values = values.replace("", pd.NA)

            # Use object dtype and np.nan for
            # Scikit-learn compatibility.
            features[column] = (
                values.astype(object)
                .where(
                    values.notna(),
                    np.nan
                )
            )

        # Return a consistent feature order.
        return features.reindex(
            columns=MODEL_FEATURES
        )

    def get_feature_names_out(
        self,
        input_features=None
    ):

        return np.asarray(
            MODEL_FEATURES,
            dtype=object
        )
