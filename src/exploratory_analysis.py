
"""
Exploratory Data Analysis
=========================

Project: StayWise Airbnb Price Prediction
Course: AML-3303 - Assessment 3

Responsibilities:
- Retrieve the complete dataset from AWS S3.
- Analyze missing values and target prices.
- Investigate outliers and potential data leakage.
- Analyze property, location, host and review features.
- Inspect amenities and bathroom information.
- Generate visualizations and analytical reports.

The original dataset is not modified.
"""

import ast
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.data_ingestion import load_dataset_from_s3


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "font.size": 11
})

logger = logging.getLogger(__name__)

TARGET_COLUMN = "price"

LEAKAGE_COLUMNS = [
    "price_quote_total_price",
    "price_quote_price_per_night",
    "price_quote_raw",
    "price_quote_checkin_date",
    "price_quote_checkout_date",
    "estimated_revenue_l365d"
]


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def save_figure(filename):

    path = FIGURES_DIR / filename

    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()

    logger.info("Saved figure: %s", path.name)


def save_table(dataframe, filename, index=False):

    path = METRICS_DIR / filename

    dataframe.to_csv(path, index=index)

    logger.info("Saved report: %s", path.name)


def convert_price(series):

    """
    Convert currency strings into numeric values.

    Invalid values become NaN.
    """

    cleaned = (
        series.astype("string")
        .str.replace(r"[$,\s]", "", regex=True)
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce"
    ).astype(float)


def parse_amenities(value):

    """
    Parse amenities stored as serialized lists.

    Supports JSON arrays and Python-style lists.
    Returns None for missing or malformed values.
    """

    if isinstance(value, list):
        return value

    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value:
        return None

    for parser in [json.loads, ast.literal_eval]:

        try:

            result = parser(value)

            if isinstance(result, (list, tuple, set)):

                return [
                    str(item).strip().lower()
                    for item in result
                    if str(item).strip()
                ]

        except (ValueError, TypeError, SyntaxError):
            continue

    return None


# ============================================================
# 3. TARGET PRICE ANALYSIS
# ============================================================

def analyze_target(dataframe):

    print_section("1. TARGET PRICE ANALYSIS")

    original = dataframe[TARGET_COLUMN]

    prices = convert_price(original)

    finite = pd.Series(
        np.isfinite(prices),
        index=prices.index
    )

    valid_mask = prices.notna() & finite & (prices > 0)

    valid_prices = prices.loc[valid_mask]

    if valid_prices.empty:
        raise ValueError("No valid positive target prices found.")

    dataframe["price_numeric"] = prices

    dataframe["valid_price"] = valid_mask

    q1 = valid_prices.quantile(0.25)
    q3 = valid_prices.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    iqr_outliers = (
        (valid_prices < lower_bound)
        | (valid_prices > upper_bound)
    )

    stats = {
        "total_listings": int(len(dataframe)),
        "missing_original_price": int(
            original.isna().sum()
        ),
        "unparseable_price": int(
            (original.notna() & prices.isna()).sum()
        ),
        "non_finite_price": int(
            (prices.notna() & ~finite).sum()
        ),
        "zero_price": int((prices == 0).sum()),
        "negative_price": int((prices < 0).sum()),
        "valid_positive_prices": int(len(valid_prices)),
        "excluded_target_rows": int(
            len(dataframe) - len(valid_prices)
        ),
        "mean": float(valid_prices.mean()),
        "median": float(valid_prices.median()),
        "std": float(valid_prices.std()),
        "minimum": float(valid_prices.min()),
        "maximum": float(valid_prices.max()),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "iqr_lower_bound": float(lower_bound),
        "iqr_upper_bound": float(upper_bound),
        "iqr_outlier_count": int(iqr_outliers.sum()),
        "iqr_outlier_percentage": float(
            iqr_outliers.mean() * 100
        ),
        "skewness": float(valid_prices.skew())
    }

    percentiles = valid_prices.quantile([
        0.01, 0.05, 0.10, 0.25,
        0.50, 0.75, 0.90, 0.95, 0.99
    ])

    print(json.dumps(stats, indent=4))

    print("\nPrice percentiles:")
    print(percentiles.to_string())

    save_table(
        percentiles.rename("price").rename_axis(
            "percentile"
        ).reset_index(),
        "price_percentiles.csv"
    )

    # Full price distribution
    plt.figure(figsize=(12, 6))

    sns.histplot(
        valid_prices,
        bins=100,
        color="steelblue"
    )

    plt.title("Full Nightly Price Distribution")
    plt.xlabel("Nightly price")
    plt.ylabel("Number of listings")

    save_figure("01_price_distribution_full.png")

    # Central 99% for visualization only
    p99 = valid_prices.quantile(0.99)

    plt.figure(figsize=(12, 6))

    sns.histplot(
        valid_prices[valid_prices <= p99],
        bins=70,
        color="steelblue"
    )

    plt.axvline(
        valid_prices.median(),
        color="red",
        linestyle="--",
        label=f"Median: {valid_prices.median():.2f}"
    )

    plt.title("Nightly Price Distribution — Up to 99th Percentile")
    plt.xlabel("Nightly price")
    plt.ylabel("Number of listings")
    plt.legend()

    save_figure("02_price_distribution_p99.png")

    # Log-transformed distribution
    plt.figure(figsize=(12, 6))

    sns.histplot(
        np.log1p(valid_prices),
        bins=70,
        kde=True
    )

    plt.title("Log-Transformed Nightly Price Distribution")
    plt.xlabel("log(1 + price)")

    save_figure("03_log_price_distribution.png")

    # Boxplot
    plt.figure(figsize=(12, 4))

    sns.boxplot(x=valid_prices)

    plt.title("Nightly Price Outlier Analysis")
    plt.xlabel("Nightly price")

    save_figure("04_price_boxplot.png")

    return stats


# ============================================================
# 4. MISSING VALUE ANALYSIS
# ============================================================

def analyze_missing_values(dataframe):

    print_section("2. MISSING VALUE ANALYSIS")

    missing = pd.DataFrame({
        "column": dataframe.columns,
        "missing_count": dataframe.isna().sum().values,
        "missing_percentage": (
            dataframe.isna().mean().values * 100
        )
    })

    missing = missing.sort_values(
        "missing_percentage",
        ascending=False
    )

    print(
        missing[missing["missing_count"] > 0]
        .to_string(index=False)
    )

    save_table(
        missing,
        "eda_missing_values.csv"
    )

    top_missing = missing[
        missing["missing_count"] > 0
    ].head(30)

    plt.figure(figsize=(12, 11))

    sns.barplot(
        data=top_missing,
        x="missing_percentage",
        y="column",
        color="coral"
    )

    plt.title("Top 30 Columns by Missing Percentage")
    plt.xlabel("Missing values (%)")
    plt.ylabel("Column")
    plt.xlim(0, 105)

    save_figure("05_missing_values.png")

    completely_missing = missing.loc[
        missing["missing_percentage"] == 100,
        "column"
    ].tolist()

    return completely_missing


# ============================================================
# 5. CATEGORICAL FEATURE ANALYSIS
# ============================================================

def analyze_categories(dataframe):

    print_section("3. CATEGORICAL FEATURE ANALYSIS")

    valid = dataframe.loc[
        dataframe["valid_price"]
    ].copy()

    categorical_columns = [
        "room_type",
        "property_type",
        "neighbourhood_cleansed",
        "host_is_superhost",
        "host_identity_verified",
        "has_availability"
    ]

    summaries = {}

    for column in categorical_columns:

        if column not in dataframe.columns:
            continue

        print(f"\nFeature: {column}")

        counts = (
            dataframe[column]
            .fillna("Missing")
            .value_counts()
            .rename("total_listings")
        )

        price_summary = (
            valid.groupby(column, dropna=False)["price_numeric"]
            .agg(
                priced_listings="count",
                mean_price="mean",
                median_price="median",
                min_price="min",
                max_price="max"
            )
        )

        # Ensure missing groups can be joined.
        price_summary.index = (
            price_summary.index.to_series()
            .fillna("Missing")
            .values
        )

        summary = counts.to_frame().join(
            price_summary,
            how="left"
        )

        summary["priced_listings"] = (
            summary["priced_listings"]
            .fillna(0)
            .astype(int)
        )

        summary["price_coverage_percentage"] = (
            summary["priced_listings"]
            / summary["total_listings"] * 100
        )

        summary = summary.reset_index().rename(
            columns={"index": column}
        )

        summary = summary.round(4)

        print(summary.head(15).to_string(index=False))

        save_table(
            summary,
            f"eda_{column}_summary.csv"
        )

        summaries[column] = {
            "unique_categories": int(
                dataframe[column].nunique()
            )
        }

    # Room type distribution
    plt.figure(figsize=(10, 6))

    order = dataframe["room_type"].value_counts().index

    sns.countplot(
        data=dataframe,
        y="room_type",
        order=order,
        color="steelblue"
    )

    plt.title("Airbnb Listing Distribution by Room Type")

    save_figure("06_room_type_distribution.png")

    # Price by room type
    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=valid,
        x="price_numeric",
        y="room_type",
        showfliers=False
    )

    plt.title("Nightly Price by Room Type — Fliers Hidden")
    plt.xlabel("Nightly price")

    save_figure("07_price_by_room_type.png")

    # Property types by median price
    property_summary = (
        valid.groupby("property_type")["price_numeric"]
        .agg(["count", "median"])
    )

    property_summary = (
        property_summary[property_summary["count"] >= 30]
        .nlargest(15, "count")
        .sort_values("median", ascending=False)
        .reset_index()
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=property_summary,
        x="median",
        y="property_type",
        color="steelblue"
    )

    plt.title("Median Price — Common Property Types")
    plt.xlabel("Median nightly price")

    save_figure("08_price_by_property_type.png")

    # Neighbourhood prices
    neighbourhood_summary = (
        valid.groupby("neighbourhood_cleansed")["price_numeric"]
        .agg(["count", "median"])
    )

    neighbourhood_summary = (
        neighbourhood_summary[
            neighbourhood_summary["count"] >= 30
        ]
        .nlargest(15, "count")
        .sort_values("median", ascending=False)
        .reset_index()
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=neighbourhood_summary,
        x="median",
        y="neighbourhood_cleansed",
        color="teal"
    )

    plt.title("Median Price — Common Neighbourhoods")
    plt.xlabel("Median nightly price")

    save_figure("09_neighbourhood_prices.png")

    return summaries


# ============================================================
# 6. GEOGRAPHICAL ANALYSIS
# ============================================================

def analyze_geography(dataframe):

    print_section("4. GEOGRAPHICAL ANALYSIS")

    valid = dataframe.loc[
        dataframe["valid_price"]
    ].copy()

    plt.figure(figsize=(12, 9))

    scatter = plt.scatter(
        valid["longitude"],
        valid["latitude"],
        c=np.log1p(valid["price_numeric"]),
        cmap="viridis",
        s=12,
        alpha=0.5
    )

    plt.colorbar(
        scatter,
        label="log(1 + nightly price)"
    )

    plt.title("Geographical Distribution of Airbnb Prices")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    save_figure("10_geographical_price_distribution.png")


# ============================================================
# 7. CAPACITY AND PROPERTY ANALYSIS
# ============================================================

def analyze_capacity(dataframe):

    print_section("5. PROPERTY CAPACITY ANALYSIS")

    valid = dataframe.loc[
        dataframe["valid_price"]
    ].copy()

    features = [
        "accommodates",
        "bedrooms",
        "beds"
    ]

    for feature in features:

        summary = (
            valid.groupby(feature)["price_numeric"]
            .agg(["count", "mean", "median"])
            .reset_index()
        )

        print(f"\nPrice by {feature}:")
        print(summary.round(2).to_string(index=False))

        save_table(
            summary,
            f"eda_price_by_{feature}.csv"
        )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6)
    )

    for ax, feature in zip(axes, features):

        grouped = (
            valid.groupby(feature)["price_numeric"]
            .agg(["count", "median"])
            .reset_index()
        )

        grouped = grouped[grouped["count"] >= 20]

        sns.lineplot(
            data=grouped,
            x=feature,
            y="median",
            marker="o",
            ax=ax
        )

        ax.set_title(f"Price vs {feature}")
        ax.set_ylabel("Median nightly price")

    save_figure("11_capacity_price_relationship.png")


# ============================================================
# 8. BATHROOM ANALYSIS
# ============================================================

def analyze_bathrooms(dataframe):

    print_section("6. BATHROOM TEXT ANALYSIS")

    bathroom_counts = (
        dataframe["bathrooms_text"]
        .fillna("Missing")
        .value_counts()
        .rename_axis("bathrooms_text")
        .reset_index(name="count")
    )

    print(bathroom_counts.to_string(index=False))

    save_table(
        bathroom_counts,
        "eda_bathrooms_text_values.csv"
    )

    extracted = pd.to_numeric(
        dataframe["bathrooms_text"]
        .astype("string")
        .str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce"
    )

    stats = {
        "original_numeric_bathrooms_missing": int(
            dataframe["bathrooms"].isna().sum()
        ),
        "bathrooms_text_missing": int(
            dataframe["bathrooms_text"].isna().sum()
        ),
        "numeric_bathroom_count_extracted": int(
            extracted.notna().sum()
        ),
        "unresolved_bathroom_count": int(
            extracted.isna().sum()
        )
    }

    print(json.dumps(stats, indent=4))

    # Diagnostic extraction only.
    # Final mapping will be implemented after
    # inspecting the actual bathroom text values.

    return stats


# ============================================================
# 9. AMENITIES ANALYSIS
# ============================================================

def analyze_amenities(dataframe):

    print_section("7. AMENITIES ANALYSIS")

    parsed = dataframe["amenities"].apply(
        parse_amenities
    )

    successful = parsed.notna()

    amenities_counter = Counter()

    for items in parsed[successful]:

        # Count presence per listing, not repeated items.
        amenities_counter.update(set(items))

    amenity_counts = (
        pd.DataFrame(
            amenities_counter.most_common(),
            columns=["amenity", "listing_count"]
        )
    )

    amenity_counts["percentage_of_all_listings"] = (
        amenity_counts["listing_count"]
        / len(dataframe) * 100
    ).round(2)

    dataframe["amenities_count_eda"] = parsed.apply(
        lambda value: len(set(value))
        if isinstance(value, list)
        else np.nan
    )

    stats = {
        "total_listings": int(len(dataframe)),
        "successfully_parsed": int(successful.sum()),
        "unparsed_or_missing": int((~successful).sum()),
        "unique_amenities": len(amenities_counter),
        "mean_amenities_per_parsed_listing": (
            float(dataframe["amenities_count_eda"].mean())
            if successful.any() else None
        ),
        "median_amenities_per_parsed_listing": (
            float(dataframe["amenities_count_eda"].median())
            if successful.any() else None
        )
    }

    print(json.dumps(stats, indent=4))

    print("\nTop 30 amenities:")
    print(amenity_counts.head(30).to_string(index=False))

    if (~successful).any():

        print("\nSample unparsed amenity values:")

        print(
            dataframe.loc[~successful, "amenities"]
            .dropna()
            .head(5)
            .to_string(index=False)
        )

    save_table(
        amenity_counts,
        "eda_amenities_frequency.csv"
    )

    if not amenity_counts.empty:

        plt.figure(figsize=(12, 10))

        sns.barplot(
            data=amenity_counts.head(25),
            x="listing_count",
            y="amenity",
            color="steelblue"
        )

        plt.title("Top 25 Amenities in Toronto Airbnb Listings")
        plt.xlabel("Number of listings")
        plt.ylabel("Amenity")

        save_figure("12_top_amenities.png")

        valid = dataframe[
            dataframe["valid_price"]
            & dataframe["amenities_count_eda"].notna()
        ]

        if not valid.empty:

            plt.figure(figsize=(12, 6))

            sns.scatterplot(
                data=valid,
                x="amenities_count_eda",
                y="price_numeric",
                alpha=0.2,
                s=18
            )

            plt.yscale("log")
            plt.title("Amenities Count vs Nightly Price")
            plt.xlabel("Number of amenities")
            plt.ylabel("Nightly price — log scale")

            save_figure("13_amenities_vs_price.png")

    return stats


# ============================================================
# 10. REVIEWS AND HOST ANALYSIS
# ============================================================

def analyze_reviews_and_hosts(dataframe):

    print_section("8. REVIEWS AND HOST ANALYSIS")

    valid = dataframe.loc[
        dataframe["valid_price"]
    ].copy()

    no_reviews = dataframe["number_of_reviews"] == 0

    dataframe["has_reviews_eda"] = (
        ~no_reviews
    ).astype(int)

    stats = {
        "unique_hosts": int(
            dataframe["host_id"].nunique()
        ),
        "listings_without_reviews": int(
            no_reviews.sum()
        ),
        "listings_with_reviews": int(
            (~no_reviews).sum()
        ),
        "missing_ratings": int(
            dataframe["review_scores_rating"]
            .isna().sum()
        ),
        "zero_reviews_missing_rating": int(
            (
                no_reviews
                & dataframe["review_scores_rating"].isna()
            ).sum()
        ),
        "positive_reviews_missing_rating": int(
            (
                (~no_reviews)
                & dataframe["review_scores_rating"].isna()
            ).sum()
        )
    }

    print(json.dumps(stats, indent=4))

    host_sizes = dataframe["host_id"].value_counts()

    stats["hosts_with_multiple_listings"] = int(
        (host_sizes > 1).sum()
    )

    stats["maximum_listings_per_host_in_dataset"] = int(
        host_sizes.max()
    )

    print("\nHost listing statistics:")
    print(host_sizes.describe().to_string())

    # Host experience based on years and months.
    valid["host_experience_months_eda"] = (
        valid["hosts_time_as_host_years"] * 12
        + valid["hosts_time_as_host_months"]
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 6)
    )

    sns.histplot(
        data=dataframe,
        x="review_scores_rating",
        bins=40,
        ax=axes[0]
    )

    axes[0].set_title("Review Rating Distribution")

    sns.scatterplot(
        data=valid,
        x="review_scores_rating",
        y="price_numeric",
        alpha=0.15,
        s=15,
        ax=axes[1]
    )

    axes[1].set_yscale("log")
    axes[1].set_title("Review Rating vs Nightly Price")

    save_figure("14_review_rating_analysis.png")

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=valid,
        x="host_is_superhost",
        y="price_numeric",
        showfliers=False
    )

    plt.title("Price Comparison by Superhost Status")

    save_figure("15_superhost_price_comparison.png")

    return stats


# ============================================================
# 11. BOOKING RESTRICTIONS AND OUTLIERS
# ============================================================

def analyze_booking_restrictions(dataframe):

    print_section("9. BOOKING RESTRICTION ANALYSIS")

    columns = [
        "minimum_nights",
        "maximum_nights",
        "minimum_minimum_nights",
        "maximum_minimum_nights",
        "minimum_maximum_nights",
        "maximum_maximum_nights",
        "minimum_nights_avg_ntm",
        "maximum_nights_avg_ntm"
    ]

    records = []

    for column in columns:

        series = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        )

        records.append({
            "column": column,
            "missing_count": int(series.isna().sum()),
            "minimum": series.min(),
            "median": series.median(),
            "maximum": series.max(),
            "int32_max_count": int(
                (series == 2147483647).sum()
            ),
            "greater_than_365_days": int(
                (series > 365).sum()
            ),
            "greater_than_1125_days": int(
                (series > 1125).sum()
            )
        })

    results = pd.DataFrame(records)

    print(results.to_string(index=False))

    save_table(
        results,
        "eda_booking_restrictions.csv"
    )

    valid_minimum = dataframe[
        dataframe["minimum_nights"].notna()
        & (dataframe["minimum_nights"] > 0)
    ]

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=valid_minimum,
        x="minimum_nights",
        bins=50,
        log_scale=True
    )

    plt.title("Minimum Stay Distribution — Log Scale")
    plt.xlabel("Minimum nights")

    save_figure("16_minimum_nights_distribution.png")


# ============================================================
# 12. DATA LEAKAGE INVESTIGATION
# ============================================================

def analyze_data_leakage(dataframe):

    print_section("10. POTENTIAL DATA LEAKAGE")

    records = []

    for column in LEAKAGE_COLUMNS:

        if column not in dataframe.columns:
            continue

        numeric = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        )

        valid_mask = (
            dataframe["valid_price"]
            & numeric.notna()
            & np.isfinite(numeric)
        )

        correlation = None

        if valid_mask.sum() > 1:

            correlation_value = (
                dataframe.loc[
                    valid_mask, "price_numeric"
                ].corr(numeric.loc[valid_mask])
            )

            if pd.notna(correlation_value):
                correlation = float(correlation_value)

        records.append({
            "column": column,
            "missing_percentage": float(
                dataframe[column].isna().mean() * 100
            ),
            "comparable_numeric_rows": int(
                valid_mask.sum()
            ),
            "pearson_correlation_with_price": correlation,
            "decision": "EXCLUDE_FROM_MODEL"
        })

    results = pd.DataFrame(records)

    print(results.to_string(index=False))

    save_table(
        results,
        "eda_data_leakage_analysis.csv"
    )

    # Explicitly compare nightly quote against target.
    quote = pd.to_numeric(
        dataframe["price_quote_price_per_night"],
        errors="coerce"
    )

    comparable = (
        dataframe["valid_price"]
        & quote.notna()
        & np.isfinite(quote)
    )

    differences = (
        dataframe.loc[comparable, "price_numeric"]
        - quote.loc[comparable]
    ).abs()

    close_matches = int(
        (differences <= 0.01).sum()
    )

    stats = {
        "comparable_rows": int(comparable.sum()),
        "prices_matching_within_one_cent": close_matches,
        "matching_percentage": (
            close_matches / int(comparable.sum()) * 100
            if comparable.any() else None
        ),
        "mean_absolute_difference": (
            float(differences.mean())
            if comparable.any() else None
        ),
        "excluded_columns": LEAKAGE_COLUMNS
    }

    print("\nNightly quote comparison:")
    print(json.dumps(stats, indent=4))

    return stats


# ============================================================
# 13. CORRELATION ANALYSIS
# ============================================================

def analyze_correlations(dataframe):

    print_section("11. NUMERICAL CORRELATION ANALYSIS")

    features = [
        "latitude",
        "longitude",
        "accommodates",
        "bedrooms",
        "beds",
        "minimum_nights",
        "number_of_reviews",
        "review_scores_rating",
        "reviews_per_month",
        "host_listings_count",
        "hosts_time_as_host_years",
        "amenities_count_eda",
        "availability_365",
        "price_numeric"
    ]

    available = [
        column for column in features
        if column in dataframe.columns
    ]

    valid = dataframe.loc[
        dataframe["valid_price"],
        available
    ]

    pearson = valid.corr(method="pearson")
    spearman = valid.corr(method="spearman")

    save_table(
        pearson,
        "eda_pearson_correlation.csv",
        index=True
    )

    save_table(
        spearman,
        "eda_spearman_correlation.csv",
        index=True
    )

    target_correlations = pd.DataFrame({
        "pearson": pearson["price_numeric"],
        "spearman": spearman["price_numeric"]
    }).drop(index="price_numeric")

    target_correlations = target_correlations.sort_values(
        "spearman",
        ascending=False
    )

    print(target_correlations.round(4).to_string())

    save_table(
        target_correlations,
        "eda_target_correlations.csv",
        index=True
    )

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        spearman,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title(
        "Spearman Correlation — Selected Numerical Features"
    )

    save_figure("17_correlation_heatmap.png")


# ============================================================
# 14. MISSING TARGET BIAS ANALYSIS
# ============================================================

def analyze_target_missingness(dataframe):

    print_section("12. MISSING TARGET BIAS ANALYSIS")

    comparison = (
        dataframe.groupby("room_type")["valid_price"]
        .agg(
            total_listings="size",
            valid_price_listings="sum"
        )
    )

    comparison["missing_or_invalid_prices"] = (
        comparison["total_listings"]
        - comparison["valid_price_listings"]
    )

    comparison["valid_price_percentage"] = (
        comparison["valid_price_listings"]
        / comparison["total_listings"] * 100
    )

    print(comparison.round(2).to_string())

    save_table(
        comparison,
        "eda_target_coverage_by_room_type.csv",
        index=True
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=comparison.reset_index(),
        x="valid_price_percentage",
        y="room_type",
        color="teal"
    )

    plt.title("Valid Target Price Coverage by Room Type")
    plt.xlabel("Listings with valid prices (%)")
    plt.xlim(0, 100)

    save_figure("18_target_price_coverage.png")


# ============================================================
# 15. MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "STAYWISE AIRBNB PRICE PREDICTION — EDA"
    )

    raw_dataframe, metadata = load_dataset_from_s3()

    dataframe = raw_dataframe.copy()

    print("Dataset shape:", dataframe.shape)
    print("Dataset source:", metadata["s3_uri"])
    print("Dataset SHA-256:", metadata["sha256"])

    # Analyze missing values before adding diagnostic columns.
    empty_columns = analyze_missing_values(dataframe)

    target_stats = analyze_target(dataframe)

    category_stats = analyze_categories(dataframe)

    analyze_geography(dataframe)

    analyze_capacity(dataframe)

    bathroom_stats = analyze_bathrooms(dataframe)

    amenities_stats = analyze_amenities(dataframe)

    review_host_stats = analyze_reviews_and_hosts(
        dataframe
    )

    analyze_booking_restrictions(dataframe)

    leakage_stats = analyze_data_leakage(dataframe)

    analyze_correlations(dataframe)

    analyze_target_missingness(dataframe)

    # Final EDA report.
    report = {
        "dataset_metadata": metadata,
        "original_rows": int(len(raw_dataframe)),
        "original_columns": int(
            len(raw_dataframe.columns)
        ),
        "duplicate_rows": int(
            raw_dataframe.duplicated().sum()
        ),
        "completely_missing_columns": empty_columns,
        "target_analysis": target_stats,
        "categorical_analysis": category_stats,
        "bathroom_analysis": bathroom_stats,
        "amenities_analysis": amenities_stats,
        "review_and_host_analysis": review_host_stats,
        "data_leakage_analysis": leakage_stats,
        "notes": [
            "Raw dataset preserved.",
            "Diagnostic features exist in memory only.",
            "No permanent rows or columns removed.",
            "No imputation or encoding performed.",
            "No outliers permanently removed.",
            "Full dataset statistics are descriptive.",
            "Model preprocessing will be fitted on training data."
        ]
    }

    report_path = METRICS_DIR / "eda_summary.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print_section("EDA COMPLETED SUCCESSFULLY")

    print("Original rows:", len(raw_dataframe))
    print("Original columns:", len(raw_dataframe.columns))

    print(
        "Valid target prices:",
        target_stats["valid_positive_prices"]
    )

    print(
        "Excluded target candidates:",
        target_stats["excluded_target_rows"]
    )

    print(
        "IQR outlier candidates:",
        target_stats["iqr_outlier_count"]
    )

    print("\nFigures saved to:", FIGURES_DIR)
    print("Reports saved to:", METRICS_DIR)

    print("\nOriginal dataset remains unchanged.")


if __name__ == "__main__":
    main()
