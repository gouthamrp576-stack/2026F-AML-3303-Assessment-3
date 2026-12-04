
"""
Data Ingestion Module
---------------------
Project: StayWise Airbnb Price Prediction
Course: AML-3303 - Assessment 3

Responsibilities:
1. Authenticate with AWS using an existing AWS profile.
2. Retrieve the complete raw Airbnb dataset from AWS S3.
3. Verify dataset integrity using SHA-256.
4. Load all records and columns into a Pandas DataFrame.
5. Generate initial dataset quality reports.

No data cleaning or transformations are performed in this module.
"""

import os
import io
import json
import gzip
import hashlib
import logging
from pathlib import Path
from datetime import datetime, timezone

import boto3
import pandas as pd
from dotenv import load_dotenv
from botocore.exceptions import BotoCoreError, ClientError


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

load_dotenv(PROJECT_ROOT / ".env")

AWS_PROFILE = os.getenv("AWS_PROFILE", "airbnb")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET = os.getenv("S3_BUCKET")
S3_KEY = os.getenv("S3_KEY")

METRICS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. AWS S3 CONNECTION
# ============================================================

def create_s3_client():
    """
    Create an authenticated S3 client using the configured
    AWS CLI profile.
    """

    if not S3_BUCKET or not S3_KEY:
        raise ValueError(
            "S3_BUCKET and S3_KEY must be configured in .env"
        )

    logger.info("Creating AWS session")
    logger.info("AWS profile: %s", AWS_PROFILE)
    logger.info("AWS region: %s", AWS_REGION)

    session = boto3.Session(
        profile_name=AWS_PROFILE,
        region_name=AWS_REGION
    )

    s3_client = session.client("s3")

    logger.info("S3 client created successfully")

    return s3_client


# ============================================================
# 4. RETRIEVE COMPLETE DATASET FROM S3
# ============================================================

def load_dataset_from_s3():
    """
    Retrieve the complete raw dataset directly from AWS S3.

    Returns
    -------
    dataframe : pandas.DataFrame
        Complete dataset without filtering.

    metadata : dict
        Dataset source and integrity information.
    """

    s3_client = create_s3_client()

    s3_uri = f"s3://{S3_BUCKET}/{S3_KEY}"

    logger.info("Retrieving dataset from: %s", s3_uri)

    try:
        response = s3_client.get_object(
            Bucket=S3_BUCKET,
            Key=S3_KEY
        )

        body = response["Body"]

        try:
            raw_bytes = body.read()
        finally:
            body.close()

    except (BotoCoreError, ClientError):
        logger.exception("Failed to retrieve dataset from S3")
        raise

    actual_size = len(raw_bytes)
    expected_size = response["ContentLength"]

    if actual_size != expected_size:
        raise ValueError(
            "Downloaded dataset size does not match "
            "S3 ContentLength"
        )

    logger.info(
        "Downloaded dataset size: %s bytes",
        f"{actual_size:,}"
    )

    # Generate a content-based checksum.
    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

    logger.info("SHA-256: %s", sha256_hash)

    # Load the entire CSV without limiting rows or columns.
    dataframe = pd.read_csv(
        io.BytesIO(raw_bytes),
        low_memory=False
    )

    metadata = {
        "source": "AWS S3",
        "s3_uri": s3_uri,
        "aws_region": AWS_REGION,
        "bucket": S3_BUCKET,
        "object_key": S3_KEY,
        "content_length_bytes": actual_size,
        "content_length_mb": round(
            actual_size / 1_000_000, 4
        ),
        "content_type": response.get("ContentType"),
        "last_modified": (
            response["LastModified"].isoformat()
        ),
        "etag": response.get("ETag"),
        "server_side_encryption": response.get(
            "ServerSideEncryption"
        ),
        "sha256": sha256_hash,
        "retrieved_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    logger.info("Dataset loaded successfully")
    logger.info("Rows: %s", f"{len(dataframe):,}")
    logger.info("Columns: %s", len(dataframe.columns))

    return dataframe, metadata


# ============================================================
# 5. VERIFY DATASET INTEGRITY
# ============================================================

def verify_local_dataset(s3_sha256):
    """
    Compare the S3 dataset checksum against any available
    local raw CSV and decompressed gzip dataset.

    Local files are not required to run the project.
    """

    local_csv = RAW_DATA_DIR / "listings.csv"
    local_gzip = RAW_DATA_DIR / "listings.csv.gz"

    integrity_results = {}

    sources = [
        (local_csv, open),
        (local_gzip, gzip.open)
    ]

    for path, file_opener in sources:

        if not path.exists():
            logger.info(
                "Local file not available: %s",
                path.name
            )

            integrity_results[path.name] = {
                "exists": False,
                "matches_s3": None
            }

            continue

        hasher = hashlib.sha256()

        with file_opener(path, "rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                hasher.update(chunk)

        local_sha256 = hasher.hexdigest()

        matches = local_sha256 == s3_sha256

        integrity_results[path.name] = {
            "exists": True,
            "sha256": local_sha256,
            "matches_s3": matches
        }

        if matches:
            logger.info(
                "%s matches the S3 dataset",
                path.name
            )
        else:
            logger.warning(
                "%s does not match the S3 dataset",
                path.name
            )

    return integrity_results


# ============================================================
# 6. COMPLETE COLUMN PROFILING
# ============================================================

def generate_column_profile(dataframe):
    """
    Generate a quality profile for every dataset column.
    """

    total_rows = len(dataframe)

    profile = pd.DataFrame({
        "column_name": dataframe.columns,
        "data_type": dataframe.dtypes.astype(str).values,
        "non_null_count": dataframe.notna().sum().values,
        "missing_count": dataframe.isna().sum().values,
        "unique_values": dataframe.nunique(
            dropna=True
        ).values
    })

    profile["missing_percentage"] = (
        profile["missing_count"]
        / max(total_rows, 1)
        * 100
    ).round(2)

    profile["completeness_percentage"] = (
        100 - profile["missing_percentage"]
    ).round(2)

    profile = profile[
        [
            "column_name",
            "data_type",
            "non_null_count",
            "missing_count",
            "missing_percentage",
            "unique_values",
            "completeness_percentage"
        ]
    ]

    return profile


# ============================================================
# 7. DATASET INSPECTION
# ============================================================

def inspect_dataset(dataframe):
    """
    Inspect dataset dimensions, duplicates, missing values,
    column types and target variable availability.
    """

    total_rows, total_columns = dataframe.shape

    total_missing = int(
        dataframe.isna().sum().sum()
    )

    total_cells = total_rows * total_columns

    summary = {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "total_cells": total_cells,
        "total_missing_values": total_missing,
        "overall_missing_percentage": round(
            total_missing / max(total_cells, 1) * 100,
            4
        ),
        "duplicate_rows": int(
            dataframe.duplicated().sum()
        ),
        "columns_with_missing_values": int(
            dataframe.isna().any().sum()
        ),
        "completely_missing_columns": (
            dataframe.columns[
                dataframe.isna().all()
            ].tolist()
        ),
        "constant_columns": (
            dataframe.columns[
                dataframe.nunique(dropna=True) == 1
            ].tolist()
        ),
        "memory_usage_mb": round(
            dataframe.memory_usage(
                deep=True
            ).sum() / (1024 ** 2),
            4
        ),
        "numeric_columns": dataframe.select_dtypes(
            include="number"
        ).columns.tolist(),
        "non_numeric_columns": dataframe.select_dtypes(
            exclude="number"
        ).columns.tolist(),
        "all_column_names": dataframe.columns.tolist()
    }

    # Inspect listing identifiers, if available.
    if "id" in dataframe.columns:

        summary["listing_id_analysis"] = {
            "unique_listing_ids": int(
                dataframe["id"].nunique()
            ),
            "missing_listing_ids": int(
                dataframe["id"].isna().sum()
            ),
            "duplicate_listing_ids": int(
                dataframe["id"].dropna().duplicated().sum()
            )
        }

    # Inspect the target without modifying its values.
    if "price" in dataframe.columns:

        summary["target_analysis"] = {
            "target_column": "price",
            "data_type": str(
                dataframe["price"].dtype
            ),
            "non_null_count": int(
                dataframe["price"].notna().sum()
            ),
            "missing_count": int(
                dataframe["price"].isna().sum()
            ),
            "missing_percentage": round(
                dataframe["price"].isna().mean() * 100,
                2
            ),
            "unique_values": int(
                dataframe["price"].nunique()
            ),
            "sample_raw_prices": (
                dataframe["price"]
                .dropna()
                .astype(str)
                .head(10)
                .tolist()
            )
        }

    else:
        summary["target_analysis"] = {
            "target_column": "price",
            "available": False
        }

    # Identify dataset snapshot dates, if available.
    if "last_scraped" in dataframe.columns:

        summary["dataset_snapshot"] = (
            dataframe["last_scraped"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    return summary


# ============================================================
# 8. SAVE INSPECTION REPORTS
# ============================================================

def save_reports(
    dataframe,
    metadata,
    integrity_results,
    summary,
    column_profile
):
    """
    Save reproducible data ingestion and quality reports.
    """

    complete_report = {
        "dataset_metadata": metadata,
        "integrity_verification": integrity_results,
        "dataset_summary": summary
    }

    summary_path = (
        METRICS_DIR / "data_ingestion_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            complete_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    profile_path = METRICS_DIR / "column_profile.csv"

    column_profile.to_csv(
        profile_path,
        index=False
    )

    missing_values = (
        column_profile[
            column_profile["missing_count"] > 0
        ]
        .sort_values(
            "missing_percentage",
            ascending=False
        )
    )

    missing_values_path = (
        METRICS_DIR / "missing_values_summary.csv"
    )

    missing_values.to_csv(
        missing_values_path,
        index=False
    )

    numeric_path = (
        METRICS_DIR / "raw_numeric_statistics.csv"
    )

    numeric_data = dataframe.select_dtypes(
        include="number"
    )

    if not numeric_data.empty:

        numeric_data.describe().transpose().to_csv(
            numeric_path
        )

        logger.info("Saved: %s", numeric_path)

    logger.info("Saved: %s", summary_path)
    logger.info("Saved: %s", profile_path)
    logger.info("Saved: %s", missing_values_path)


# ============================================================
# 9. PRINT DATASET SUMMARY
# ============================================================

def print_summary(
    metadata,
    integrity_results,
    summary,
    column_profile
):

    print("\n" + "=" * 80)
    print("STAYWISE AIRBNB PRICE PREDICTION")
    print("PHASE 1: DATA INGESTION AND INITIAL INSPECTION")
    print("=" * 80)

    print("\n1. DATASET SOURCE")
    print("-" * 80)

    print("Source:", metadata["source"])
    print("S3 URI:", metadata["s3_uri"])
    print("Region:", metadata["aws_region"])

    print(
        "File size:",
        f'{metadata["content_length_bytes"]:,} bytes'
    )

    print("SHA-256:", metadata["sha256"])

    print("\n2. DATASET INTEGRITY")
    print("-" * 80)

    for filename, result in integrity_results.items():

        print(
            filename,
            "| Exists:", result["exists"],
            "| Matches S3:", result["matches_s3"]
        )

    print("\n3. DATASET DIMENSIONS")
    print("-" * 80)

    print(
        "Total rows:",
        f'{summary["total_rows"]:,}'
    )

    print(
        "Total columns:",
        summary["total_columns"]
    )

    print(
        "Total cells:",
        f'{summary["total_cells"]:,}'
    )

    print(
        "Memory usage:",
        summary["memory_usage_mb"],
        "MiB"
    )

    print("\n4. DATA QUALITY")
    print("-" * 80)

    print(
        "Exact duplicate rows:",
        summary["duplicate_rows"]
    )

    print(
        "Total missing values:",
        f'{summary["total_missing_values"]:,}'
    )

    print(
        "Overall missing percentage:",
        summary["overall_missing_percentage"],
        "%"
    )

    print(
        "Columns containing missing values:",
        summary["columns_with_missing_values"]
    )

    print(
        "Completely missing columns:",
        summary["completely_missing_columns"]
    )

    print(
        "Constant columns:",
        summary["constant_columns"]
    )

    if "listing_id_analysis" in summary:

        print("\n5. LISTING ID ANALYSIS")
        print("-" * 80)

        for key, value in (
            summary["listing_id_analysis"].items()
        ):

            print(f"{key}: {value}")

    print("\n6. TARGET VARIABLE ANALYSIS")
    print("-" * 80)

    for key, value in (
        summary["target_analysis"].items()
    ):

        print(f"{key}: {value}")

    print("\n7. DATASET SNAPSHOT")
    print("-" * 80)

    print(
        summary.get(
            "dataset_snapshot",
            "Snapshot date not available"
        )
    )

    print("\n8. COMPLETE COLUMN PROFILE")
    print("-" * 80)

    print(
        column_profile.to_string(index=False)
    )

    print("\n9. TOP 20 COLUMNS WITH MISSING VALUES")
    print("-" * 80)

    missing = (
        column_profile[
            column_profile["missing_count"] > 0
        ]
        .sort_values(
            "missing_percentage",
            ascending=False
        )
        .head(20)
    )

    print(
        missing[
            [
                "column_name",
                "missing_count",
                "missing_percentage"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 80)
    print("DATA INGESTION COMPLETED SUCCESSFULLY")
    print("No rows or columns were removed.")
    print("No cleaning or transformations were applied.")
    print("Reports saved to reports/metrics/")
    print("=" * 80)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    dataframe, metadata = load_dataset_from_s3()

    integrity_results = verify_local_dataset(
        metadata["sha256"]
    )

    summary = inspect_dataset(dataframe)

    column_profile = generate_column_profile(
        dataframe
    )

    save_reports(
        dataframe=dataframe,
        metadata=metadata,
        integrity_results=integrity_results,
        summary=summary,
        column_profile=column_profile
    )

    print_summary(
        metadata=metadata,
        integrity_results=integrity_results,
        summary=summary,
        column_profile=column_profile
    )


if __name__ == "__main__":
    main()
