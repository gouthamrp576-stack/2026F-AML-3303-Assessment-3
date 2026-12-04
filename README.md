# StayWise — Airbnb Listing Price Prediction with MLflow and AWS S3

**Course:** AML-3303 — Software Tools and Emerging Technologies  
**Assessment:** Assessment 3  
**Dataset:** Inside Airbnb — Toronto, Canada    

---

## 1. Project Overview

StayWise is a machine learning-based Airbnb nightly price prediction system designed to assist property hosts in estimating suitable listing prices based on property characteristics, geographical location, amenities, host information, booking restrictions and review history.

This project implements a complete end-to-end machine learning workflow integrating AWS S3 for raw dataset storage, Boto3 for programmatic cloud data retrieval, Scikit-learn for preprocessing and regression, and MLflow for experiment tracking, model management and registration.

Multiple regression algorithms were evaluated using both original and logarithmically transformed target prices. Hyperparameter tuning was performed on the most promising model families.

The best-performing model was selected exclusively using validation performance and evaluated on a separate held-out test dataset containing previously unseen hosts.

The selected model was successfully registered in MLflow Model Registry and verified for reusable inference.

### Project Highlights

| Component | Final Result |
|---|---|
| Original dataset | 22,050 listings |
| Original dataset features | 90 columns |
| Cleaned modelling dataset | 16,760 listings |
| Approved raw input features | 31 |
| Engineered features | 66 |
| Transformed model features | 248 |
| Baseline experiments | 12 |
| Hyperparameter tuning experiments | 10 |
| Successful model development experiments | 22 |
| Best model | LightGBM with logarithmic target |
| Validation RMSE | 238.8980 |
| Test RMSE | 258.8493 |
| Test MAE | 70.7634 |
| Test R² | 0.3428 |
| Registered model version | 1 |
| Registered model alias | champion |
| Registered inference verification | Passed |

---

## 2. Business Problem and Project Objectives

### 2.1. Business Problem

Airbnb hosts face challenges when determining appropriate nightly prices for their properties. Prices depend on several interconnected factors, including location, accommodation capacity, available amenities, property type, booking restrictions and host characteristics.

An excessively high listing price may discourage potential guests, while an excessively low price may reduce potential revenue.

StayWise aims to provide data-driven nightly price estimates based on observed Airbnb listing characteristics.

The system predicts observed market listing prices rather than mathematically optimal revenue-maximizing prices.

### 2.2. Project Objectives

- Store the original Airbnb dataset securely in AWS S3.
- Retrieve the complete dataset programmatically using Boto3.
- Verify data integrity using SHA-256 checksums.
- Perform comprehensive exploratory data analysis.
- Identify missing values, duplicate records, outliers and potential data leakage.
- Develop meaningful numerical and categorical features.
- Implement a reusable preprocessing pipeline.
- Train and compare multiple regression algorithms.
- Track model parameters, metrics and artifacts using MLflow.
- Perform targeted hyperparameter tuning.
- Select the best model using validation RMSE.
- Evaluate the selected model on a held-out test dataset.
- Register the best-performing model in MLflow Model Registry.
- Verify registered model inference using raw Airbnb listing inputs.

---

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| AWS S3 | Cloud-based raw dataset storage |
| AWS CLI | AWS authentication and storage verification |
| Boto3 | Programmatic dataset retrieval |
| Pandas | Data processing and analysis |
| NumPy | Numerical computation |
| SciPy | Scientific computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing, feature engineering, regression and evaluation |
| XGBoost | Gradient-boosted regression |
| LightGBM | Efficient gradient-boosted regression |
| MLflow 3.18.0 | Experiment tracking and Model Registry |
| SQLite | MLflow metadata backend |
| Cloudpickle | Complete model pipeline serialization |
| Python-dotenv | Environment configuration |
| Pytest | Automated software testing |
| Git | Version control |
| GitHub | Repository hosting and assessment submission |

---

## 4. Project Architecture

```mermaid
flowchart TD
    A[AWS S3 Raw Dataset] --> B[Boto3 Data Ingestion]
    B --> C[SHA-256 Integrity Verification]
    C --> D[Exploratory Data Analysis]
    D --> E[Data Cleaning and Feature Selection]
    E --> F[Host-Grouped Data Splitting]

    F --> G[Training Dataset]
    F --> H[Validation Dataset]
    F --> I[Held-Out Test Dataset]

    G --> J[Feature Engineering]
    J --> K[Training-Fitted Preprocessing]
    K --> L[Regression Model Training]

    L --> M[MLflow Experiment Tracking]
    H --> N[Validation Evaluation]
    L --> N
    N --> M

    M --> O[Hyperparameter Tuning]
    O --> P[Final Model Selection]
    P --> Q[Held-Out Test Evaluation]
    I --> Q

    Q --> R[MLflow Model Registry]
    R --> S[Champion Model Version 1]
    S --> T[Registered Model Inference]
```

The architecture separates data ingestion, exploratory analysis, data preparation, model training, hyperparameter tuning and final model registration into reusable Python modules.

All learned preprocessing transformations are fitted exclusively on training data.

---

## 5. Dataset Collection and AWS S3 Storage

The dataset was obtained from the [Inside Airbnb data portal](https://insideairbnb.com/get-the-data/) using the detailed Toronto listings dataset.

The original dataset was downloaded in compressed CSV format and uploaded to AWS S3 without modifying its contents.

### 5.1. AWS S3 Configuration

| Property | Value |
|---|---|
| Bucket name | staywise-airbnb-aml3303-2026-gk |
| AWS region | us-east-1 |
| Region name | US East (N. Virginia) |
| Object key | airbnb/raw_data/listings.csv |
| Storage class | Standard |
| File type | CSV |
| Exact file size | 62,956,198 bytes |
| Server-side encryption | AES256 |

**S3 URI:**

```text
s3://staywise-airbnb-aml3303-2026-gk/airbnb/raw_data/listings.csv
```

The raw dataset is retrieved using Boto3 and an authorized AWS authentication profile. AWS access credentials are not embedded in the source code.

### 5.2. AWS S3 Implementation Evidence

![AWS S3 Dataset Storage](reports/screenshots/01_aws_s3_dataset.png)

*Figure: Original Airbnb listings.csv stored in AWS S3, showing the object path, region, size and storage configuration.*

### 5.3. Original Dataset Statistics

| Statistic | Value |
|---|---:|
| Total listings | 22,050 |
| Original columns | 90 |
| Total data cells | 1,984,500 |
| Missing values | 431,415 |
| Overall missing percentage | 21.74% |
| Duplicate records | 0 |
| Unique listing identifiers | 22,050 |
| Unique hosts | 14,544 |
| Unique neighbourhoods | 140 |
| Unique property types | 54 |
| Unique room types | 4 |
| Completely missing columns | 14 |

### 5.4. Data Integrity Verification

SHA-256 checksums were calculated for three versions of the dataset:

1. Original local listings.csv.
2. Decompressed listings.csv.gz.
3. Dataset retrieved programmatically from AWS S3.

All three checksums matched.

**Verified SHA-256:**

```text
7db4b338bfb024c13a154f183b53c5416fbd6e134640255cc267edb6325d551b
```

This confirms that the dataset stored and retrieved from AWS S3 contains the same data as the original downloaded dataset.

The model development workflow uses datasets derived from this verified cloud ingestion process.

---

## 6. Exploratory Data Analysis

Comprehensive exploratory data analysis was performed to understand dataset characteristics and identify appropriate preprocessing strategies.

The EDA process included:

- Dataset dimensions and column profiling.
- Missing value distributions.
- Duplicate listing identification.
- Nightly price distribution.
- Price skewness and outlier analysis.
- Room type and property type comparisons.
- Neighbourhood-level pricing patterns.
- Geographical price distribution.
- Guest capacity, bedrooms and beds analysis.
- Bathroom text analysis.
- Amenity frequency analysis.
- Host characteristics and review history.
- Booking restriction analysis.
- Pearson and Spearman correlation analysis.
- Target availability and potential selection bias.
- Data leakage investigation.

### 6.1. Nightly Price Distribution

| Statistic | Value |
|---|---:|
| Original listings | 22,050 |
| Valid target prices | 16,760 |
| Missing target prices | 5,290 |
| Minimum price | $17.31 |
| Mean price | $239.53 |
| Median price | $161.00 |
| Maximum price | $9,049.10 |
| Standard deviation | $323.70 |
| First quartile | $90.00 |
| Third quartile | $310.00 |
| Interquartile range | $220.00 |
| IQR upper boundary | $640.00 |
| Potential IQR outliers | 698 |

The target variable exhibited a strongly right-skewed distribution, with a relatively small number of exceptionally expensive listings.

![Nightly Price Distribution](reports/figures/02_price_distribution_p99.png)

*Figure: Nightly price distribution up to the 99th percentile for visualization purposes.*

### 6.2. Price Percentiles

| Percentile | Nightly Price |
|---|---:|
| 1st | $32.56 |
| 5th | $42.38 |
| 10th | $53.77 |
| 25th | $90.00 |
| 50th | $161.00 |
| 75th | $310.00 |
| 90th | $467.61 |
| 95th | $599.52 |
| 99th | $1,148.10 |

### 6.3. Logarithmic Target Transformation

Because the target distribution was highly skewed, logarithmic target transformation was investigated.

The transformation applied was:

```text
Transformed target = log(1 + price)
```

Predictions were converted back to the original monetary scale using:

```text
Predicted price = exp(predicted log price) - 1
```

| Target Representation | Training Skewness |
|---|---:|
| Original prices | 11.5598 |
| Log-transformed prices | 0.2075 |

The transformation substantially reduced the asymmetry of the training target distribution.

![Logarithmic Price Distribution](reports/figures/03_log_price_distribution.png)

Both original and logarithmic target representations were compared experimentally.

All primary evaluation metrics were calculated on the original nightly price scale.

### 6.4. Missing Value Analysis

Fourteen original columns were completely missing.

The most significant missing value issue was the target variable, price, with 5,290 missing values representing approximately 23.99% of the dataset.

![Missing Value Analysis](reports/figures/05_missing_values.png)

Missing target prices were not imputed because artificial target values could distort supervised model training.

### 6.5. Data Leakage Investigation

Several original dataset fields contained information directly or indirectly derived from the target price.

The nightly price quote field matched the target price exactly across all 16,757 comparable records.

| Feature | Pearson Correlation with Target |
|---|---:|
| price_quote_price_per_night | 1.0000 |
| price_quote_total_price | 0.5615 |
| estimated_revenue_l365d | 0.4141 |

The following features were explicitly excluded:

- price_quote_price_per_night
- price_quote_total_price
- price_quote_raw
- price_quote_checkin_date
- price_quote_checkout_date
- estimated_revenue_l365d

Listing identifiers, host identifiers and other inappropriate predictive attributes were also excluded.

An explicit feature allowlist was implemented to ensure that only approved independent features enter the machine learning pipeline.

### 6.6. Correlation Analysis

Both Pearson and Spearman correlation analysis were conducted to investigate relationships between numerical predictors and nightly prices.

| Feature | Spearman Correlation |
|---|---:|
| Guest capacity | 0.6641 |
| Beds | 0.5691 |
| Bedrooms | 0.4890 |
| Reviews per month | 0.4362 |
| Amenities count | 0.3742 |
| Number of reviews | 0.2285 |
| Overall review rating | 0.0529 |
| Latitude | -0.3273 |
| Host listings count | -0.3774 |
| Minimum nights | -0.5374 |

![Correlation Heatmap](reports/figures/17_correlation_heatmap.png)

Guest capacity, bedrooms and beds demonstrated meaningful positive associations with listing prices. Minimum stay duration exhibited a substantial negative association.

These relationships are descriptive associations and do not establish causality.

---

## 7. Data Cleaning and Feature Engineering

### 7.1. Data Cleaning

The original dataset contained 22,050 listings.

The data cleaning process included:

- Exact duplicate record detection.
- Duplicate listing identifier validation.
- Missing listing identifier validation.
- Missing host identifier validation.
- Conversion of currency-formatted target strings into numerical values.
- Removal of missing or invalid target values.
- Selection of approved independent predictive features.
- Exclusion of price-derived fields and identifiers.

| Cleaning Operation | Records |
|---|---:|
| Original listings | 22,050 |
| Duplicate records removed | 0 |
| Missing listing identifiers removed | 0 |
| Missing host identifiers removed | 0 |
| Missing target prices removed | 5,290 |
| Unparseable target prices | 0 |
| Zero target prices | 0 |
| Negative target prices | 0 |
| Valid positive price outliers removed | 0 |
| Final cleaned listings | 16,760 |

The cleaned dataset retained approximately 76.01% of the original listings.

### 7.2. Bathroom Feature Engineering

The original numerical bathrooms column was completely missing.

Bathroom counts were recovered from the bathrooms_text column using regular expressions and special handling for half-bath descriptions.

| Original Text | Extracted Count |
|---|---:|
| 1 bath | 1.0 |
| 2 baths | 2.0 |
| 1 private bath | 1.0 |
| 1 shared bath | 1.0 |
| 1.5 baths | 1.5 |
| Shared half-bath | 0.5 |
| Private half-bath | 0.5 |

Additional indicators were created to distinguish shared and private bathroom descriptions.

In the training dataset, 11,727 bathroom counts were successfully recovered, leaving only 23 missing values for imputation.

### 7.3. Amenities Feature Engineering

The original amenities feature contained serialized lists of property amenities.

All 22,050 amenity fields were successfully parsed during exploratory analysis, revealing 4,889 unique amenity descriptions.

Instead of creating thousands of individual sparse features, meaningful amenity categories were extracted.

| Amenity | Original Dataset Coverage |
|---|---:|
| Smoke alarm | 96.81% |
| Wi-Fi | 92.89% |
| Kitchen | 90.80% |
| Carbon monoxide alarm | 86.79% |
| Air conditioning | 68.09% |
| Washer | 59.82% |
| Dedicated workspace | 57.59% |
| Self check-in | 53.44% |
| Heating | 53.03% |
| Dishwasher | 49.27% |
| Free parking on premises | 33.10% |

![Common Airbnb Amenities](reports/figures/12_top_amenities.png)

Engineered amenities features include total amenity count, Wi-Fi, kitchen, heating, air conditioning, laundry facilities, parking, workspace, television, pool, hot tub, gym and safety facilities.

### 7.4. Additional Engineered Features

Additional features include:

- Host experience in months.
- Host account age in months.
- Beds per guest.
- Bedrooms per guest.
- Bathrooms per guest.
- Review availability indicator.
- Missing rating indicator.
- Long-term listing indicator.
- Unlimited-stay placeholder indicator.
- Haversine distance from a fixed downtown Toronto reference point.

The final feature engineering process transforms 31 approved raw inputs into 66 model features.

| Feature Type | Count |
|---|---:|
| Approved raw inputs | 31 |
| Numerical model features | 60 |
| Categorical model features | 6 |
| Total engineered model features | 66 |
| Final transformed features | 248 |

### 7.5. Missing Value Treatment

Numerical predictor values were handled using median imputation fitted exclusively on the training dataset.

Missing-value indicators were retained where applicable.

Categorical missing values were assigned a dedicated missing category.

Review frequency was set to zero for listings confirmed to have no reviews. Missing review ratings were not treated as zero-star ratings.

### 7.6. Outlier Handling

Valid positive target prices were preserved because expensive listings may represent genuine premium accommodation.

Selected skewed numerical predictors were clipped using the first and ninety-ninth percentiles calculated exclusively from training data.

| Feature | Lower Boundary | Upper Boundary |
|---|---:|---:|
| Host listings count | 1 | 167 |
| Minimum nights | 1 | 90 |
| Maximum nights | 10 | 1,125 |
| Number of reviews | 0 | 340 |
| Reviews in last 12 months | 0 | 67 |
| Reviews in last 30 days | 0 | 9 |
| Reviews per month | 0 | 8.05 |

The booking restriction value 2,147,483,647 was treated as a suspected unlimited-stay system placeholder rather than a valid stay duration.

Selected skewed predictors were also transformed using log1p.

---

## 8. Data Splitting and Preprocessing

### 8.1. Host-Grouped Data Splitting

Host-grouped splitting was implemented using Scikit-learn GroupShuffleSplit with random seed 42.

Unlike conventional random row splitting, host-grouped splitting prevents listings belonging to the same host from appearing across multiple datasets.

| Dataset | Listings | Unique Hosts | Percentage |
|---|---:|---:|---:|
| Training | 11,750 | 7,767 | 70.11% |
| Validation | 2,493 | 1,665 | 14.87% |
| Testing | 2,517 | 1,665 | 15.02% |
| Total | 16,760 | 11,097 | 100.00% |

Validation checks confirmed:

- Zero training-validation host overlap.
- Zero training-test host overlap.
- Zero validation-test host overlap.
- Zero listing identifier overlap.
- All valid cleaned listings preserved.

The test dataset was reserved for final model evaluation and was not used for model selection or hyperparameter tuning.

### 8.2. Reusable Preprocessing Pipeline

The complete Scikit-learn preprocessing pipeline consists of:

1. Raw feature engineering.
2. Training-only quantile clipping.
3. Logarithmic predictor transformations.
4. Numerical median imputation.
5. Missing-value indicators.
6. StandardScaler numerical standardization.
7. Categorical missing-value handling.
8. One-hot encoding.
9. Rare category grouping.
10. Unknown category handling.

Rare categorical values were grouped using a minimum frequency of 10.

Unknown categories encountered during inference were handled through OneHotEncoder.

### 8.3. Final Dataset Dimensions

| Dataset | Raw Input Shape | Transformed Shape |
|---|---|---|
| Training | 11,750 × 31 | 11,750 × 248 |
| Validation | 2,493 × 31 | 2,493 × 248 |
| Testing | 2,517 × 31 | 2,517 × 248 |

The transformed datasets contained zero missing values and zero infinite values.

All learned preprocessing transformations were fitted exclusively on training data and subsequently applied to validation and testing inputs.

---

## 9. Machine Learning Model Development

Seven estimator types were investigated:

| Model | Purpose |
|---|---|
| Dummy Regressor | Constant-price baseline |
| Linear Regression | Basic linear relationship modelling |
| Ridge Regression | Regularized linear regression |
| Random Forest | Nonlinear ensemble regression |
| Gradient Boosting | Sequential error correction |
| XGBoost | Advanced regularized gradient boosting |
| LightGBM | Efficient gradient-boosted decision trees |

Twelve baseline experiments were conducted using original and logarithmic target representations.

Ten additional hyperparameter tuning experiments were performed for LightGBM, XGBoost and Ridge Regression.

### 9.1. Evaluation Metrics

The following metrics were recorded:

| Metric | Description |
|---|---|
| MAE | Average absolute prediction error |
| MSE | Average squared prediction error |
| RMSE | Square root of mean squared error |
| R² | Proportion of observed target variation explained |
| RMSLE | Logarithmic prediction error |
| Median Absolute Error | Median magnitude of prediction errors |
| Mean Prediction Bias | Systematic overprediction or underprediction |
| Training Duration | Model fitting duration |
| Prediction Duration | Model inference duration |

RMSE was selected as the primary model selection metric because it penalizes large pricing errors more heavily.

MAE was used as the secondary selection criterion.

### 9.2. Baseline Experiment Results

| Rank | Model | Target | Train RMSE | Validation RMSE | Validation MAE |
|---:|---|---|---:|---:|---:|
| 1 | LightGBM | Log | 224.02 | 239.07 | 66.63 |
| 2 | Ridge | Log | 266.07 | 240.09 | 70.54 |
| 3 | XGBoost | Log | 230.04 | 240.47 | 67.18 |
| 4 | Random Forest | Log | 220.75 | 243.42 | 68.07 |
| 5 | Gradient Boosting | Log | 254.53 | 243.97 | 69.88 |
| 6 | Gradient Boosting | Original | 230.86 | 245.33 | 81.69 |
| 7 | XGBoost | Original | 182.72 | 245.93 | 79.79 |
| 8 | Random Forest | Original | 168.45 | 249.57 | 80.97 |
| 9 | Ridge | Original | 268.32 | 249.89 | 99.01 |
| 10 | LightGBM | Original | 169.18 | 251.02 | 84.71 |
| 11 | Linear Regression | Original | 267.95 | 251.54 | 101.44 |
| 12 | Dummy Regressor | Original | 330.20 | 295.94 | 154.77 |

All 12 baseline experiments completed successfully.

Total baseline execution duration: approximately 139.79 seconds.

![Baseline Regression Model Comparison](reports/figures/19_model_comparison_rmse.png)

### 9.3. Original Versus Logarithmic Target Comparison

| Model | Original RMSE | Log RMSE | RMSE Improvement |
|---|---:|---:|---:|
| LightGBM | 251.02 | 239.07 | 4.76% |
| Ridge | 249.89 | 240.09 | 3.92% |
| Random Forest | 249.57 | 243.42 | 2.47% |
| XGBoost | 245.93 | 240.47 | 2.22% |
| Gradient Boosting | 245.33 | 243.97 | 0.55% |

Logarithmic target transformation improved validation RMSE across all five model families evaluated on both target scales.

![Target Transformation Comparison](reports/figures/24_target_transformation_comparison.png)

### 9.4. Overfitting Analysis

Several original-target tree-based models achieved substantially lower training RMSE but higher validation RMSE.

For example, the original LightGBM configuration produced a training-validation RMSE gap of approximately 81.84, while the logarithmic configuration reduced the gap to approximately 15.05.

This is consistent with better generalization under the logarithmic target representation, although differences between the training and validation target distributions also influence these gaps.

![Training and Validation RMSE](reports/figures/23_train_validation_rmse.png)

---

## 10. Hyperparameter Tuning

The three strongest model families were selected for targeted hyperparameter tuning.

The tuning experiments investigated:

- Learning rate.
- Number of estimators.
- Tree depth.
- Number of leaves.
- Minimum child samples.
- Row and column sampling.
- L1 and L2 regularization.
- Ridge regularization strength.

### 10.1. Tuning Experiments

| Experiment | Model Configuration | Validation RMSE |
|---|---|---:|
| 13 | LightGBM Log Regularized | 240.8950 |
| 14 | LightGBM Log Slow Learning | 238.8980 |
| 15 | LightGBM Log Larger Trees | 240.1891 |
| 16 | XGBoost Log Shallow | 241.2151 |
| 17 | XGBoost Log Slow Learning | 240.0885 |
| 18 | XGBoost Log Regularized | 241.4608 |
| 19 | Ridge Log Alpha 0.1 | 239.8128 |
| 20 | Ridge Log Alpha 1 | 239.8608 |
| 21 | Ridge Log Alpha 50 | 240.3620 |
| 22 | Ridge Log Alpha 100 | 240.5572 |

All ten tuning experiments completed successfully.

### 10.2. Baseline Versus Tuned Models

| Model Family | Best Baseline RMSE | Best Tuned RMSE | Improvement |
|---|---:|---:|---:|
| LightGBM | 239.0743 | 238.8980 | 0.074% |
| Ridge | 240.0948 | 239.8128 | 0.117% |
| XGBoost | 240.4671 | 240.0885 | 0.157% |

Hyperparameter tuning produced marginal improvements over the strongest initial configurations.

The logarithmic target transformation contributed substantially more to validation RMSE improvement than the tested hyperparameter adjustments.

![Baseline Versus Tuned Models](reports/figures/27_baseline_vs_tuned.png)

### 10.3. Final Experiment Comparison

A total of 22 successful regression experiments were compared using validation RMSE.

![Final Model Comparison](reports/figures/25_final_model_comparison_rmse.png)

The complete ranked comparison is available in:

```text
reports/metrics/final_model_comparison.csv
```

---

## 11. Final Selected Model

The final selected experiment was:

```text
14-LightGBM-Log-Slow-Learning
```

The model was selected because it achieved the lowest validation RMSE among all 22 completed regression experiments.

### 11.1. Selected Hyperparameters

| Hyperparameter | Value |
|---|---|
| n_estimators | 650 |
| learning_rate | 0.025 |
| num_leaves | 31 |
| max_depth | -1 |
| min_child_samples | 20 |
| subsample | 0.8 |
| subsample_freq | 1 |
| colsample_bytree | 0.8 |
| reg_alpha | 0.1 |
| reg_lambda | 2.0 |
| objective | regression |
| Target transformation | log1p |
| Random seed | 42 |

### 11.2. Winning Model Performance

| Metric | Value |
|---|---:|
| Training RMSE | 222.2235 |
| Training MAE | 52.4740 |
| Training R² | 0.5471 |
| Validation RMSE | 238.8980 |
| Validation MAE | 66.2963 |
| Validation RMSE improvement over dummy | 19.28% |
| Validation MAE improvement over dummy | 57.16% |

The selected model improved validation prediction accuracy substantially compared with the Dummy Regressor.

---

## 12. MLflow Experiment Tracking

MLflow was configured using a local tracking server with a SQLite metadata backend and local model artifact storage.

| Configuration | Value |
|---|---|
| MLflow version | 3.18.0 |
| Tracking URI | http://127.0.0.1:5000 |
| Experiment name | StayWise-Airbnb-Price-Prediction |
| Experiment ID | 4 |
| Metadata backend | SQLite |
| Artifact storage | Local mlartifacts directory |
| Successful baseline experiments | 12 |
| Successful tuning experiments | 10 |
| Final evaluation-only runs | 1 |

Every successful model development experiment recorded:

- Model family.
- Target transformation.
- Configured hyperparameters.
- Random seed.
- Dataset S3 URI and SHA-256 checksum.
- Training and validation dataset sizes.
- Data splitting methodology.
- Preprocessing configuration.
- Training and validation metrics.
- Model execution duration.
- Prediction reports.
- Subgroup evaluation reports.
- Actual versus predicted plots.
- Residual analysis.
- Error distribution plots.
- Complete serialized machine learning pipeline.
- Model input and output signature.
- Required model dependencies.

### 12.1. MLflow Experiment Runs

![MLflow Experiment Runs](reports/screenshots/ml_flow_runs1.png)

*Figure: MLflow experiment runs showing baseline regression configurations and additional hyperparameter tuning experiments.*

### 12.2. Complete Experiment History

![Complete MLflow Experiment History](reports/screenshots/mlflow_RUNS.png)

*Figure: Complete experiment history, including successful baseline and tuning runs, the final held-out test evaluation, the smoke test and earlier troubleshooting attempts.*

Earlier unsuccessful execution attempts were retained in MLflow for troubleshooting purposes and excluded from the final ranked model comparison.

Only the 22 successful model development experiments were used for final model selection.

### 12.3. Logged Machine Learning Models

![MLflow Logged Models](reports/screenshots/ml_flow_models.png)

*Figure: Logged MLflow models showing model readiness, source experiment runs and the association between the selected LightGBM model and its registered model version.*

### 12.4. Winning Model Metrics and Parameters

![Winning Model Metrics and Hyperparameters](reports/screenshots/resgistered_model_inference.png)

*Figure: Winning logged LightGBM model showing training metrics, dataset provenance, preprocessing parameters, selected hyperparameters and its registered model version.*

### 12.5. Logged Artifacts

The individual MLflow runs contain configuration files, evaluation reports and diagnostic plots.

```text
Run artifacts/
├── configuration/
│   ├── model_config.json
│   ├── preprocessing.json
│   └── transformed_features.json
├── data/
│   └── dataset_metadata.json
├── evaluation/
│   ├── metrics.json
│   ├── validation_predictions.csv
│   └── validation_subgroup_metrics.csv
└── plots/
    ├── actual_vs_predicted.png
    ├── residual_analysis.png
    └── error_distribution.png
```

The complete trained pipeline is stored as a logged MLflow model.

---

## 13. Final Held-Out Test Evaluation

The exact selected LightGBM model was retrieved from MLflow and evaluated on the held-out test dataset.

The test dataset contained 2,517 listings belonging to 1,665 hosts who were not present in the training or validation datasets.

No additional model fitting or hyperparameter tuning was performed during final evaluation.

### 13.1. Final Test Metrics

| Metric | Selected Model |
|---|---:|
| Test listings | 2,517 |
| Unique test hosts | 1,665 |
| MAE | 70.7634 |
| MSE | 67,002.9712 |
| RMSE | 258.8493 |
| R² | 0.3428 |
| RMSLE | 0.3730 |
| Median absolute error | 28.7153 |
| Mean prediction bias | -23.9275 |
| Negative predictions | 0 |

### 13.2. Comparison Against Dummy Baseline

| Metric | Dummy Regressor | Final LightGBM | Improvement |
|---|---:|---:|---:|
| Test MAE | 162.1697 | 70.7634 | 56.36% |
| Test RMSE | 319.2968 | 258.8493 | 18.93% |
| Test RMSLE | 0.9087 | 0.3730 | 58.96% |
| Test R² | Approximately 0 | 0.3428 | Improved |

The selected model substantially outperformed constant-price prediction on the held-out test dataset.

![Final Test Comparison](reports/figures/33_final_test_vs_dummy.png)

### 13.3. Interpretation of Final Results

The final test MAE indicates that the model's predictions differ from actual listing prices by approximately $70.76 per night on average.

The median absolute error is considerably lower, at approximately $28.72. This suggests that typical prediction errors are smaller than the overall mean absolute error, with a subset of large errors increasing the average.

The negative mean prediction bias of approximately $23.93 indicates that the model tends to underestimate actual nightly prices overall.

The substantial difference between MAE and RMSE indicates that some listings have particularly large prediction errors.

The final test R² of 0.3428 indicates that the model explains approximately 34.28% of the observed variation in listing prices within the held-out dataset.

### 13.4. MLflow Final Test Evaluation Evidence

![MLflow Final Held-Out Test Evaluation](reports/screenshots/final_test_metrics.png)

*Figure: Completed final evaluation-only MLflow run displaying test metrics, Dummy Regressor comparison, dataset provenance, selected model parameters and registered model verification tags.*

### 13.5. Actual Versus Predicted Prices

![Actual Versus Predicted Prices](reports/figures/29_final_test_actual_vs_predicted.png)

This visualization compares actual listing prices with the model's predicted prices.

Predictions closer to the diagonal reference line represent smaller prediction errors.

### 13.6. Residual Analysis

![Final Test Residual Analysis](reports/figures/30_final_test_residuals.png)

Residual analysis was performed to identify systematic prediction errors and investigate variations in model accuracy across different price levels.

### 13.7. Error Distribution

![Final Test Error Distribution](reports/figures/31_final_test_error_distribution.png)

### 13.8. Subgroup Evaluation

Additional evaluation was conducted across:

- Room types.
- Listings with and without reviews.
- Short-term and long-term listing restrictions.
- Actual nightly price bands.

![Price Band Error Analysis](reports/figures/34_final_test_price_band_errors.png)

![Review Availability Analysis](reports/figures/35_final_test_review_status.png)

The no-review subgroup provides an approximation of cold-start model performance, although listings without reviews are not necessarily newly created listings.

Detailed subgroup metrics are available in:

```text
reports/metrics/final_test_subgroup_metrics.csv
```

---

## 14. Feature Importance

LightGBM gain-based feature importance was extracted from the fitted final model.

Gain-based importance measures the contribution of individual transformed features to the reduction of the model's training objective through tree splits.

![Final Feature Importance](reports/figures/32_final_feature_importance.png)

The complete ranked feature importance report is available in:

```text
reports/metrics/final_feature_importance.csv
```

Feature importance provides insight into which features the model uses for prediction. It does not establish a causal relationship between individual features and listing prices.

---

## 15. MLflow Model Registry

The best-performing complete machine learning pipeline was successfully registered in MLflow Model Registry.

### 15.1. Registered Model Details

| Registry Property | Value |
|---|---|
| Registered model name | StayWise-Airbnb-Price-Predictor |
| Registered version | 1 |
| Model alias | champion |
| Source experiment | 14-LightGBM-Log-Slow-Learning |
| Model family | LightGBM |
| Target transformation | log1p |
| Validation RMSE | 238.8980 |
| Test RMSE | 258.8493 |
| Test MAE | 70.7634 |
| Test R² | 0.3428 |
| Registered model inference | Passed |

**Version-specific model URI:**

```text
models:/StayWise-Airbnb-Price-Predictor/1
```

**Champion alias URI:**

```text
models:/StayWise-Airbnb-Price-Predictor@champion
```

### 15.2. Model Registry Implementation Evidence

![Registered Winning Model](reports/screenshots/ml_flow_winning_model.png)

*Figure: Registered model version 1, champion alias, source experiment, final evaluation metrics and successful inference verification.*

### 15.3. Registered Pipeline Architecture

```mermaid
flowchart TD
    A[Raw Listing Inputs: 31 Features]
    A --> B[Airbnb Feature Engineering]
    B --> C[66 Numerical and Categorical Features]
    C --> D[Imputation and Outlier Treatment]
    D --> E[Scaling and One-Hot Encoding]
    E --> F[248 Transformed Features]
    F --> G[LightGBM Regressor]
    G --> H[Inverse Logarithmic Transformation]
    H --> I[Predicted Nightly Price]
```

The registered model contains the complete preprocessing and regression pipeline rather than only the fitted LightGBM estimator.

This ensures that future predictions can be generated directly from raw listing characteristics without separately executing manual preprocessing steps.

---

## 16. Registered Model Inference

The registered model was successfully loaded using its champion alias.

Inference verification included:

1. Loading the exact registered model version.
2. Comparing registered predictions against the original logged model.
3. Loading the model through the champion alias.
4. Verifying predictions on held-out test inputs.
5. Generating predictions for three fictional new Airbnb listings.
6. Checking that generated predictions were finite and positive.

The registered inference verification completed successfully.

### 16.1. Example Inference Code

The following example loads the registered model and predicts prices using the synthetic listing inputs generated during final evaluation.

```python
import mlflow
import pandas as pd

from src.train import normalize_model_inputs

mlflow.set_tracking_uri("http://127.0.0.1:5000")

model_uri = (
    "models:/StayWise-Airbnb-Price-Predictor@champion"
)

model = mlflow.pyfunc.load_model(model_uri)

listing_inputs = pd.read_csv(
    "reports/metrics/registered_model_example_inputs.csv"
)

listing_inputs = normalize_model_inputs(listing_inputs)

predictions = model.predict(listing_inputs)

print("Predicted nightly prices:")

for prediction in predictions:
    print(f"${prediction:.2f}")
```

The generated prediction results are available in:

```text
reports/metrics/registered_model_predictions.csv
```

This demonstrates local registered model inference rather than deployment to a public production endpoint.

---

## 17. Repository Structure

```text
2026F-AML-3303-Assessment-3/
│
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   │   ├── Exploratory analysis visualizations
│   │   ├── Model comparison visualizations
│   │   └── Final evaluation visualizations
│   │
│   ├── metrics/
│   │   ├── data_ingestion_summary.json
│   │   ├── eda_summary.json
│   │   ├── data_cleaning_summary.json
│   │   ├── data_split_summary.json
│   │   ├── feature_engineering_summary.json
│   │   ├── preprocessing_summary.json
│   │   ├── model_comparison.csv
│   │   ├── model_training_summary.json
│   │   ├── tuning_comparison.csv
│   │   ├── final_model_comparison.csv
│   │   ├── final_model_selection.json
│   │   ├── final_test_evaluation.json
│   │   ├── final_test_subgroup_metrics.csv
│   │   ├── final_feature_importance.csv
│   │   ├── model_registry_summary.json
│   │   ├── registered_model_predictions.csv
│   │   └── final_project_summary.json
│   │
│   └── screenshots/
│       ├── 01_aws_s3_dataset.png
│       ├── final_test_metrics.png
│       ├── ml_flow_models.png
│       ├── ml_flow_runs1.png
│       ├── ml_flow_winning_model.png
│       ├── mlflow_RUNS.png
│       └── resgistered_model_inference.png
│
├── scripts/
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── exploratory_analysis.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── prepare_data.py
│   ├── evaluate.py
│   ├── model_factory.py
│   ├── train.py
│   ├── tune.py
│   └── finalize_model.py
│
└── tests/
    └── test_preprocessing.py
```

The raw and processed datasets, private environment files, local MLflow database and serialized model storage are excluded from Git version control.

Empty directories may not appear on GitHub because Git tracks files rather than empty directories.

### 17.1. Source Module Responsibilities

| Python Module | Responsibility |
|---|---|
| data_ingestion.py | AWS S3 retrieval and dataset integrity verification |
| exploratory_analysis.py | Exploratory analysis and visualization |
| feature_engineering.py | Raw listing feature transformations |
| preprocessing.py | Reusable numerical and categorical preprocessing |
| prepare_data.py | Data cleaning and host-grouped splitting |
| evaluate.py | Regression metrics and diagnostic visualizations |
| model_factory.py | Regression model configurations |
| train.py | Baseline model training and MLflow tracking |
| tune.py | Hyperparameter tuning and final model selection |
| finalize_model.py | Test evaluation, model registration and inference |
| test_preprocessing.py | Automated preprocessing tests |

---

## 18. Installation and Execution Instructions

### 18.1. Prerequisites

- Python 3.11 environment or the Python version compatible with the pinned project requirements.
- Conda or another Python environment manager.
- AWS account with authorized S3 dataset access.
- AWS CLI version 2 supporting browser-based authentication.
- Git.
- Internet access for dependency installation and AWS S3 retrieval.

### 18.2. Create a Python Environment

Open a terminal in the project directory.

```powershell
conda create -n airbnb-pricing python=3.11 -y

conda activate airbnb-pricing
```

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt

python -m pip check
```

### 18.3. Configure AWS Authentication

Configure the AWS region and output format.

```powershell
aws configure set region us-east-1 --profile airbnb

aws configure set output json --profile airbnb
```

Authenticate using an authorized AWS identity.

```powershell
aws login --profile airbnb
```

Verify the dataset object:

```powershell
aws s3api head-object --bucket staywise-airbnb-aml3303-2026-gk --key airbnb/raw_data/listings.csv --profile airbnb --region us-east-1
```

The S3 object requires authorized access.

Users reproducing the assessment without access to the original bucket can upload an identical copy of the dataset to their own authorized S3 bucket and modify the environment configuration accordingly.

The original dataset checksum should be verified to ensure comparable experimental results.

### 18.4. Configure Environment Variables

Create the local environment configuration file.

```powershell
Copy-Item .env.example .env
```

Configure the following variables:

```dotenv
AWS_PROFILE=airbnb
AWS_REGION=us-east-1

S3_BUCKET=staywise-airbnb-aml3303-2026-gk
S3_KEY=airbnb/raw_data/listings.csv

MLFLOW_TRACKING_URI=http://127.0.0.1:5000

MLFLOW_EXPERIMENT_NAME=StayWise-Airbnb-Price-Prediction

MLFLOW_REGISTERED_MODEL_NAME=StayWise-Airbnb-Price-Predictor

RANDOM_STATE=42
```

The `.env` file must remain excluded from Git version control.

AWS access keys and secret access keys should not be stored in source files.

### 18.5. Execute Data Ingestion

```powershell
python -m src.data_ingestion
```

This retrieves the dataset from AWS S3, verifies its integrity and generates initial dataset profiling reports.

### 18.6. Execute Exploratory Data Analysis

```powershell
python -m src.exploratory_analysis
```

The generated visualizations are stored in:

```text
reports/figures/
```

The generated analytical reports are stored in:

```text
reports/metrics/
```

### 18.7. Execute Data Preparation

```powershell
python -m src.prepare_data
```

The module generates:

```text
data/processed/cleaned_listings.csv
data/processed/train.csv
data/processed/validation.csv
data/processed/test.csv
data/processed/split_manifest.csv
```

It also validates host separation, feature engineering and preprocessing output quality.

### 18.8. Start MLflow Tracking Server

Open a separate terminal in the project directory.

```powershell
conda activate airbnb-pricing
```

Start MLflow:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --serve-artifacts --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

Keep the MLflow server running during model training, tuning, evaluation and inference.

Access the MLflow interface:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

### 18.9. Configure Windows Terminal Encoding

Windows users should configure UTF-8 output encoding to avoid errors when MLflow displays Unicode characters.

```powershell
$env:PYTHONUTF8 = "1"

$env:PYTHONIOENCODING = "utf-8"

[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
```

### 18.10. Verify Model Logging

Execute the single-model smoke test:

```powershell
python -u -m src.train --smoke-test
```

This verifies model training, MLflow tracking, model serialization, source-code packaging and model reloading.

### 18.11. Execute Baseline Regression Experiments

```powershell
python -u -m src.train
```

This executes the 12 baseline regression experiments.

### 18.12. Execute Hyperparameter Tuning

```powershell
python -u -m src.tune
```

This executes the ten tuning experiments and selects the best configuration using validation RMSE.

### 18.13. Execute Final Evaluation and Model Registration

```powershell
python -u -m src.finalize_model
```

This module:

- Loads the exact selected model.
- Evaluates the held-out test dataset.
- Generates final evaluation reports.
- Extracts feature importance.
- Performs subgroup error analysis.
- Logs final evaluation metrics to MLflow.
- Registers the selected model.
- Assigns the champion alias.
- Verifies registered model inference.

### ### 18.14. Automated Testing and Software Quality Verification

The project includes an automated Pytest test suite designed to validate the correctness and reliability of the data preparation and preprocessing pipeline.

Execute the tests using:

```powershell
python -m pytest tests -v
```

#### Verified Test Results

| Property | Result |
|---|---|
| Python version | 3.11.18 |
| Pytest version | 9.2.0 |
| Operating system | Windows |
| Total tests | 21 |
| Passed tests | 21 |
| Failed tests | 0 |
| Test success rate | 100% |
| Recorded test execution duration | 1.99 seconds |

#### Automated Test Coverage

| Test Category | Number of Tests | Result |
|---|---:|---|
| Bathroom count parsing | 9 | Passed |
| Missing bathroom handling | 1 | Passed |
| Amenities parsing and deduplication | 3 | Passed |
| Target price conversion | 1 | Passed |
| Data leakage prevention | 2 | Passed |
| Geographic distance calculation | 1 | Passed |
| Feature engineering | 1 | Passed |
| Quantile clipping | 1 | Passed |
| Preprocessing and unknown category handling | 1 | Passed |
| Host-grouped data splitting | 1 | Passed |
| **Total** | **21** | **All Passed** |

The final automated test execution confirmed:

```text
============================= 21 passed in 1.99s ==============================
```

The complete test execution report is available in [automated_test_results.txt](reports/metrics/automated_test_results.txt).

#### Dependency Verification

The project uses 16 explicitly version-pinned dependencies in `requirements.txt`.

Dependency compatibility was verified using:

```powershell
python -m pip check
```

Result:

```text
No broken requirements found.
```

#### Source Code Compilation

All source modules and test files were checked using:

```powershell
python -m compileall src tests
```

No Python syntax compilation errors were reported.

These checks demonstrate the correctness of the tested preprocessing functionality and the consistency of the project environment.

---

## 19. Generated Reports and Artifacts

### 19.1. Data Analysis Reports

| Report | Purpose |
|---|---|
| data_ingestion_summary.json | Dataset metadata and integrity verification |
| column_profile.csv | Original dataset column analysis |
| missing_values_summary.csv | Missing value analysis |
| raw_numeric_statistics.csv | Numerical descriptive statistics |
| eda_summary.json | Consolidated exploratory analysis |
| price_percentiles.csv | Target price percentiles |

### 19.2. Data Preparation Reports

| Report | Purpose |
|---|---|
| data_cleaning_summary.json | Cleaning decisions and retained records |
| data_split_summary.json | Host-grouped dataset statistics |
| feature_engineering_summary.json | Engineered feature information |
| engineered_feature_profile.csv | Engineered feature quality |
| preprocessing_summary.json | Final transformed feature dimensions |
| training_clipping_boundaries.csv | Training-only outlier boundaries |
| training_target_analysis.json | Training target distribution |

### 19.3. Model Development Reports

| Report | Purpose |
|---|---|
| model_comparison.csv | Baseline regression comparison |
| model_training_summary.json | Baseline execution summary |
| tuning_comparison.csv | Hyperparameter tuning results |
| final_model_comparison.csv | Combined ranking of 22 experiments |
| final_model_selection.json | Selected model and configuration |
| baseline_vs_tuned_models.csv | Model family improvements |

### 19.4. Final Evaluation Reports

| Report | Purpose |
|---|---|
| final_test_evaluation.json | Complete held-out evaluation |
| final_test_predictions.csv | Actual and predicted test prices |
| final_test_model_comparison.csv | Final model versus dummy baseline |
| final_test_subgroup_metrics.csv | Subgroup evaluation results |
| final_test_error_summary.json | Detailed prediction error analysis |
| final_feature_importance.csv | Ranked feature importance |
| model_registry_summary.json | Registered model details |
| registered_model_predictions.csv | Synthetic listing predictions |
| registered_model_inference_summary.json | Registered inference verification |
| final_project_summary.json | Consolidated final project results |

All these reports are generated programmatically by the implemented workflow.

---

## 20. Implementation Challenges and Solutions

| Challenge | Implemented Solution |
|---|---|
| Secure cloud data access | AWS authentication profiles and Boto3 |
| Raw dataset integrity | SHA-256 checksum verification |
| Missing target prices | Exclusion from supervised model development |
| Missing numerical bathroom information | Bathroom text extraction |
| Thousands of distinct amenities | Compact semantic amenity features |
| Price-derived target leakage | Explicit feature allowlist |
| Highly skewed target distribution | Original versus log-target experiments |
| Extreme booking restriction values | Placeholder handling and quantile clipping |
| Multiple properties per host | Host-grouped dataset splitting |
| High categorical cardinality | Rare category grouping |
| Missing predictor values | Training-only imputation |
| Unknown inference categories | Robust OneHotEncoder configuration |
| Windows Unicode encoding errors | UTF-8 console configuration |
| MLflow temporary directory permission errors | Clean temporary source-code staging |
| Model portability | Complete preprocessing and regression pipeline serialization |
| Reproducible model inference | MLflow Model Registry and champion alias |

The Windows compatibility issues were resolved and verified using a dedicated MLflow model logging smoke test before executing the final successful model development experiments.

---

## 21. Key Findings and Business Insights

### 21.1. Property Capacity Is an Important Pricing Factor

Exploratory correlation analysis revealed meaningful positive associations between nightly prices and accommodation capacity, bedroom count and bed count.

Larger properties generally exhibited higher listing prices in the observed dataset.

### 21.2. Amenities Provide Useful Predictive Information

The dataset contained a wide range of amenities, requiring compact feature engineering rather than direct encoding of every amenity description.

Facilities such as kitchens, parking, heating, air conditioning and premium amenities provide additional information beyond basic property characteristics.

### 21.3. Target Transformation Improves Performance

Logarithmic target transformation substantially reduced target skewness and improved validation RMSE across all five regression families evaluated on both target representations.

This was one of the most effective modelling decisions in the project.

### 21.4. Nonlinear Models Improve Prediction Accuracy

The best LightGBM configuration outperformed ordinary linear regression and the constant-price Dummy Regressor.

However, Ridge Regression also achieved competitive validation results, demonstrating that simpler regularized models remain useful comparison points.

### 21.5. Hyperparameter Tuning Provides Limited Additional Improvement

Targeted hyperparameter tuning produced only marginal improvements over the strongest baseline configurations.

The result demonstrates that additional model complexity and tuning do not necessarily produce substantial improvements.

### 21.6. The Final Model Outperforms Constant-Price Predictions

On the held-out test dataset, the final LightGBM model reduced:

- RMSE by approximately 18.93%.
- MAE by approximately 56.36%.

The model therefore provides meaningful predictive value compared with assigning the same average price to every listing.

### 21.7. Typical Errors Are Smaller Than Average Errors

The final median absolute error was approximately $28.72, compared with an average absolute error of $70.76.

This difference indicates that a subset of large prediction errors influences aggregate performance.

### 21.8. The Model Exhibits Underprediction Bias

The final mean prediction bias was approximately -$23.93.

This indicates that predicted prices are lower than actual prices on average. Future modelling improvements could investigate calibration and bias correction using independent validation data.

### 21.9. Registered Model Reusability

The final model was registered together with its feature engineering and preprocessing pipeline.

This allows the model to accept raw listing inputs without requiring users to manually reproduce the transformations.

---

## 22. Limitations and Future Improvements

### 22.1. Limitations

- The dataset represents a single Toronto snapshot rather than multiple seasonal periods.
- Approximately 24% of original listings lacked target prices, creating potential selection bias.
- The model may not generalize to other cities without additional training.
- The final model explains approximately 34.28% of held-out price variation, leaving substantial unexplained variation.
- Large prediction errors remain for a subset of properties.
- Review history may not exist for genuinely new listings.
- Amenity keyword matching cannot perfectly classify every possible amenity description.
- Logarithmic target transformation may contribute to underprediction of expensive properties.
- Full-dataset descriptive analysis was conducted before splitting, although learned preprocessing and model selection excluded test data.
- The test dataset was drawn from the same overall dataset snapshot rather than a future or external dataset.
- The system estimates observed listing prices rather than optimal revenue-maximizing prices.
- The MLflow tracking server and Model Registry are local rather than publicly deployed services.

### 22.2. Future Improvements

Potential future improvements include:

- Multi-city Airbnb dataset collection.
- Seasonal demand and event-based pricing features.
- Public transportation accessibility.
- Distance to tourist attractions.
- Property description text embeddings.
- Advanced geographical feature engineering.
- Specialized luxury property prediction models.
- Dedicated cold-start models for new listings.
- Prediction intervals and uncertainty estimation.
- Grouped cross-validation during hyperparameter optimization.
- Model calibration and bias correction.
- External and temporal validation.
- Cloud-hosted model deployment and monitoring.

---

## 23. Reproducibility and Security

The project incorporates reproducibility through:

- Random seed 42.
- Dataset SHA-256 checksum verification.
- Saved host-grouped dataset partitions.
- Exact listing-to-split assignment manifests.
- Training-only preprocessing.
- Explicit model hyperparameter configurations.
- Version-pinned project dependencies.
- MLflow experiment tracking.
- Model versioning.
- Registered model aliases.
- Automated preprocessing tests.

The following files and directories are intentionally excluded from Git version control:

```text
.env
data/raw/
data/processed/
mlflow.db
mlartifacts/
mlruns/
```

Private AWS credentials are not committed to the repository.

The raw dataset is stored in AWS S3 and requires authorized access. Local MLflow model storage and the Model Registry can be recreated by executing the documented workflow.

Cloudpickle-serialized models should only be loaded from trusted sources.

---

## 24. Conclusion

This assessment successfully implements a complete end-to-end machine learning workflow integrating AWS S3, Boto3, exploratory data analysis, data cleaning, feature engineering, regression modelling, hyperparameter tuning, MLflow experiment tracking and Model Registry.

The original dataset contained 22,050 Toronto Airbnb listings with 90 columns. After data cleaning and feature selection, 16,760 valid listings were retained for supervised model development.

A host-grouped splitting strategy was used to prevent the same hosts from appearing across training, validation and testing datasets.

A total of 22 successful model development experiments were completed, consisting of 12 baseline regression experiments and 10 hyperparameter tuning experiments.

The best-performing configuration was the LightGBM regression model with a logarithmically transformed target, 650 estimators and a learning rate of 0.025.

The final model achieved:

| Final Metric | Result |
|---|---:|
| Validation RMSE | 238.8980 |
| Validation MAE | 66.2963 |
| Test RMSE | 258.8493 |
| Test MAE | 70.7634 |
| Test R² | 0.3428 |
| Test median absolute error | 28.7153 |
| Test MAE improvement over dummy | 56.36% |

The selected model was successfully registered as version 1 of StayWise-Airbnb-Price-Predictor and assigned the champion alias.

Registered model inference was successfully verified without additional model fitting.

The project demonstrates practical application of machine learning, cloud storage integration, reproducible experiment management, model evaluation and software engineering practices.

---

## 25. References

- [Inside Airbnb — Dataset Portal](https://insideairbnb.com/get-the-data/)
- [Amazon S3 Documentation](https://docs.aws.amazon.com/s3/)
- [AWS CLI Documentation](https://docs.aws.amazon.com/cli/)
- [Boto3 Documentation](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Pytest Documentation](https://docs.pytest.org/en/stable/)
