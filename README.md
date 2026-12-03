# ml-utils

A collection of Python utilities for machine learning workflows, covering data ingestion, preprocessing, evaluation, and experiment tracking.

## Installation

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Core package (numpy, pandas, pyyaml)
uv sync

# With optional extras as needed
uv sync --extra gcp --extra mlflow --extra sklearn --extra plot
```

Available extras: `gcp`, `mlflow`, `spark`, `sklearn`, `plot`, `trainer`, `eda`, `dev`.

## Modules

---

### `ml_utils.gcp.bigquery`

Utilities for interacting with Google BigQuery.

```python
from ml_utils.gcp.bigquery import BigqueryHelper

bq = BigqueryHelper(project_id="my-project", dataset_name="my_dataset")

# Inspect a table
print(bq.list_tables())
print(bq.table_schema("my-project.my_dataset.my_table"))
print(bq.head("my-project.my_dataset.my_table", num_rows=10))

# Check cost before running
gb = bq.estimate_query_size("SELECT * FROM my_dataset.events WHERE date = '2024-01-01'")
print(f"Estimated scan: {gb:.2f} GB")

# Run queries
df = bq.query_to_dataframe(
    "SELECT user_id, amount FROM my_dataset.transactions LIMIT 1000"
)

# Safe query — aborts if scan > 5 GB
df = bq.query_to_dataframe_safe("SELECT * FROM my_dataset.big_table", max_gb_scanned=5)

# Stream large results without loading everything into memory
for chunk in bq.query_to_dataframe_iterable("SELECT * FROM my_dataset.huge_table"):
    process(chunk)

# Materialize query results
bq.query_to_table(
    "SELECT * FROM src WHERE dt = '2024-01-01'", "my-project.my_dataset.snapshot"
)
bq.query_to_csv(
    "SELECT * FROM my_dataset.results", "gs://my-bucket/exports/results_*.csv"
)

# Write a DataFrame back to BQ
bq.write_to_table(df, "my-project.my_dataset.predictions", if_exists="replace")

# Cleanup
bq.delete_table("my-project.my_dataset.old_table")
```

---

### `ml_utils.gcp.storage`

OOP and functional wrappers around the GCS Python client.

```python
from ml_utils.gcp.storage import GCSHelper

gcs = GCSHelper(bucket_name="my-bucket")

# Upload
gcs.upload_file("local/model.pkl", "models/v1/model.pkl")
gcs.upload_from_string(
    '{"threshold": 0.5}', "configs/threshold.json", content_type="application/json"
)

# Download
gcs.download_file("models/v1/model.pkl", "local/model.pkl")
config_text = gcs.download_file_as_text("configs/threshold.json")

# Inspect
print(gcs.list_blobs(prefix="models/v1/"))
print(gcs.file_exists("models/v1/model.pkl"))
print(gcs.get_latest_blob("data/snapshots/"))

# Delete
gcs.delete_blob("models/v1/model.pkl")
gcs.delete_folder("models/v1/")
```

---

### `ml_utils.io.files`

Local and GCS file readers for YAML and SQL.

```python
from ml_utils.io import read_sql, read_yaml

# Read configs from local or GCS transparently
config = read_yaml("configs/train.yaml")
config = read_yaml("gs://my-bucket/configs/train.yaml")

# Read a SQL file
query = read_sql("sql/feature_query.sql")
```

---

### `ml_utils.tracking.mlflow`

Wrapper around MLflow for experiment tracking.

```python
from ml_utils.tracking import MLflowHelper

mlflow = MLflowHelper(
    experiment_name="credit-scoring-v2",
    tracking_url="http://mlflow.internal:5000",
    artifact_location="gs://my-bucket/mlflow",
)

with mlflow.start_run(run_name="lgbm-baseline"):
    mlflow.log_params({"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6})
    mlflow.log_metrics({"auc": 0.82, "log_loss": 0.41, "ece": 0.03})

    mlflow.log_dataframe(feature_importance_df, name="feature_importance")
    mlflow.log_yaml(
        {"features": feature_list, "target": "label"}, name="feature_config"
    )
    mlflow.log_plot(
        args=(fpr, tpr, auc_score), plot_func=plot_roc_curve, fp="roc_curve.html"
    )

# Retrieve artifacts from the latest run for serving
model_uri = mlflow.get_model_uri_from_latest_run(
    run_name="lgbm-baseline",
    experiment_name="credit-scoring-v2",
)
```

---

### `ml_utils.gcp.spark`

Spark utility for loading BigQuery data.

```python
from ml_utils.gcp.spark import load_bq_data_by_spark

df = load_bq_data_by_spark(
    spark,
    query_str="SELECT * FROM my_dataset.features WHERE dt = '2024-01-01'",
    parent_project="my-gcp-project",
    materialization_dataset="team_ml_staging",
    num_partitions=40,
)
```

---

### `ml_utils.core`

Core logging decorator and chronological splitting helpers.

```python
from ml_utils.core import logger_func, train_test_split_out_of_time


@logger_func()
def train_model(X, y): ...


@logger_func()
def run_pipeline(X, y):
    model = train_model(X, y)  # nested calls indent automatically via contextvars
    ...


train_df, test_df = train_test_split_out_of_time(
    df, datetime_column="event_date", train_fraction=0.8
)
```

---

## `ml_utils.metrics`

### `ml_utils.metrics.classification`

```python
from ml_utils.metrics import (
    compute_metrics,
    plot_calibration_curve_with_count,
    plot_roc_curve,
)
from sklearn.metrics import roc_curve

# All standard metrics in one call
metrics = compute_metrics(y_true, y_pred_proba, prefix="val")
# -> {"val_auc": 0.82, "val_log_loss": 0.41, "val_auc_pr": 0.61, "val_ece": 0.03}

# ROC curve
fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
fig = plot_roc_curve(fpr, tpr, auc_score=metrics["val_auc"])
fig.show()

# Calibration curve with sample counts per bin
fig = plot_calibration_curve_with_count(y_true, y_pred_proba, n_bin=10)
fig.show()
```

### `ml_utils.metrics.ranking`

Decile-based lift analysis — useful for ranking model quality.

```python
from ml_utils.metrics import assign_tag, get_pr_rc_by_tag

df = assign_tag(predictions_df, score_col="prob", tag_col="decile", n=10)
report = get_pr_rc_by_tag(df, cname_target="label", tag_col="decile")
```

---

## `eda/`

Exploratory data analysis utilities for notebooks and reports. All plotting functions return interactive Plotly figures unless noted otherwise.

---

### `eda_common.py` / `describe_utils.py`

General-purpose EDA building blocks shared across the other describe modules.

**`data_overview(df)`** — column-level data quality scan. Returns a styled DataFrame with null rates, zero rates, blank rates, duplicate rates, unique counts, and hit rate. Problem columns are colour-coded automatically (red = high nulls/zeros, blue = low cardinality, yellow = constant).

```python
from eda.eda_common import data_overview

overview = data_overview(df)
display(overview)  # renders styled table in a notebook

# verbose=True also shows the mode value and its frequency per column
overview = data_overview(df, verbose=True)
display(overview)
```

**`describe_percentiles` / `describe_percentiles_shortened`** — detailed univariate stats for a numeric column, including trimmed mean, MAD, IQR, skewness, and kurtosis.

```python
from eda.eda_common import describe_percentiles, describe_percentiles_shortened

# Full percentile table (1st–99th) + skew/kurt/null rate
stats = describe_percentiles(df, col="amount")
display(stats)
# stat     value
# count    50,000
# mean      1,234.56
# std         987.12
# null         2.30%
# skew          1.84
# kurt          5.21
# 1%           12.0
# ...
# 99%       8,750.0

# Shortened version adds: trimmed mean, mode, MAD, range, IQR
stats = describe_percentiles_shortened(df, col="amount")
display(stats)
```

**`describe_numeric_with_label`** — compare percentile distributions of a numeric feature across label classes, side by side.

```python
from eda.eda_common import describe_numeric_with_label

stats = describe_numeric_with_label(df, column_name="credit_score", label="default")
display(stats)
# Describe    Label_0    Label_1
# count         42000       8000
# mean            680        520
# 10%             580        410
# ...
```

**`describe_sns_2d_numeric_with_label`** — KDE and stacked histogram of a numeric feature split by label. Useful for spotting separability.

```python
from eda.eda_common import describe_sns_2d_numeric_with_label

fig, ax = describe_sns_2d_numeric_with_label(
    df, feature_name="income", label_name="default"
)
```

**`descibe_2d_category_data_extend`** — cross-tabulation of two categorical columns with row % (horizontal) and column % (vertical).

```python
from eda.eda_common import (
    descibe_2d_category_data_extend,
    describe_cate_with_label_stype,
)

cross = descibe_2d_category_data_extend(
    df,
    cate_col1="product_category",
    cate_col2="default",
    threshold_cate_1=9,
    threshold_cate_2=9,
)
# Add colour highlighting — red = highest rate, blue = lowest
styled = describe_cate_with_label_stype(cross)
display(styled)
```

**`plot_correlation`** — seaborn heatmap of feature correlations, filtered to pairs above a threshold.

```python
from eda.eda_common import plot_correlation

# Only show pairs with correlation > 0.7 to cut through noise
plot_correlation(df[feature_cols], tshold=0.7, title="Feature Correlation Matrix")
```

**`tables_side_by_side`** — render multiple DataFrames next to each other in a notebook, each with its own caption.

```python
from eda.eda_common import tables_side_by_side

tables_side_by_side(
    {
        "Train stats": train_stats_df,
        "Val stats": val_stats_df,
        "Test stats": test_stats_df,
    },
    name="Percentile comparison across splits",
    with_grad=True,  # adds background gradient for quick scanning
)
```

**Layout helpers** — compose plots and DataFrames side by side in notebook HTML output.

```python
from eda.describe_utils import display_hstack
from eda.eda_common import describe_percentiles_shortened

stats_amount = describe_percentiles_shortened(df, col="amount")
stats_balance = describe_percentiles_shortened(df, col="balance")

# Render both stat tables next to each other
display_hstack([stats_amount, stats_balance], margin=50)
```

---

### `describe_calibration.py`

Model calibration diagnostics.

**`plot_calibration_curve_with_count`** — calibration curve with per-bin sample counts on the right y-axis, plus ECE in a summary table. Returns an `ipywidgets.HBox` for inline notebook display.

```python
from eda.describe_calibration import plot_calibration_curve_with_count

widget = plot_calibration_curve_with_count(
    y_true=y_test,
    y_pred=model.predict_proba(X_test)[:, 1],
    n_bin=10,
    title="Logistic Regression — Calibration",
)
display(widget)
# Left panel:  calibration curve vs. perfect diagonal
# Right panel: ECE = 0.032
```

**`expected_calibration_error`** — compute ECE directly.

```python
from eda.describe_calibration import expected_calibration_error

ece = expected_calibration_error(y_true=y_test, y_pred=y_pred_proba, n_bins=10)
print(f"ECE: {ece:.4f}")
# ECE: 0.0321
```

---

### `describe_correlation.py`

**`plot_confusion_matrix_with_details`** — matplotlib confusion matrix annotated with raw counts, row percentages, and per-class precision on the right margin.

```python
from eda.describe_correlation import plot_confusion_matrix_with_details

y_pred_labels = (model.predict_proba(X_test)[:, 1] >= 0.4).astype(int)

plot_confusion_matrix_with_details(
    y_true=y_test,
    y_pred=y_pred_labels,
    labels=[0, 1],
    figsize=(8, 8),
)
# Each cell:  count and (row %)
# Diagonal:   black text
# Off-diagonal: red text
# Right margin: Precision: 0.73 / 0.61
```

---

### `describe_datetime.py`

Time-series EDA plots — all render interactive Plotly figures inline.

**`plotly_ts_box_plot`** — distribution of a numeric variable over time periods as box plots, with optional percentile clipping.

```python
from eda.describe_datetime import plotly_ts_box_plot

plotly_ts_box_plot(
    pdf=df,
    col_datetime="week",
    col_target="transaction_amount",
    title="Weekly transaction amount distribution",
    lower_bound=0.01,  # clip below 1st percentile
    upper_bound=0.99,  # clip above 99th percentile
)
```

**`plot_1d_distinct_values_over_time`** — distinct value count of a column per time period, shown as a table and line chart side by side.

```python
from eda.describe_datetime import plot_1d_distinct_values_over_time

plot_1d_distinct_values_over_time(
    df=df,
    time_column="month",
    value_column="user_id",
    title="Monthly active users",
)
```

**`plot_2d_distinct_values_over_time`** — same, broken down by a third categorical column, rendered as a stacked bar chart.

```python
from eda.describe_datetime import plot_2d_distinct_values_over_time

plot_2d_distinct_values_over_time(
    df=df,
    time_column="month",
    value_column="user_id",
    breakdown_column="product_type",
    title="Monthly active users by product",
)
```

**`plot_1d_sum_values_over_time`** — sum of a numeric column per time period, shown as table + line chart.

```python
from eda.describe_datetime import plot_1d_sum_values_over_time

plot_1d_sum_values_over_time(
    df=df,
    time_column="month",
    value_column="revenue",
    title="Monthly revenue",
)
```

---

### `psi.py`

Monitor feature distribution shift between training and production data.

```python
from eda.psi import calculate_psi
import numpy as np

train_scores = np.array([...])
prod_scores = np.array([...])

# Single variable
psi = calculate_psi(train_scores, prod_scores, buckettype="quantiles", buckets=10)
# psi < 0.1  → stable
# psi < 0.2  → minor shift
# psi >= 0.2 → significant shift, investigate

# Multiple variables at once (columns = variables)
X_train = df_train[feature_cols].values
X_prod = df_prod[feature_cols].values
psi_values = calculate_psi(X_train, X_prod, buckettype="quantiles", buckets=10, axis=0)
# → array of PSI per feature

# Summarise as a DataFrame
psi_df = (
    pd.Series(psi_values, index=feature_cols)
    .sort_values(ascending=False)
    .to_frame("PSI")
)
print(psi_df)
# feature            PSI
# credit_score     0.312   ← drifted
# income           0.087
# tenure_days      0.041
```

---

### `adhoc.py`

Forecast evaluation utilities designed for regression / demand forecasting tasks.

**`compare_distribution`** — stacked histograms of the target variable across train/val/test splits. Useful for spotting distribution shift between splits.

```python
from eda.adhoc import compare_distribution

compare_distribution(
    pdf01_train=df_train,
    pdf01_val=df_val,
    pdf01_test=df_test,
    cname_target="demand",
    nbins=50,
)
```

**`evaluate_predictions`** — tolerance-based accuracy at multiple thresholds (±5% to ±50% of actuals). Shows how many predictions fall within X% of the true value across all splits.

```python
from eda.adhoc import evaluate_predictions

df_records, df_accuracy = evaluate_predictions(
    pdf_train=df_train,
    pdf_val=df_val,
    pdf_test=df_test,
    cname_target="demand",
    predicted_col="predicted_demand",
)

print(df_accuracy)
#        5%     10%     20%     30%     50%
# Train  28.4   51.2    74.3    86.1    95.4
# Val    26.1   48.7    71.0    83.5    93.8
# Test   25.9   47.5    70.2    82.9    93.1
```

**`accuracy_over_breakdown_col`** — same tolerance-based accuracy grouped by a time or categorical column, to detect temporal degradation or segment-level weakness.

```python
from eda.adhoc import accuracy_over_breakdown_col

df_accuracy, df_sample = accuracy_over_breakdown_col(
    pdf_train=df_train,
    cname_target="demand",
    col_breakdown="etl_date",
    predicted_col="predicted_demand",
)

print(df_accuracy)
#               5%     10%     20%
# 2024-01-01   29.3   52.0    75.1
# 2024-01-08   27.1   50.4    73.2
# 2024-01-15   24.8   47.9    70.5   ← accuracy declining over time

print(df_sample)  # row counts per period to sanity-check thin slices
```

---

## `ml_utils.trainer`

Gradient-boosting trainers with MLflow logging, plus iterative feature selection. Requires the `trainer` extra (`uv sync --extra trainer`). Importing the package does not import `lightgbm`, `catboost`, `shap`, `mlflow`, `matplotlib`, or `plotly`; each is loaded on first use.

### `LGBMTrainer` / `CatboostTrainer`

Both trainers share `BaseTrainer`. The problem type (`binary`, `multiclass`, `multilabel`, `regression`) is inferred from the training target; extra keyword arguments are forwarded to the underlying estimator.

```python
from ml_utils.trainer import CatboostTrainer, LGBMTrainer

trainer = LGBMTrainer(
    train_set=(X_train, y_train),
    eval_sets=[(X_val, y_val)],  # may be empty
    test_set=(X_test, y_test),  # optional
    categorical_name=["city", "product"],
    output_dir="runs/lgbm",
    n_estimators=500,
    learning_rate=0.05,
)

# Logs params, metrics, feature importance, SHAP plots and the model to MLflow,
# and pickles the model to runs/lgbm/model.pkl
trainer.train(
    mlflow_run_name="lgbm-baseline",
    mlflow_tracking_uri="http://mlflow.internal:5000",
    mlflow_experiment_name="credit-scoring-v2",
)

# Raw features in, same preprocessing as training
labels = trainer.predict(X_new)
proba = trainer.predict_proba(X_new)

# Local path or gs:// URI
trainer.save_model("gs://my-bucket/models/lgbm/model.pkl")
model = trainer.load_model("gs://my-bucket/models/lgbm/model.pkl")

cbm = CatboostTrainer(
    train_set=(X_train, y_train),
    eval_sets=[(X_val, y_val)],
    categorical_name=["city", "product"],
    iterations=500,
)
cbm.train(mlflow_tracking_uri="http://mlflow.internal:5000")
```

- **Categorical features** — `LGBMTrainer` learns the category order of non-numeric `categorical_name` columns on the training set and reuses it for evaluation, test, and inference data; missing and unseen categories map to `-1`. `CatboostTrainer` fills missing categories with `"unknown"` and casts integer features to float. Neither mutates the frames you pass in.
- **Multilabel** — pass a 2-D target (DataFrame or array). `predict_proba` returns an `(n_samples, n_labels)` array of positive-class probabilities.
- **Regression** — metrics (`rmse`, `mae`) are computed from `predict`.
- **Testing / custom clients** — pass `mlflow_client=`, `storage_client=`, `lgb_module=` (`LGBMTrainer`) or `catboost_module=` (`CatboostTrainer`) to replace the lazily imported modules and default clients.

### `LGBMFeatureSelector`

Iterative feature elimination for binary classification: each turn trains a booster, records train/validation/test metrics, and drops the least important `drop_perc` share of features until fewer than `min_features` remain.

```python
from ml_utils.trainer import LGBMFeatureSelector, get_default_lgbm_params

selector = LGBMFeatureSelector(
    lgbm_params=get_default_lgbm_params(learning_rate=0.05),
    train_set=(X_train, y_train),
    eval_set=(X_val, y_val),
    test_set=(X_test, y_test),
    categorical_columns=["city", "product"],
    feature_importance_type="shap",  # or "lgbm" (gain)
    drop_perc=0.05,
    min_features=30,
    experiment_name="feature-selection",
    tracking_uri="http://mlflow.internal:5000",
    disable_display=True,  # set False in a notebook for a live styled summary
)

summary = selector.run(output_dir="fsel_output")
metadata = LGBMFeatureSelector.load_metadata("fsel_output/metadata.pkl")
best_features = metadata["turn_logs"][3]["features_end"]
```

`DEFAULT_LGBM_PARAMS` holds the default parameters; `get_default_lgbm_params(**overrides)` returns an independent copy that is safe to modify.

---

## `ml_utils.pipelines`

### `ml_utils.pipelines.sklearn`

sklearn-compatible transformers for pandas DataFrames, composable with `sklearn.pipeline.Pipeline`. Requires the `sklearn` extra.

All transformers validate their input columns and return a new DataFrame without modifying the input. Fitted state lives in trailing-underscore attributes (`encodings_`, `bins_`, `top_ids_`, ...), and calling `transform` before `fit` raises `NotFittedError`.

Target encoders take `handle_unknown`: `"nan"` (default) leaves categories unseen during `fit` and missing values as NaN, `"mean"` encodes them with the overall target mean.

```python
from sklearn.pipeline import Pipeline

from ml_utils.pipelines.sklearn import (
    BucketTargetEncoder,
    DropColumnsTransformer,
    InteractionTargetEncoder,
    LogTransformer,
    TargetEncoder,
)

pipeline = Pipeline(
    [
        ("log", LogTransformer(columns=["amount", "balance"])),
        ("bucket", BucketTargetEncoder(columns=["credit_score", "tenure_days"])),
        ("target", TargetEncoder(columns=["city", "product"], handle_unknown="mean")),
        ("interaction", InteractionTargetEncoder("city", "product")),
        ("drop", DropColumnsTransformer(columns=["raw_id", "created_at"])),
    ]
)

X_train_transformed = pipeline.fit_transform(X_train, y_train)
X_test_transformed = pipeline.transform(X_test)
```

**`ColumnListTypeFeatureGenerator`** — for list-type columns (e.g. past product IDs):

```python
from ml_utils.pipelines.sklearn import ColumnListTypeFeatureGenerator

# X["past_products"] = [["loan", "savings"], ["savings"], None, ...]
gen = ColumnListTypeFeatureGenerator(id_col="past_products", top_n=5)
X_out = gen.fit_transform(X_train)
# Adds columns: past_products_loan, past_products_savings, ..., past_products_other
```

Also available: `SetTypeTransformer(columns, dtype)`.

#### Time-aware and campaign transformers

```python
from ml_utils.pipelines.sklearn import (
    BudgetDaysTargetEncoder,
    CleanStringTransformer,
    DateTimeTargetEncoderCustom,
    DaysTargetEncoder,
    ListStringTargetEncoder,
    SegmentSizeReplacer,
)

pipeline = Pipeline(
    [
        ("clean", CleanStringTransformer(columns=["campaign_name", "ad_group"])),
        ("segment", SegmentSizeReplacer("segment_size", "segment_name", new_value=0)),
        ("days", DaysTargetEncoder("start_date", "end_date", "campaign_duration")),
        ("budget", BudgetDaysTargetEncoder("budget", "start_date", "end_date")),
        (
            "datetime",
            DateTimeTargetEncoderCustom("impression_time", "ad_format", timezone="UTC"),
        ),
        ("names", ListStringTargetEncoder(columns=["campaign_name"])),
    ]
)

X_out = pipeline.fit_transform(X_train, y_train)
# Adds: campaign_duration (target-encoded bin), budget_num_days_rate,
#       budget_num_days_rate_bin, DOW, DOM, format_DOW_target, format_DOM_target,
#       targeting_campaign_name
```

Date-based encoders take a `timezone` (IANA name, default `"Asia/Ho_Chi_Minh"`): naive datetimes are treated as local to it and timezone-aware ones are converted.

**`InteractionTargetEncoderCustom`** — target-encodes a group derived from a format column and a reference column, crossed with a third column. Define the group with declarative `rules` or with an `interaction_fn`:

```python
from ml_utils.pipelines.sklearn import InteractionTargetEncoderCustom

# rules: {format value: [(substrings that must all occur in ref_id, group), ...]}
# The first matching rule wins; an empty tuple always matches.
rules = {
    "carousel_banner": [
        (("HomeScreen", "TransactionResult"), "carousel_home_result"),
        (("HomeScreen",), "carousel_home"),
        ((), "carousel_other"),
    ],
    "thin_banner": [(("promotion_hub",), "thin_promotion"), ((), "thin_other")],
}
encoder = InteractionTargetEncoderCustom(
    format="ad_format",
    column1="city",
    ref_id="placement_ref",
    rules=rules,
    default_group="other_format",  # formats without a matching rule
)
X_out = encoder.fit_transform(X_train, y_train)
# Adds: city_format_ref_interaction_target, city_format_ref_value


# Or compute the group with a function of (ref_id value, format value)
def placement_group(ref_id, ad_format):
    return f"{ad_format}_{'home' if 'HomeScreen' in str(ref_id) else 'other'}"


encoder = InteractionTargetEncoderCustom(
    "ad_format", "city", "placement_ref", interaction_fn=placement_group
)
```

---

### `ml_utils.pipelines.spark`

PySpark preprocessing. Requires the `spark` extra; `pyspark` is imported on first use.

**`PySparkPreprocessingPipeline`** — imputation, categorical encoding, and feature vector assembly, with save/load support.

```python
from ml_utils.pipelines.spark import PySparkPreprocessingPipeline

feature_cols = ["age", "income", "city", "product", "days_since_last_txn"]

pipeline = PySparkPreprocessingPipeline(
    feature_names=feature_cols,
    feature_column="features",
    numerical_default=-9999,
    categorical_default="unknown",
)

# Fit and transform training data
train_df = pipeline.fit_transform(spark_train_df)

# Transform new data using the same fitted encodings
test_df = pipeline.transform(spark_test_df)

# Inspect learned categorical mappings
print(pipeline.metadata["categorical_mappings"])
# → {"city": {"hanoi": 0, "hcmc": 1, "unknown": -9999, ...}, "product": {...}}

# Persist to a local directory or GCS
pipeline.save("gs://my-bucket/pipelines/preprocessing_v1")

# Reload in a serving job
pipeline = PySparkPreprocessingPipeline.load(
    "gs://my-bucket/pipelines/preprocessing_v1"
)
serving_df = pipeline.transform(spark_serving_df)
```

`save` and `load` accept `storage_client=` to use a specific `google.cloud.storage.Client` for the metadata file.

**`ConstantImputer` / `NoOpTransformer`** — PySpark ML transformers, usable standalone or inside a `pyspark.ml.Pipeline`.

```python
from pyspark.ml import Pipeline

from ml_utils.pipelines.spark import ConstantImputer

num_imputer = ConstantImputer(inputCols=["age", "income"], defaultValue=-9999)
cat_imputer = ConstantImputer(inputCols=["city", "product"], defaultValue="unknown")

# Falls back to a no-op when inputCols or defaultValue is unset
noop = ConstantImputer()  # safe to include unconditionally

pipeline = Pipeline(stages=[cat_imputer, num_imputer])
model = pipeline.fit(df)
df_clean = model.transform(df)
```
