"""Step 5 — Train and compare PySpark MLlib regressors on hourly arrival counts."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import (DecisionTreeRegressor, GBTRegressor,
                                   LinearRegression, RandomForestRegressor)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, TimestampType

from config import (CLEAN_PATH, FEATURE_COLS, HOURLY_PATH, MODEL_RESULTS_FILE,
                    banner, build_spark, evaluate_regression)

CHART_COLORS = ["#3498db", "#e67e22", "#2ecc71", "#e74c3c", "#9b59b6"]


def load_hourly(spark):
    """Load clean arrivals from HDFS and aggregate to one row per airport-hour."""
    df_raw = spark.read.option("header", True).option("inferSchema", True).csv(CLEAN_PATH)
    print(f"  Records loaded: {df_raw.count():,}")

    df = (df_raw
          .withColumn("last_seen_dt", F.from_unixtime("last_seen").cast(TimestampType()))
          .withColumn("hour_of_day", F.hour("last_seen_dt").cast(DoubleType()))
          .withColumn("day_of_week", F.dayofweek("last_seen_dt").cast(DoubleType()))
          .withColumn("month", F.month("last_seen_dt").cast(DoubleType()))
          .withColumn("is_weekend", F.dayofweek("last_seen_dt").isin([1, 7]).cast(DoubleType()))
          .withColumn("duration_hrs",
                      ((F.col("last_seen") - F.col("first_seen")) / 3600).cast(DoubleType()))
          .withColumn("date", F.to_date("last_seen_dt"))
          .filter(F.col("duration_hrs").between(0.08, 20.0))
          .cache())
    print(f"  After feature engineering: {df.count():,}")

    hourly = (df
              .groupBy("airport", "date", "hour_of_day", "day_of_week", "month", "is_weekend")
              .count()
              .withColumnRenamed("count", "flight_count")
              .withColumn("flight_count", F.col("flight_count").cast(DoubleType()))
              .cache())
    df.unpersist()
    return hourly


def train(name, regressor, stages, train_df, test_df, results):
    """Fit a pipeline, score it on the test set and record the metrics."""
    print("\n" + "-" * 45)
    print(f"  {name}")
    print("-" * 45)
    model = Pipeline(stages=stages + [regressor]).fit(train_df)
    preds = model.transform(test_df)
    metrics = evaluate_regression(preds)
    results[name] = metrics
    print(f"  RMSE: {metrics['RMSE']:.4f}  |  R2: {metrics['R2']:.4f}  "
          f"|  MAE: {metrics['MAE']:.4f}")
    return model, preds


def plot_comparison(results):
    model_names = list(results.keys())
    short_names = [n.replace(" (CV-tuned)", "\n(CV)") for n in model_names]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric in zip(axes, ["RMSE", "R2", "MAE"]):
        values = [results[n][metric] for n in model_names]
        bars = ax.bar(short_names, values,
                      color=CHART_COLORS[:len(model_names)], edgecolor="white")
        ax.set_title(metric, fontweight="bold", fontsize=13)
        ax.tick_params(axis="x", labelsize=8)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.suptitle("Model Comparison — RMSE / R2 / MAE", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    plt.close(fig)
    print("\n  Chart saved: model_comparison.png")


def plot_actual_vs_predicted(preds, model_name):
    sample = preds.select("flight_count", "prediction").limit(300).toPandas()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(sample["flight_count"], sample["prediction"],
               alpha=0.5, color="#2980b9", edgecolors="white", linewidth=0.3)
    max_val = max(sample["flight_count"].max(), sample["prediction"].max())
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Flight Count")
    ax.set_ylabel("Predicted Flight Count")
    ax.set_title(f"Actual vs Predicted — {model_name}", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)
    plt.close(fig)
    print("  Chart saved: actual_vs_predicted.png")


def main():
    spark = build_spark("AirportTraffic_Models")
    banner("05_models.py — ML Training & Evaluation")

    print("\nLoading clean data from HDFS...")
    hourly = load_hourly(spark)

    print(f"\n  ML dataset: {hourly.count():,} hourly samples")
    print("  Target: flight_count (arrivals per hour per airport)")
    print("\n  Distribution:")
    hourly.select(F.min("flight_count").alias("min"),
                  F.max("flight_count").alias("max"),
                  F.mean("flight_count").alias("mean"),
                  F.stddev("flight_count").alias("std")).show()

    hourly.write.mode("overwrite").option("header", True).csv(HOURLY_PATH)
    print("  Hourly dataset saved to HDFS for 06_per_airport.py")

    stages = [
        VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features",
                       withMean=True, withStd=True),
    ]

    train_df, test_df = hourly.randomSplit([0.8, 0.2], seed=42)
    print(f"\n  Train: {train_df.count():,} samples")
    print(f"  Test : {test_df.count():,} samples")

    results = {}

    model_lr, _ = train(
        "Linear Regression",
        LinearRegression(featuresCol="features", labelCol="flight_count",
                         maxIter=100, regParam=0.05, elasticNetParam=0.0),
        stages, train_df, test_df, results)
    lr = model_lr.stages[-1]
    print(f"  Intercept   : {lr.intercept:.4f}")
    print(f"  Coefficients: {[round(c, 4) for c in lr.coefficients]}")

    model_dt, _ = train(
        "Decision Tree",
        DecisionTreeRegressor(featuresCol="features", labelCol="flight_count",
                              maxDepth=8, minInstancesPerNode=5),
        stages, train_df, test_df, results)
    print(f"  Tree depth : {model_dt.stages[-1].depth}")
    print(f"  Num nodes  : {model_dt.stages[-1].numNodes}")

    model_rf, preds_rf = train(
        "Random Forest",
        RandomForestRegressor(featuresCol="features", labelCol="flight_count",
                              numTrees=50, maxDepth=8, seed=42),
        stages, train_df, test_df, results)
    print("  Feature importances:")
    for name, imp in sorted(zip(FEATURE_COLS, model_rf.stages[-1].featureImportances),
                            key=lambda x: -x[1]):
        print(f"    {name:<15}: {imp:.4f}  {'*' * int(imp * 30)}")

    train("Gradient Boosted Trees",
          GBTRegressor(featuresCol="features", labelCol="flight_count",
                       maxIter=50, maxDepth=6, stepSize=0.1, seed=42),
          stages, train_df, test_df, results)

    print("\n" + "-" * 45)
    print("  Cross-Validation — Random Forest (3-fold, 4 combos)")
    print("-" * 45)
    rf_cv = RandomForestRegressor(featuresCol="features", labelCol="flight_count", seed=42)
    param_grid = (ParamGridBuilder()
                  .addGrid(rf_cv.numTrees, [30, 50])
                  .addGrid(rf_cv.maxDepth, [6, 8])
                  .build())
    cv = CrossValidator(
        estimator=Pipeline(stages=stages + [rf_cv]),
        estimatorParamMaps=param_grid,
        evaluator=RegressionEvaluator(labelCol="flight_count",
                                      predictionCol="prediction", metricName="rmse"),
        numFolds=3, seed=42)
    cv_model = cv.fit(train_df)
    preds_cv = cv_model.transform(test_df)
    results["Random Forest (CV-tuned)"] = evaluate_regression(preds_cv)
    best_cv = cv_model.bestModel.stages[-1]
    m = results["Random Forest (CV-tuned)"]
    print(f"  Best: numTrees={best_cv.getNumTrees}, "
          f"maxDepth={best_cv.getOrDefault('maxDepth')}")
    print(f"  RMSE: {m['RMSE']:.4f}  |  R2: {m['R2']:.4f}  |  MAE: {m['MAE']:.4f}")

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    print("\n" + "=" * 65)
    print(f"  {'Model':<32} {'RMSE':>8} {'R2':>8} {'MAE':>8}")
    print("=" * 65)
    for name, m in results.items():
        marker = "  <- BEST" if name == best_name else ""
        print(f"  {name:<32} {m['RMSE']:>8.4f} {m['R2']:>8.4f} {m['MAE']:>8.4f}{marker}")
    print("=" * 65)

    MODEL_RESULTS_FILE.write_text(json.dumps(
        {"best_model": best_name, "results": results}, indent=2))
    print(f"\n  Metrics saved: {MODEL_RESULTS_FILE.name} (read by the dashboard)")

    plot_comparison(results)
    plot_actual_vs_predicted(preds_cv if "CV" in best_name else preds_rf, best_name)

    spark.stop()
    print("\nDone. Next: python 06_per_airport.py")


if __name__ == "__main__":
    main()
