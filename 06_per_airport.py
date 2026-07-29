"""Step 6 — Train one Linear Regression model per airport and compare accuracy."""

from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from config import (AIRPORTS_ML, FEATURE_COLS, HOURLY_PATH, banner, build_spark,
                    evaluate_regression)

MIN_SAMPLES = 30
NUMERIC_COLS = ["flight_count"] + FEATURE_COLS

HEADER = f"  {'Airport':<8} {'Samples':>8} {'RMSE':>8} {'R2':>8} {'MAE':>8}"


def load_hourly(spark):
    df = spark.read.option("header", True).option("inferSchema", True).csv(HOURLY_PATH)
    for col in NUMERIC_COLS:
        df = df.withColumn(col, F.col(col).cast(DoubleType()))
    return df.cache()


def main():
    spark = build_spark("AirportTraffic_PerAirport")
    banner("06_per_airport.py — Per-Airport Analysis")

    print("\nLoading hourly ML dataset from HDFS...")
    hourly = load_hourly(spark)
    print(f"  Loaded: {hourly.count():,} hourly samples")

    stages = [
        VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features",
                       withMean=True, withStd=True),
        LinearRegression(featuresCol="features", labelCol="flight_count",
                         maxIter=100, regParam=0.05),
    ]

    print("\n  Training per-airport Linear Regression models...")
    print(HEADER)
    print("  " + "-" * 46)

    results = []
    for airport in AIRPORTS_ML:
        df_ap = hourly.filter(F.col("airport") == airport)
        n = df_ap.count()
        if n < MIN_SAMPLES:
            print(f"  {airport:<8} {n:>8,}   skipped (too few samples)")
            continue

        train_df, test_df = df_ap.randomSplit([0.8, 0.2], seed=42)
        preds = Pipeline(stages=stages).fit(train_df).transform(test_df)
        m = evaluate_regression(preds)
        results.append({"airport": airport, "samples": n, **m})
        print(f"  {airport:<8} {n:>8,} {m['RMSE']:>8.3f} {m['R2']:>8.3f} {m['MAE']:>8.3f}")

    if not results:
        print("\n  No airport had enough samples to train on.")
        spark.stop()
        return

    print("\n  Sorted by R2 (best first):")
    print(HEADER)
    print("  " + "-" * 46)
    for r in sorted(results, key=lambda x: -x["R2"]):
        print(f"  {r['airport']:<8} {r['samples']:>8,} "
              f"{r['RMSE']:>8.3f} {r['R2']:>8.3f} {r['MAE']:>8.3f}")

    avg_r2 = sum(r["R2"] for r in results) / len(results)
    print(f"\n  Average R2 across {len(results)} airports: {avg_r2:.4f}")

    spark.stop()
    print("\nDone. All pipeline steps complete.")
    print("Run the dashboard: streamlit run app.py")


if __name__ == "__main__":
    main()
