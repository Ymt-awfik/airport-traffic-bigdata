"""Step 3 — PySpark ETL: read raw arrivals from HDFS, clean them, engineer features."""

from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, TimestampType

from config import AGG_PATH, ALL_AIRPORTS, CLEAN_PATH, RAW_PATH, banner, build_spark

MIN_DURATION_SEC = 300      # 5 minutes
MAX_DURATION_SEC = 72_000   # 20 hours


def clean(df_raw):
    """Apply the data quality rules and return the cleaned DataFrame."""
    return (df_raw
            .withColumn("callsign", F.trim(F.col("callsign")))
            .withColumn("origin_airport", F.trim(F.col("origin_airport")))
            .dropna(subset=["icao24", "first_seen", "last_seen"])
            .withColumn("callsign", F.when(F.col("callsign") == "", "UNKNOWN")
                                     .otherwise(F.col("callsign")))
            .dropDuplicates(["icao24", "airport", "first_seen"])
            .filter(F.col("last_seen") >= F.col("first_seen"))
            .withColumn("duration_sec",
                        (F.col("last_seen") - F.col("first_seen")).cast("integer"))
            .filter(F.col("duration_sec").between(MIN_DURATION_SEC, MAX_DURATION_SEC))
            .filter(F.col("airport").isin(ALL_AIRPORTS)))


def add_features(df):
    """Derive the time-based columns used downstream by the ML steps."""
    return (df
            .withColumn("last_seen_dt", F.from_unixtime("last_seen").cast(TimestampType()))
            .withColumn("hour_of_day", F.hour("last_seen_dt"))
            .withColumn("day_of_week", F.dayofweek("last_seen_dt"))
            .withColumn("duration_hrs",
                        ((F.col("last_seen") - F.col("first_seen")) / 3600).cast(DoubleType()))
            .withColumn("date", F.to_date("last_seen_dt")))


def report_rdd_stats(df_clean):
    """Demonstrate the low-level RDD API on the cleaned dataset."""
    print("\nRDD Operations...")
    rdd = df_clean.rdd

    airport_counts = rdd.map(lambda r: (r.airport, 1)).reduceByKey(lambda a, b: a + b)
    print("\n  Top 5 busiest airports (map + reduceByKey):")
    for airport, count in sorted(airport_counts.collect(), key=lambda x: -x[1])[:5]:
        print(f"    {airport}: {count:,}")

    ba_flights = rdd.filter(lambda r: (r.callsign or "").startswith("BA"))
    print(f"\n  British Airways flights (filter): {ba_flights.count():,}")

    avg_len = rdd.map(lambda r: len(r.callsign or "")).mean()
    print(f"  Average callsign length (map + mean): {avg_len:.2f} chars")


def main():
    spark = build_spark("AirportTraffic_ETL")
    banner("03_etl.py — PySpark ETL")

    print("\nEXTRACT — Reading raw data from HDFS...")
    df_raw = spark.read.option("header", True).option("inferSchema", True).csv(RAW_PATH)
    before = df_raw.count()
    print(f"  Records loaded : {before:,}")
    print(f"  Columns        : {len(df_raw.columns)}")
    df_raw.printSchema()
    df_raw.show(5)

    print("\nTRANSFORM — Applying data quality rules...")
    df_clean = clean(df_raw).cache()
    after = df_clean.count()
    print(f"  Raw records    : {before:>10,}")
    print(f"  Removed        : {before - after:>10,}")
    print(f"  Clean records  : {after:>10,}")
    print(f"  Retention rate : {after / before * 100:>9.1f}%")

    report_rdd_stats(df_clean)

    print("\nFeature Engineering...")
    df_features = add_features(df_clean)
    print(f"  Records after feature engineering: {df_features.count():,}")
    df_features.select("airport", "callsign", "hour_of_day",
                       "day_of_week", "duration_hrs", "date").show(8)

    print("\nLOAD — Writing clean data to HDFS...")
    df_features.write.mode("overwrite").option("header", True).csv(CLEAN_PATH)
    print(f"  Clean data written to: {CLEAN_PATH}")

    hourly_agg = (df_features
                  .groupBy("airport", "hour_of_day")
                  .count()
                  .orderBy("airport", "hour_of_day"))
    hourly_agg.write.mode("overwrite").option("header", True).csv(AGG_PATH)
    print(f"  Hourly aggregation written to: {AGG_PATH}")

    verified = spark.read.option("header", True).csv(CLEAN_PATH).count()
    print(f"\n  Verification — records in HDFS: {verified:,}")
    print("\n  Top 10 airports by total flights:")
    (hourly_agg.groupBy("airport")
               .agg(F.sum("count").alias("total"))
               .orderBy(F.desc("total"))
               .show(10))

    df_clean.unpersist()
    spark.stop()
    print("\nDone. Next: python 04_stream.py")


if __name__ == "__main__":
    main()
