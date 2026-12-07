"""Doc taxi raw tu HDFS va tao bang nhu cau theo gio."""

import sys
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


# Them thu muc goc de import config khi chay bang spark-submit.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (  # noqa: E402
    DATA_END_DATE_EXCLUSIVE,
    DATA_START_DATE,
    HDFS_HOURLY_DEMAND_PATH,
    HDFS_RAW_DATA_PATH,
    MAX_PICKUP_LOCATION_ID,
    MIN_PICKUP_LOCATION_ID,
)


def main() -> None:
    """Thuc hien ETL va luu hourly demand vao HDFS."""
    spark = SparkSession.builder.appName("TaxiProcessHourlyDemand").getOrCreate()

    try:
        # Buoc 1: doc Parquet raw truc tiep tu HDFS.
        raw_df = spark.read.parquet(HDFS_RAW_DATA_PATH)
        raw_count = raw_df.count()

        # Buoc 2: chi giu pickup trong thang 01/2026 va LocationID hop le.
        filtered_df = raw_df.filter(
            (F.col("tpep_pickup_datetime") >= F.lit(DATA_START_DATE))
            & (F.col("tpep_pickup_datetime") < F.lit(DATA_END_DATE_EXCLUSIVE))
            & F.col("PULocationID").between(
                MIN_PICKUP_LOCATION_ID, MAX_PICKUP_LOCATION_ID
            )
        )
        filtered_count = filtered_df.count()

        # Buoc 3: tao cac dac trung thoi gian dung cho phan tich va ML.
        featured_df = (
            filtered_df.withColumn(
                "pickup_date", F.to_date("tpep_pickup_datetime")
            )
            .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
            .withColumn("day_of_week", F.dayofweek("tpep_pickup_datetime"))
            .withColumn(
                "is_weekend",
                F.when(F.col("day_of_week").isin(1, 7), F.lit(1)).otherwise(
                    F.lit(0)
                ),
            )
        )

        # Buoc 4: demand la so pickup tai moi zone trong tung gio.
        hourly_demand = (
            featured_df.groupBy(
                "pickup_date",
                "pickup_hour",
                "day_of_week",
                "is_weekend",
                "PULocationID",
            )
            .agg(F.count(F.lit(1)).alias("demand"))
            .cache()
        )
        demand_count = hourly_demand.count()

        print(f"So ban ghi raw: {raw_count:,}")
        print(f"So chuyen sau khi loc: {filtered_count:,}")
        print(f"So dong hourly demand: {demand_count:,}")

        # Chi overwrite bang processed dich; dataset raw khong bi thay doi.
        hourly_demand.write.mode("overwrite").parquet(HDFS_HOURLY_DEMAND_PATH)
        hourly_demand.unpersist()
        print(f"Da luu hourly demand: {HDFS_HOURLY_DEMAND_PATH}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
