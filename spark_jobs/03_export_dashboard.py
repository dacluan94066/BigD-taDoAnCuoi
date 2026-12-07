"""Xuat du lieu tu HDFS ve CSV local cho Streamlit dashboard."""

import sys
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F


# Them thu muc goc de import config khi chay bang spark-submit.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (  # noqa: E402
    DASHBOARD_DATA_DIR,
    HDFS_HOURLY_DEMAND_PATH,
    HDFS_RF_PREDICTIONS_PATH,
)


def write_dashboard_csv(dataframe: DataFrame, folder_name: str) -> None:
    """Ghi mot CSV part file kem header theo dinh dang output cua Spark."""
    output_path = (DASHBOARD_DATA_DIR / folder_name).resolve().as_uri()
    (
        dataframe.coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .csv(output_path)
    )
    print(f"Da xuat {folder_name}: {output_path}")


def main() -> None:
    """Tao lai ba dataset ma dashboard/app.py dang su dung."""
    spark = SparkSession.builder.appName("TaxiExportDashboardData").getOrCreate()

    try:
        # Buoc 1: doc demand va prediction tu HDFS.
        demand_df = spark.read.parquet(HDFS_HOURLY_DEMAND_PATH)
        predictions_df = spark.read.parquet(HDFS_RF_PREDICTIONS_PATH)

        # Buoc 2: tong hop nhu cau theo gio, giu nguyen schema dashboard.
        hourly_df = (
            demand_df.groupBy("pickup_hour")
            .agg(F.sum("demand").alias("total_trips"))
            .select("pickup_hour", "total_trips")
            .orderBy("pickup_hour")
        )

        # Buoc 3: tong hop nhu cau theo pickup zone, giu nguyen schema dashboard.
        zones_df = (
            demand_df.groupBy("PULocationID")
            .agg(F.sum("demand").alias("total_trips"))
            .select("PULocationID", "total_trips")
            .orderBy(F.desc("total_trips"), F.asc("PULocationID"))
        )

        # Buoc 4: chi xuat nam cot app.py hien dang doc.
        predictions_dashboard_df = predictions_df.select(
            "pickup_date",
            "pickup_hour",
            "PULocationID",
            "demand",
            "prediction",
        ).orderBy("pickup_date", "pickup_hour", "PULocationID")

        # Spark overwrite chi ba thu muc dashboard derived, khong cham vao raw data.
        write_dashboard_csv(hourly_df, "hourly")
        write_dashboard_csv(zones_df, "zones")
        write_dashboard_csv(predictions_dashboard_df, "predictions")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
