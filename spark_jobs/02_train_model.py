"""Huan luyen Random Forest va luu model, prediction, metrics."""

import json
import sys
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import SparkSession, functions as F


# Them thu muc goc de import config khi chay bang spark-submit.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (  # noqa: E402
    HDFS_HOURLY_DEMAND_PATH,
    HDFS_RF_MODEL_PATH,
    HDFS_RF_PREDICTIONS_PATH,
    METRICS_LOCAL_PATH,
    RF_MAX_DEPTH,
    RF_NUM_TREES,
    RF_SEED,
    TEST_END_DATE,
    TEST_START_DATE,
    TRAIN_END_DATE,
    TRAIN_START_DATE,
)


def main() -> None:
    """Tao feature pipeline, train Random Forest va danh gia tren test set."""
    spark = SparkSession.builder.appName("TaxiTrainRandomForest").getOrCreate()

    try:
        # Buoc 1: doc hourly demand da xu ly tu HDFS.
        demand_df = spark.read.parquet(HDFS_HOURLY_DEMAND_PATH)

        # Buoc 2: chia train/test theo thoi gian, khong random split.
        train_df = demand_df.filter(
            F.col("pickup_date").between(TRAIN_START_DATE, TRAIN_END_DATE)
        ).cache()
        test_df = demand_df.filter(
            F.col("pickup_date").between(TEST_START_DATE, TEST_END_DATE)
        ).cache()

        train_count = train_df.count()
        test_count = test_df.count()
        if train_count == 0 or test_count == 0:
            raise ValueError(
                f"Train/test rong: train={train_count}, test={test_count}. "
                "Hay kiem tra du lieu va khoang ngay trong config/config.py."
            )

        print(f"So dong train: {train_count:,}")
        print(f"So dong test: {test_count:,}")

        # Buoc 3: ma hoa ba feature phan loai bang Indexer va OneHotEncoder.
        categorical_columns = ["pickup_hour", "day_of_week", "PULocationID"]
        index_columns = [f"{name}_index" for name in categorical_columns]
        encoded_columns = [f"{name}_encoded" for name in categorical_columns]

        indexers = [
            StringIndexer(
                inputCol=input_col,
                outputCol=output_col,
                handleInvalid="keep",
            )
            for input_col, output_col in zip(categorical_columns, index_columns)
        ]
        encoder = OneHotEncoder(
            inputCols=index_columns,
            outputCols=encoded_columns,
            dropLast=True,
            handleInvalid="keep",
        )
        assembler = VectorAssembler(
            inputCols=encoded_columns + ["is_weekend"],
            outputCol="features",
        )

        # Buoc 4: giu nguyen thuat toan va tham so da chay thu cong.
        regressor = RandomForestRegressor(
            featuresCol="features",
            labelCol="demand",
            predictionCol="prediction",
            numTrees=RF_NUM_TREES,
            maxDepth=RF_MAX_DEPTH,
            seed=RF_SEED,
        )
        pipeline = Pipeline(stages=[*indexers, encoder, assembler, regressor])
        model = pipeline.fit(train_df)
        predictions = model.transform(test_df).cache()

        # Buoc 5: tinh ba metric giong pipeline hien tai.
        rmse = RegressionEvaluator(
            labelCol="demand", predictionCol="prediction", metricName="rmse"
        ).evaluate(predictions)
        mae = RegressionEvaluator(
            labelCol="demand", predictionCol="prediction", metricName="mae"
        ).evaluate(predictions)
        r2 = RegressionEvaluator(
            labelCol="demand", predictionCol="prediction", metricName="r2"
        ).evaluate(predictions)

        print(f"RMSE: {rmse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"R2: {r2:.6f}")

        # Buoc 6: luu model va prediction vao cac vung derived tren HDFS.
        model.write().overwrite().save(HDFS_RF_MODEL_PATH)
        prediction_output = predictions.select(
            "pickup_date",
            "pickup_hour",
            "day_of_week",
            "is_weekend",
            "PULocationID",
            "demand",
            "prediction",
        )
        prediction_output.write.mode("overwrite").parquet(
            HDFS_RF_PREDICTIONS_PATH
        )

        # Buoc 7: luu metrics local de dashboard co the doc dong ve sau.
        metrics = {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "train_rows": train_count,
            "test_rows": test_count,
            "train_start_date": TRAIN_START_DATE,
            "train_end_date": TRAIN_END_DATE,
            "test_start_date": TEST_START_DATE,
            "test_end_date": TEST_END_DATE,
            "algorithm": "RandomForestRegressor",
            "num_trees": RF_NUM_TREES,
            "max_depth": RF_MAX_DEPTH,
            "seed": RF_SEED,
        }
        METRICS_LOCAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_LOCAL_PATH.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        predictions.unpersist()
        train_df.unpersist()
        test_df.unpersist()
        print(f"Da luu model: {HDFS_RF_MODEL_PATH}")
        print(f"Da luu prediction: {HDFS_RF_PREDICTIONS_PATH}")
        print(f"Da luu metrics: {METRICS_LOCAL_PATH}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
