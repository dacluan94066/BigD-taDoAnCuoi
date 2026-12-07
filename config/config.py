"""Cau hinh dung chung cho pipeline NYC Yellow Taxi."""

import os
from pathlib import Path


# Duong dan local duoc suy ra tu vi tri project, khong phu thuoc user dang chay.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_RAW_DATA_PATH = PROJECT_ROOT / "data" / "yellow_tripdata_2026-01.parquet"
DASHBOARD_DATA_DIR = PROJECT_ROOT / "dashboard_data"
METRICS_LOCAL_PATH = DASHBOARD_DATA_DIR / "metrics.json"

# Co the doi NameNode/root bang bien moi truong ma khong can sua source code.
HDFS_URI = os.getenv("TAXI_HDFS_URI", "hdfs://localhost:9000").rstrip("/")
HDFS_ROOT = "/" + os.getenv("TAXI_HDFS_ROOT", "/taxi").strip("/")

HDFS_RAW_DIR = f"{HDFS_URI}{HDFS_ROOT}/raw"
HDFS_PROCESSED_DIR = f"{HDFS_URI}{HDFS_ROOT}/processed"
HDFS_OUTPUT_DIR = f"{HDFS_URI}{HDFS_ROOT}/output"
HDFS_MODELS_DIR = f"{HDFS_URI}{HDFS_ROOT}/models"

HDFS_RAW_DATA_PATH = f"{HDFS_RAW_DIR}/{LOCAL_RAW_DATA_PATH.name}"
HDFS_HOURLY_DEMAND_PATH = f"{HDFS_PROCESSED_DIR}/hourly_demand"
HDFS_RF_PREDICTIONS_PATH = f"{HDFS_OUTPUT_DIR}/rf_predictions"
HDFS_RF_MODEL_PATH = f"{HDFS_MODELS_DIR}/random_forest"

# Pham vi du lieu va cach chia train/test hien tai.
DATA_START_DATE = "2026-01-01"
DATA_END_DATE_EXCLUSIVE = "2026-02-01"
TRAIN_START_DATE = "2026-01-01"
TRAIN_END_DATE = "2026-01-24"
TEST_START_DATE = "2026-01-25"
TEST_END_DATE = "2026-01-31"

MIN_PICKUP_LOCATION_ID = 1
MAX_PICKUP_LOCATION_ID = 265

# Giu nguyen cau hinh Random Forest da dung trong pipeline thu cong.
RF_NUM_TREES = 100
RF_MAX_DEPTH = 10
RF_SEED = 42
