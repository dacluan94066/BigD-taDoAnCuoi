#!/usr/bin/env bash

set -euo pipefail

# Xac dinh project root theo vi tri script, khong phu thuoc user dang chay.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

HDFS_URI="${TAXI_HDFS_URI:-hdfs://localhost:9000}"
HDFS_ROOT="${TAXI_HDFS_ROOT:-/taxi}"
HDFS_ROOT="/${HDFS_ROOT#/}"
HDFS_ROOT="${HDFS_ROOT%/}"

LOCAL_FILE="${PROJECT_ROOT}/data/yellow_tripdata_2026-01.parquet"
RAW_DIR="${HDFS_URI}${HDFS_ROOT}/raw"
PROCESSED_DIR="${HDFS_URI}${HDFS_ROOT}/processed"
OUTPUT_DIR="${HDFS_URI}${HDFS_ROOT}/output"
MODELS_DIR="${HDFS_URI}${HDFS_ROOT}/models"
RAW_FILE="${RAW_DIR}/$(basename -- "${LOCAL_FILE}")"

# Kiem tra command va ket noi NameNode; script khong format NameNode.
if ! command -v hdfs >/dev/null 2>&1; then
    echo "Loi: khong tim thay lenh hdfs trong PATH." >&2
    exit 1
fi

if ! hdfs dfs -test -d "${HDFS_URI}/"; then
    echo "Loi: HDFS chua san sang tai ${HDFS_URI}. Hay start HDFS truoc." >&2
    exit 1
fi

if [[ ! -f "${LOCAL_FILE}" ]]; then
    echo "Loi: khong tim thay dataset local: ${LOCAL_FILE}" >&2
    exit 1
fi

# -mkdir -p la idempotent va khong xoa noi dung hien co.
hdfs dfs -mkdir -p "${RAW_DIR}" "${PROCESSED_DIR}" "${OUTPUT_DIR}" "${MODELS_DIR}"

# Neu raw file da ton tai thi giu nguyen, khong overwrite nguy hiem.
if hdfs dfs -test -e "${RAW_FILE}"; then
    echo "Dataset da ton tai tren HDFS, bo qua upload: ${RAW_FILE}"
else
    hdfs dfs -put "${LOCAL_FILE}" "${RAW_DIR}/"
    echo "Da upload dataset: ${RAW_FILE}"
fi

echo "Cac thu muc HDFS da san sang duoi: ${HDFS_URI}${HDFS_ROOT}"
