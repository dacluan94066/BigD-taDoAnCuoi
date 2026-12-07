# Phan tich va du bao nhu cau su dung taxi cong cong

Do an su dung NYC Yellow Taxi, Hadoop HDFS, Apache Spark/PySpark, Spark MLlib
Random Forest Regression va Streamlit. Pipeline duoc dong goi lai tu quy trinh
PySpark da chay thu cong.

## Cau truc chinh

```text
data/yellow_tripdata_2026-01.parquet
        |
        v
HDFS /taxi/raw
        |
        v
spark_jobs/01_process_data.py
        |
        v
HDFS /taxi/processed/hourly_demand
        |
        v
spark_jobs/02_train_model.py
        |
        +--> HDFS /taxi/models/random_forest
        +--> HDFS /taxi/output/rf_predictions
        +--> dashboard_data/metrics.json
        |
        v
spark_jobs/03_export_dashboard.py
        |
        v
dashboard_data/{hourly,zones,predictions}
        |
        v
dashboard/app.py
```

## Dieu kien truoc khi chay

- Chay cac lenh ben duoi trong Ubuntu WSL.
- Java, Hadoop HDFS va Apache Spark da duoc cai va cau hinh.
- `hdfs`, `start-dfs.sh` va `spark-submit` co trong `PATH`.
- Tai **Yellow Taxi Trip Records (January 2026)** tu [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) va luu tai `data/yellow_tripdata_2026-01.parquet`.
- NameNode mac dinh dung `hdfs://localhost:9000`.

`requirements.txt` chi chua dependency cua dashboard. Khong cai `pyspark` bang
pip vi `spark-submit` cua ban Spark cai o muc he thong da cung cap PySpark va cac
JAR can thiet cho pipeline.

Neu HDFS dung URI hoac root khac, dat bien moi truong truoc khi chay:

```bash
export TAXI_HDFS_URI="hdfs://localhost:9000"
export TAXI_HDFS_ROOT="/taxi"
```

## 1. Vao thu muc project

Neu clone tu GitHub lan dau:

```bash
cd ~
git clone https://github.com/dacluan94066/BigD-taDoAnCuoi.git taxi_project
```

```bash
cd ~/taxi_project
```

Tat ca lenh con lai duoc chay tu thu muc goc nay.

## 2. Start HDFS

```bash
start-dfs.sh
```

Co the kiem tra cac Java process va HDFS:

```bash
jps
hdfs dfs -ls /
```

Khong chay `hdfs namenode -format` tren he thong da co du lieu.

## 3. Tao thu muc va upload dataset len HDFS

```bash
bash scripts/upload_to_hdfs.sh
```

Script tao cac thu muc `/taxi/raw`, `/taxi/processed`, `/taxi/output` va
`/taxi/models` neu chua co. Neu raw file da ton tai, script bo qua thay vi ghi de.

Kiem tra file raw:

```bash
hdfs dfs -ls /taxi/raw
```

## 4. Xu ly du lieu bang Spark

```bash
spark-submit spark_jobs/01_process_data.py
```

Job doc raw Parquet tu HDFS, loc pickup trong thang 01/2026, tao feature thoi
gian va ghi hourly demand vao `/taxi/processed/hourly_demand`.

Kiem tra output:

```bash
hdfs dfs -ls /taxi/processed/hourly_demand
```

## 5. Train Random Forest va danh gia

```bash
spark-submit spark_jobs/02_train_model.py
```

Job dung train set 01-24/01/2026, test set 25-31/01/2026 va giu nguyen:

- `RandomForestRegressor`
- `numTrees=100`
- `maxDepth=10`
- `seed=42`

Model duoc ghi vao `/taxi/models/random_forest`, prediction vao
`/taxi/output/rf_predictions`, va metric local vao
`dashboard_data/metrics.json`.

Kiem tra model va prediction:

```bash
hdfs dfs -ls /taxi/models/random_forest
hdfs dfs -ls /taxi/output/rf_predictions
```

## 6. Export du lieu cho dashboard

```bash
spark-submit spark_jobs/03_export_dashboard.py
```

Job tao lai ba thu muc CSV ma `dashboard/app.py` dang su dung:

- `dashboard_data/hourly`
- `dashboard_data/zones`
- `dashboard_data/predictions`

Schema cua ba output duoc giu nguyen. Job chi overwrite cac output derived nay,
khong xoa dataset raw.

## 7. Cai dependency dashboard

Neu `.venv` chua ton tai:

```bash
python3 -m venv .venv
```

Kich hoat moi truong va cai dependency:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 8. Chay Streamlit

```bash
source .venv/bin/activate
streamlit run dashboard/app.py
```

Dashboard doc CSV va `dashboard_data/metrics.json` do pipeline tao. Cac output
nay khong nam trong Git. Sau khi clone, chay cac buoc tu 2 den 6 de tao du lieu
cho dashboard.
