import json
from pathlib import Path

import altair as alt
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="NYC Taxi Big Data",
    page_icon="🚕",
    layout="wide"
)

# =========================
# ĐỌC DỮ LIỆU SPARK ĐÃ XUẤT
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = PROJECT_ROOT / "dashboard_data"
ZONE_LOOKUP_PATH = PROJECT_ROOT / "data" / "taxi_zone_lookup.csv"


@st.cache_data(show_spinner=False)
def read_spark_csv(folder):
    files = sorted(folder.glob("part-*.csv"))

    if not files:
        st.error(f"Không tìm thấy dữ liệu trong: {folder}")
        st.stop()

    dfs = [pd.read_csv(file) for file in files]
    return pd.concat(dfs, ignore_index=True)


@st.cache_data(show_spinner=False)
def read_metrics(metrics_path):
    if not metrics_path.exists():
        st.error(f"Không tìm thấy metrics của mô hình: {metrics_path}")
        st.stop()

    try:
        with metrics_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Không thể đọc metrics của mô hình: {error}")
        st.stop()


@st.cache_data(show_spinner=False)
def read_zone_lookup(lookup_path):
    required_columns = {"LocationID", "Borough", "Zone", "service_zone"}

    if not lookup_path.exists():
        st.error(f"Không tìm thấy NYC Taxi Zone Lookup: {lookup_path}")
        st.stop()

    lookup = pd.read_csv(lookup_path, keep_default_na=False)
    missing_columns = sorted(required_columns - set(lookup.columns))

    if missing_columns:
        st.error(
            "Taxi Zone Lookup thiếu các cột bắt buộc: "
            + ", ".join(missing_columns)
        )
        st.stop()

    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"])
    return lookup


hourly = read_spark_csv(BASE_DIR / "hourly")
zones = read_spark_csv(BASE_DIR / "zones")
predictions = read_spark_csv(BASE_DIR / "predictions")
metrics = read_metrics(BASE_DIR / "metrics.json")
zone_lookup = read_zone_lookup(ZONE_LOOKUP_PATH)

required_metrics = {
    "rmse",
    "mae",
    "r2",
    "train_rows",
    "test_rows",
    "train_start_date",
    "train_end_date",
    "test_start_date",
    "test_end_date",
    "algorithm",
    "num_trees",
    "max_depth",
    "seed",
}
missing_metrics = sorted(required_metrics - metrics.keys())

if missing_metrics:
    st.error(
        "metrics.json thiếu các trường bắt buộc: " + ", ".join(missing_metrics)
    )
    st.stop()

# Chuyển kiểu dữ liệu
hourly["pickup_hour"] = pd.to_numeric(hourly["pickup_hour"])
hourly["total_trips"] = pd.to_numeric(hourly["total_trips"])

zones["PULocationID"] = pd.to_numeric(zones["PULocationID"])
zones["total_trips"] = pd.to_numeric(zones["total_trips"])

predictions["pickup_date"] = pd.to_datetime(predictions["pickup_date"])
predictions["pickup_hour"] = pd.to_numeric(predictions["pickup_hour"])
predictions["PULocationID"] = pd.to_numeric(predictions["PULocationID"])
predictions["demand"] = pd.to_numeric(predictions["demand"])
predictions["prediction"] = pd.to_numeric(predictions["prediction"])

# Ghép tên khu vực theo chuẩn NYC TLC; left join giữ lại mọi PULocationID.
zones = zones.merge(
    zone_lookup,
    how="left",
    left_on="PULocationID",
    right_on="LocationID",
    validate="many_to_one",
)
predictions = predictions.merge(
    zone_lookup,
    how="left",
    left_on="PULocationID",
    right_on="LocationID",
    validate="many_to_one",
)


def format_zone_option(location_id):
    """Hiển thị tên zone; fallback an toàn nếu lookup không có ID."""
    location_id = int(location_id)
    matched = zone_lookup.loc[zone_lookup["LocationID"] == location_id]

    if matched.empty:
        return f"Zone {location_id}"

    zone = matched.iloc[0]["Zone"]
    borough = matched.iloc[0]["Borough"]
    if pd.isna(zone) or pd.isna(borough):
        return f"Zone {location_id}"

    return f"{location_id} - {zone} - {borough}"


def format_zone_area(row):
    """Tạo nhãn Zone - Borough cho biểu đồ và KPI."""
    if pd.isna(row["Zone"]) or pd.isna(row["Borough"]):
        return f"Zone {int(row['PULocationID'])}"

    return f"{row['Zone']} - {row['Borough']}"


# Không cho prediction âm
predictions["prediction"] = predictions["prediction"].clip(lower=0)

# =========================
# HEADER
# =========================

st.title("🚕 Phân tích và dự báo nhu cầu sử dụng Taxi")
st.caption(
    "Big Data Project • Hadoop HDFS • Apache Spark • Spark MLlib • Streamlit"
)

# =========================
# THỐNG KÊ TỔNG QUAN
# =========================

total_trips = int(hourly["total_trips"].sum())

peak_row = hourly.loc[hourly["total_trips"].idxmax()]
peak_hour = int(peak_row["pickup_hour"])

top_zone_row = zones.loc[zones["total_trips"].idxmax()]
top_zone = int(top_zone_row["PULocationID"])
if pd.notna(top_zone_row["Zone"]) and pd.notna(top_zone_row["Borough"]):
    top_zone_name = str(top_zone_row["Zone"])
    top_zone_context = (
        f"{top_zone_row['Borough']} • PULocationID {top_zone}"
    )
else:
    top_zone_name = f"Zone {top_zone}"
    top_zone_context = f"PULocationID {top_zone}"

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Tổng số chuyến đã phân tích",
    f"{total_trips:,}"
)

col2.metric(
    "Giờ nhu cầu cao nhất",
    f"{peak_hour}:00"
)

with col3:
    st.markdown("**Khu vực có nhu cầu cao nhất**")
    st.markdown(f"### {top_zone_name}")
    st.caption(top_zone_context)

col4.metric(
    f"{metrics['algorithm']} R²",
    f"{metrics['r2']:.3f}"
)

st.divider()

# =========================
# BIỂU ĐỒ THEO GIỜ
# =========================

st.subheader("📈 Nhu cầu Taxi theo giờ")

hourly_chart_data = hourly.sort_values("pickup_hour")
hourly_y_max = float(hourly_chart_data["total_trips"].max())

hourly_chart = (
    alt.Chart(hourly_chart_data)
    .mark_line(point=True, color="#F4B400", strokeWidth=3)
    .encode(
        x=alt.X(
            "pickup_hour:Q",
            title="Giờ trong ngày",
            scale=alt.Scale(domain=[0, 23]),
            axis=alt.Axis(values=list(range(24)), labelAngle=0),
        ),
        y=alt.Y(
            "total_trips:Q",
            title="Tổng số chuyến",
            scale=alt.Scale(domain=[0, hourly_y_max * 1.1], nice=False),
            axis=alt.Axis(format=",d", tickCount=6),
        ),
        tooltip=[
            alt.Tooltip("pickup_hour:Q", title="Giờ", format=".0f"),
            alt.Tooltip("total_trips:Q", title="Số chuyến", format=",.0f"),
        ],
    )
    .properties(height=400)
)

st.altair_chart(hourly_chart, use_container_width=True)

st.caption(
    "Nhu cầu được xác định bằng số chuyến taxi bắt đầu trong từng giờ."
)

# =========================
# TOP KHU VỰC
# =========================

st.subheader("📍 Top 10 khu vực có nhu cầu Taxi cao nhất")

top10 = zones.sort_values(
    "total_trips",
    ascending=False
).head(10)

top10_chart = top10.copy()
top10_chart["Khu vực"] = top10_chart.apply(format_zone_area, axis=1)

top10_bar_chart = (
    alt.Chart(top10_chart)
    .mark_bar(color="#F4B400")
    .encode(
        x=alt.X(
            "total_trips:Q",
            title="Tổng số chuyến",
            axis=alt.Axis(format=",d"),
        ),
        y=alt.Y(
            "Khu vực:N",
            title=None,
            sort=alt.SortField(field="total_trips", order="descending"),
            axis=alt.Axis(labelLimit=420, labelPadding=10),
        ),
        tooltip=[
            alt.Tooltip("PULocationID:Q", title="PULocationID", format=".0f"),
            alt.Tooltip("Zone:N", title="Zone"),
            alt.Tooltip("Borough:N", title="Borough"),
            alt.Tooltip("total_trips:Q", title="Số chuyến", format=",.0f"),
        ],
    )
    .properties(height=420)
)

st.altair_chart(top10_bar_chart, use_container_width=True)

# =========================
# KẾT QUẢ MACHINE LEARNING
# =========================

st.divider()

st.subheader("🤖 Đánh giá mô hình dự báo")

m1, m2, m3 = st.columns(3)

m1.metric("RMSE", f"{metrics['rmse']:.2f}")
m2.metric("MAE", f"{metrics['mae']:.2f}")
m3.metric("R²", f"{metrics['r2']:.4f}")

s1, s2, p1, p2, p3 = st.columns(5)

s1.metric("Mẫu train", f"{metrics['train_rows']:,}")
s2.metric("Mẫu test", f"{metrics['test_rows']:,}")
p1.metric("numTrees", metrics["num_trees"])
p2.metric("maxDepth", metrics["max_depth"])
p3.metric("seed", metrics["seed"])

train_start = pd.to_datetime(metrics["train_start_date"]).strftime("%d/%m/%Y")
train_end = pd.to_datetime(metrics["train_end_date"]).strftime("%d/%m/%Y")
test_start = pd.to_datetime(metrics["test_start_date"]).strftime("%d/%m/%Y")
test_end = pd.to_datetime(metrics["test_end_date"]).strftime("%d/%m/%Y")

st.info(
    f"Mô hình **{metrics['algorithm']}** được huấn luyện bằng Spark MLlib. "
    f"Tập train: **{train_start} – {train_end}** "
    f"({metrics['train_rows']:,} mẫu). "
    f"Tập test: **{test_start} – {test_end}** "
    f"({metrics['test_rows']:,} mẫu)."
)

# =========================
# THỰC TẾ VS DỰ BÁO
# =========================

st.subheader("📊 Nhu cầu thực tế và dự báo")

compare = (
    predictions.groupby("pickup_date")[["demand", "prediction"]]
    .sum()
    .sort_index()
)

compare.columns = [
    "Nhu cầu thực tế",
    "Nhu cầu dự báo"
]

st.line_chart(compare)

# =========================
# DỰ BÁO TƯƠNG TÁC
# =========================

st.divider()

st.subheader("Tra cứu kết quả dự báo trên tập kiểm thử")

st.info(
    f"Dữ liệu tra cứu thuộc tập test **{test_start}–{test_end}**. "
    "Đây là kết quả dự báo trên dữ liệu lịch sử trong tập kiểm thử, "
    "không phải dự báo cho ngày tương lai."
)

dates = sorted(predictions["pickup_date"].dt.date.unique())

selected_date = st.selectbox(
    "Chọn ngày",
    dates,
    format_func=lambda value: value.strftime("%d/%m/%Y"),
)

date_predictions = predictions[
    predictions["pickup_date"].dt.date == selected_date
]

available_hours = sorted(date_predictions["pickup_hour"].unique().astype(int))
default_hour = 18 if 18 in available_hours else available_hours[0]

if st.session_state.get("test_hour") not in available_hours:
    st.session_state["test_hour"] = default_hour

selected_hour = st.selectbox(
    "Chọn giờ",
    available_hours,
    format_func=lambda value: f"{value}:00",
    key="test_hour",
)

hour_predictions = date_predictions[
    date_predictions["pickup_hour"] == selected_hour
]

available_zones = sorted(
    hour_predictions["PULocationID"].unique().astype(int)
)

if st.session_state.get("test_zone") not in available_zones:
    st.session_state["test_zone"] = available_zones[0]

selected_zone = st.selectbox(
    "Chọn khu vực đón",
    available_zones,
    format_func=format_zone_option,
    key="test_zone",
)

result = hour_predictions[
    hour_predictions["PULocationID"] == selected_zone
]

if len(result) > 0:

    row = result.iloc[0]

    c1, c2 = st.columns(2)

    c1.metric(
        "Nhu cầu thực tế",
        f"{int(row['demand'])} chuyến"
    )

    c2.metric(
        "Nhu cầu dự báo",
        f"{row['prediction']:.0f} chuyến"
    )

else:

    st.warning(
        "Không có dữ liệu cho ngày, giờ và khu vực này."
    )

# =========================
# KIẾN TRÚC
# =========================

st.divider()

st.subheader("⚙️ Kiến trúc xử lý Big Data")

st.code(
f"""
NYC Yellow Taxi Dataset
          ↓
     Hadoop HDFS
   /taxi/raw
          ↓
     Apache Spark
          ↓
Làm sạch + tổng hợp
theo giờ và khu vực
          ↓
   Spark MLlib
 {metrics['algorithm']}
          ↓
 /taxi/processed
 /taxi/output
          ↓
 Streamlit Dashboard
""",
language="text"
)

st.caption(
    "Đồ án phân tích và dự báo nhu cầu sử dụng phương tiện công cộng."
)
