"""Present completed project results and predict used-car prices with Streamlit."""

from base64 import b64decode
import json
import logging
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import DEFAULT_MODEL_PATH, load_model, predict_prices


ROOT = Path(__file__).resolve().parent
PAGES = ("Tổng quan", "Phân tích dữ liệu", "Đánh giá mô hình", "Dự đoán giá")
LOGGER = logging.getLogger(__name__)

# Mean and sample standard deviation from the saved Phase 5 notebook.
CV_RESULTS = {
    "RandomForestRegressor": ((79544.0603, 5777.1950), (167736.4059, 50864.3387), (0.8989, 0.0278)),
    "LinearRegression": ((140038.8653, 10471.7395), (280299.6153, 53137.7638), (0.7102, 0.0668)),
    "DummyRegressor": ((277132.2313, 18467.9566), (535242.7549, 85468.5061), (-0.0471, 0.0083)),
}
EDA_CHARTS = (
    ("eda-code-3", "Phân bố giá bán", "Giá lệch phải, trung vị 450.000 INR."),
    ("eda-code-4", "Boxplot giá bán", "483 mức giá vượt ngưỡng trên 1.297.500 INR theo quy tắc 1,5 IQR."),
    ("eda-code-5", "Năm sản xuất và giá bán", "Tương quan Pearson với giá là +0,404."),
    ("eda-code-6", "Quãng đường và giá bán", "Tương quan Pearson với giá là −0,211."),
    ("eda-code-7", "Giá trung vị theo nhiên liệu", "Diesel có trung vị 550.000 INR trên 3.469 dòng Train."),
    ("eda-code-8", "Giá trung vị theo hộp số", "Số tự động 1.000.000 INR, số sàn 400.000 INR."),
    ("eda-code-9", "Tương quan Pearson", "Ma trận gồm giá bán, năm sản xuất, quãng đường và số ghế."),
)
FUEL = {"Dầu diesel": "Diesel", "Xăng": "Petrol", "CNG": "CNG", "LPG": "LPG"}
SELLER = {"Cá nhân": "Individual", "Đại lý": "Dealer", "Đại lý Trustmark": "Trustmark Dealer"}
TRANSMISSION = {"Số sàn": "Manual", "Số tự động": "Automatic"}
OWNER = {
    "Chủ thứ nhất": "First Owner", "Chủ thứ hai": "Second Owner", "Chủ thứ ba": "Third Owner",
    "Chủ thứ tư trở lên": "Fourth & Above Owner", "Xe lái thử": "Test Drive Car",
}


def number_vi(value, decimals=0):
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def read_json(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def notebook_charts(relative_path, cell_ids):
    cells = {cell["id"]: cell for cell in read_json(relative_path)["cells"] if "id" in cell}
    return [
        b64decode(next(
            output["data"]["image/png"]
            for output in cells[cell_id]["outputs"]
            if "image/png" in output.get("data", {})
        ))
        for cell_id in cell_ids
    ]


@st.cache_resource(show_spinner=False)
def cached_model(path, modified_ns):
    """Use the artifact modification time as part of the cache key."""
    return load_model(path)


def show_overview():
    st.title("Tổng quan")
    st.write("Dự đoán giá bán ô tô cũ bằng mô hình học máy, từ dữ liệu CarDekho đến giá ước tính theo INR.")
    left, middle, right = st.columns(3)
    left.metric("Bản ghi gốc", "8.128", border=True)
    middle.metric("Thuộc tính", "13", border=True)
    right.metric("Mô hình dự đoán", "Random Forest", border=True)
    st.subheader("Dữ liệu CarDekho")
    st.write(
        "Dữ liệu gồm giá bán và các thông tin như năm sản xuất, quãng đường đã đi, "
        "nhiên liệu và hộp số. Giá bán là biến mục tiêu."
    )
    st.subheader("Kiến trúc hệ thống")
    with st.container(border=True):
        st.markdown("**Huấn luyện:** CSV → chia tập theo nhóm → tiền xử lý → Random Forest → Joblib")
        st.markdown("**Dự đoán:** Form Streamlit → src.predict → pipeline đã lưu → giá ước tính")
    st.caption("Nguồn: docs/00_system_architecture.md và docs/02_data_understanding.md.")


def show_eda():
    st.title("Phân tích dữ liệu")
    st.write("Các kết quả bên dưới được tính trên tập Train ở Phase 3, trước khi loại dòng trùng ở Phase 4.")
    left, middle, right = st.columns(3)
    left.metric("Bản ghi Train", "6.519", border=True)
    middle.metric("Giá bán trung vị", "450.000 INR", border=True)
    right.metric("Giá bán trung bình", "637.826 INR", border=True)
    st.caption("Nguồn: notebooks/02_eda.ipynb và docs/03_eda.md.")
    try:
        images = notebook_charts("notebooks/02_eda.ipynb", [chart[0] for chart in EDA_CHARTS])
    except (OSError, ValueError, KeyError, StopIteration):
        st.error("Không đọc được biểu đồ EDA đã lưu. Kiểm tra notebooks/02_eda.ipynb.")
        return

    tabs = st.tabs(["Phân bố giá", "Quan hệ với giá", "So sánh nhóm", "Tương quan"])
    for tab, indexes in zip(tabs, ((0, 1), (2, 3), (4, 5), (6,))):
        with tab:
            for column, index in zip(st.columns(len(indexes)), indexes):
                with column:
                    _, title, caption = EDA_CHARTS[index]
                    st.markdown(f"**{title}**")
                    st.image(images[index], width="stretch")
                    st.caption(caption)


def show_evaluation():
    st.title("Đánh giá mô hình")
    st.subheader("Kiểm định chéo trên Train")
    st.write("Ba mô hình dùng cùng 5 fold GroupKFold. Bảng ghi trung bình ± độ lệch chuẩn.")
    rows = []
    for model, (mae, rmse, r2) in CV_RESULTS.items():
        rows.append({
            "Mô hình": model,
            "MAE (INR)": f"{number_vi(mae[0])} ± {number_vi(mae[1])}",
            "RMSE (INR)": f"{number_vi(rmse[0])} ± {number_vi(rmse[1])}",
            "R²": f"{number_vi(r2[0], 4)} ± {number_vi(r2[1], 4)}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Nguồn: notebooks/04_model_experiments.ipynb và docs/05_model_training.md.")

    try:
        report = read_json("reports/metrics.json")
        test = report["test_metrics"]
        test_values = (test["mae"], test["rmse"], test["r2"])
        test_rows = report["test_rows"]
    except (OSError, ValueError, KeyError, TypeError):
        st.error("Không đọc được chỉ số Test. Kiểm tra reports/metrics.json.")
        return

    st.subheader("Random Forest trên tập Test giữ riêng")
    st.write(f"{number_vi(test_rows)} dòng Test sau loại trùng. Mô hình được chọn theo MAE kiểm định chéo.")
    for column, label, value, decimals in zip(st.columns(3), ("MAE", "RMSE", "R²"), test_values, (2, 2, 4)):
        column.metric(label, number_vi(value, decimals) + (" INR" if label != "R²" else ""), border=True)
    st.caption("Nguồn: reports/metrics.json.")
    try:
        actual_vs_predicted, residuals = notebook_charts(
            "notebooks/05_model_evaluation.ipynb", ["evaluation-code-3", "evaluation-code-4"]
        )
    except (OSError, ValueError, KeyError, StopIteration):
        st.warning("Không đọc được biểu đồ đánh giá đã lưu.")
        return
    left, right = st.columns(2)
    left.image(actual_vs_predicted, caption="Giá thực tế và giá dự đoán", width="stretch")
    right.image(residuals, caption="Phân bố sai số", width="stretch")


def show_prediction():
    st.title("Dự đoán giá")
    st.write("Nhập tên xe. Các trường còn lại có thể để trống nếu bạn chưa có thông tin.")
    with st.form("car_prediction"):
        name = st.text_input("Tên xe", placeholder="Ví dụ: Maruti Swift Dzire VDI")
        left, right = st.columns(2)
        with left:
            year = st.number_input("Năm sản xuất", min_value=1000, max_value=9999, value=None, step=1)
            distance = st.number_input("Quãng đường đã đi (km)", min_value=0, value=None, step=1)
            seats = st.number_input("Số ghế", min_value=1, value=None, step=1)
            engine = st.number_input("Dung tích động cơ (cc)", min_value=0.0, value=None)
            power = st.number_input("Công suất tối đa (bhp)", min_value=0.0, value=None)
        with right:
            fuel = st.selectbox("Nhiên liệu", list(FUEL), index=None, placeholder="Chọn nhiên liệu")
            seller = st.selectbox("Loại người bán", list(SELLER), index=None, placeholder="Chọn loại người bán")
            transmission = st.selectbox("Hộp số", list(TRANSMISSION), index=None, placeholder="Chọn hộp số")
            owner = st.selectbox("Số đời chủ", list(OWNER), index=None, placeholder="Chọn số đời chủ")
            mileage = st.number_input("Hiệu suất nhiên liệu", min_value=0.0, value=None)
            unit = st.selectbox("Đơn vị hiệu suất", ["km/l", "km/kg"], index=None, placeholder="Chọn đơn vị")
        submitted = st.form_submit_button("Dự đoán giá bán", type="primary", width="stretch")
    if not submitted:
        return

    problems = []
    if not name.strip():
        problems.append("Nhập tên xe.")
    if (mileage is None) != (unit is None):
        problems.append("Nhập cả giá trị hiệu suất và đơn vị, hoặc để trống cả hai.")
    if any(value is not None and (not isfinite(value) or value <= 0) for value in (engine, power)):
        problems.append("Dung tích động cơ và công suất phải lớn hơn 0 khi có giá trị.")
    if mileage is not None and not isfinite(mileage):
        problems.append("Hiệu suất nhiên liệu phải là số hữu hạn.")
    if problems:
        st.error(" ".join(problems))
        return

    record = {
        "name": name.strip(), "year": year, "km_driven": distance, "seats": seats,
        "fuel": FUEL.get(fuel), "seller_type": SELLER.get(seller),
        "transmission": TRANSMISSION.get(transmission), "owner": OWNER.get(owner),
        "mileage": f"{mileage:g} {unit}" if mileage is not None else None,
        "engine": f"{engine:g} cc" if engine is not None else None,
        "max_power": f"{power:g} bhp" if power is not None else None,
    }
    try:
        with st.spinner("Đang dự đoán…"):
            pipeline = cached_model(DEFAULT_MODEL_PATH, DEFAULT_MODEL_PATH.stat().st_mtime_ns)
            price = float(predict_prices(pd.DataFrame([record]), pipeline).iloc[0])
        if not isfinite(price):
            raise ValueError("Non-finite prediction")
    except FileNotFoundError:
        st.error("Thiếu tệp models/model.joblib. Khôi phục pipeline đã lưu rồi thử lại.")
        return
    except Exception:
        LOGGER.exception("Prediction failed")
        st.error("Không thể dự đoán. Kiểm tra dữ liệu nhập và phiên bản thư viện của pipeline.")
        return
    st.metric("Giá bán ước tính", f"{number_vi(price, 2)} INR", border=True)
    st.caption("Giá ước tính dựa trên dữ liệu CarDekho.")


def main():
    st.set_page_config(page_title="Dự đoán giá ô tô cũ", page_icon="🚘", layout="wide")
    with st.sidebar:
        st.title("Giá ô tô cũ")
        page = st.radio("Điều hướng", PAGES)
    handlers = dict(zip(PAGES, (show_overview, show_eda, show_evaluation, show_prediction)))
    handlers[page]()


if __name__ == "__main__":
    main()
