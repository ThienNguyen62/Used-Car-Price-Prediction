# Used Car Price Prediction

## 1. Project Overview

Hệ thống dự đoán giá bán ô tô cũ bằng Machine Learning.

[Kiến trúc hệ thống](docs/00_system_architecture.md) · [Mục lục tài liệu theo phase](docs/README.md)

## 2. Chạy notebook tìm hiểu dữ liệu

Từ thư mục gốc của dự án, tạo `.venv` nếu chưa có. Trong PowerShell, cài và kiểm tra các thư viện cần cho notebook bằng Python của môi trường này.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install pandas ipykernel
& .\.venv\Scripts\python.exe -m pip show ipykernel
```

Mở [01_data_understanding.ipynb](notebooks/01_data_understanding.ipynb) trong VS Code. Chọn kernel Python từ `.venv`, khởi động lại kernel và chọn **Run All**.

Notebook đọc `data/raw/cars.csv`, xem mẫu, kiểm tra kích thước, tên cột, kiểu dữ liệu, giá trị thiếu, bản ghi trùng, tính hợp lệ và tính nhất quán.

Phase 2 đã hoàn thành đến **2.6 – Data Understanding Report**. Cả 9 cell code chạy lại thành công bằng kernel mới từ `.venv` và cho kết quả văn bản trùng với bản đã lưu. [Báo cáo Phase 2](docs/02_data_understanding.md#26-data-understanding-report)

## 3. Chạy notebook EDA

Từ thư mục gốc, cài các gói dùng trong notebook vào `.venv`.

```powershell
& .\.venv\Scripts\python.exe -m pip install pandas numpy matplotlib seaborn ipykernel
```

Mở [02_eda.ipynb](notebooks/02_eda.ipynb), chọn kernel `.venv` và chạy toàn bộ notebook. **Phase 3 đã hoàn thành** với thống kê mô tả và 7 biểu đồ từ Train. Lần chia theo nhóm có 6.519 dòng Train, 1.609 dòng Test và 0 nhóm giao nhau. Notebook tái sử dụng [tệp chia đã lưu](data/splits/train_test_split.json). [Báo cáo Phase 3](docs/03_eda.md)

## 4. Tiền xử lý dữ liệu

Đã hoàn thành **Phase 4 – Data Preprocessing**. Bộ tiền xử lý trong `src/preprocess.py` tái sử dụng lần chia đã lưu và được kiểm tra trên 5.533 dòng Train sau khi loại trùng. Ma trận Train của bước kiểm tra có 55 cột sau điền thiếu, one-hot và chuẩn hóa. Test vẫn giữ riêng để đánh giá cuối.

Trong `.venv`, cài scikit-learn bằng `python -m pip install scikit-learn` nếu cần, sau đó chạy [03_data_preprocessing.ipynb](notebooks/03_data_preprocessing.ipynb). [Báo cáo Phase 4](docs/04_data_preprocessing.md)

## 5. Baseline và huấn luyện mô hình

Đã hoàn thành **Phase 5** với kiểm định chéo GroupKFold 5 fold trên Train. Random Forest có MAE trung bình thấp nhất, khoảng **79.544 INR**, và được ưu tiên cho bước đánh giá tiếp theo. Chạy [04_model_experiments.ipynb](notebooks/04_model_experiments.ipynb) với kernel `.venv` hoặc dùng `& .\.venv\Scripts\python.exe -m src.train` từ thư mục gốc. [Báo cáo Phase 5](docs/05_model_training.md)

## 6. Đánh giá mô hình

Đã hoàn thành **Phase 6**. Random Forest được fit lại trên 5.533 dòng Train và đánh giá trên 1.393 dòng Test giữ riêng. Kết quả Test đạt **MAE 80.259,61 INR**, **RMSE 162.344,48 INR** và **R² 0,8872**. [Notebook đánh giá](notebooks/05_model_evaluation.ipynb) · [Chỉ số](reports/metrics.json) · [Báo cáo Phase 6](docs/06_model_evaluation.md)

## 7. Lưu mô hình và dự đoán

Đã hoàn thành **Phase 7**. [Pipeline Random Forest đã fit](models/model.joblib) tải được trong tiến trình Python mới và cho dự đoán khớp với trước khi lưu. Từ thư mục gốc, dùng `& .\.venv\Scripts\python.exe -m src.predict cars.json` để dự đoán từ file JSON. [Schema đầu vào và phiên bản thư viện](docs/07_model_persistence.md)
