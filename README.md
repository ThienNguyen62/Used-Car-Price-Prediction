# Used Car Price Prediction

## 1. Project Overview

Hệ thống dự đoán giá bán ô tô cũ bằng Machine Learning.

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

**Tiến độ:** Đã hoàn thành **4.1 – Data Cleaning & Feature Selection**. Chạy [03_data_preprocessing.ipynb](notebooks/03_data_preprocessing.ipynb) với kernel `.venv` để tái sử dụng lần chia đã lưu, loại dòng trùng riêng trong từng tập và kiểm tra 12 feature cùng target `selling_price`. Chuẩn bị dữ liệu có nhãn và dự đoán dùng chung quy tắc chuyển đổi trong `src/preprocess.py`. [Báo cáo bước 4.1](docs/04_data_preprocessing.md)
