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

**Tiến độ:** Đã hoàn thành Phase 2 đến mục **2.6 – Data Understanding Report**. Cả 9 cell code chạy lại thành công bằng kernel mới từ `.venv` và cho kết quả văn bản trùng với bản đã lưu. EDA chưa được triển khai. [Báo cáo Phase 2](docs/02_date_understanding.md#26-data-understanding-report)
