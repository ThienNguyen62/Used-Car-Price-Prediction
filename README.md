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

Notebook đọc `data/raw/cars.csv`, xem mẫu, kiểm tra kích thước, tên cột, kiểu dữ liệu, giá trị thiếu, bản ghi trùng, tính hợp lệ và tính nhất quán. Giai đoạn tìm hiểu dữ liệu đã thực thi và xác minh đến mục **2.5.4 – Data Consistency**. Xem [tài liệu tìm hiểu dữ liệu](docs/02_date_understanding.md) để đối chiếu kết quả.
