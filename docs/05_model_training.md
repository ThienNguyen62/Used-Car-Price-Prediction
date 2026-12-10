# 05. Baseline & Model Training

## Mục đích

Thiết lập mốc dự đoán giá bán bằng trung vị, rồi so sánh hai mô hình hồi quy trên cùng các fold của Train. Ưu tiên MAE trung bình để chọn ứng viên cho bước đánh giá tiếp theo.

## Input

- `data/raw/cars.csv` và [manifest lần chia](../data/splits/train_test_split.json).
- `selling_price` là target tính bằng INR. Nhóm dùng đúng 12 cột đầu vào thô đã ghi trong manifest, gồm cả các nhóm có giá trị thiếu.
- [Pipeline Phase 4](04_data_preprocessing.md), được khởi tạo mới trước khi fit trên từng fold.

## Phương pháp

1. Tái sử dụng các dòng Train của lần chia đã lưu. Loại các dòng trùng hoàn toàn bằng quy tắc Phase 4 trước khi tạo lại nhóm theo thuộc tính đầu vào.
2. Dùng `GroupKFold(n_splits=5)` tạo một bộ fold chung cho cả ba mô hình. Kiểm tra không có nhóm nào xuất hiện đồng thời ở phần fit và validation trong một fold.
3. Đặt bộ tiền xử lý và estimator trong cùng `Pipeline`. Với mỗi fold, `cross_validate` fit pipeline trên phần huấn luyện, rồi chấm trên phần validation. Linear Regression dùng chuẩn hóa cột số. Dummy và Random Forest bỏ bước chuẩn hóa.
4. Báo cáo trung bình và độ lệch chuẩn mẫu của MAE, RMSE và R² qua năm fold. MAE và RMSE tính bằng INR, còn R² không có đơn vị.

## Implementation

Mở [04_model_experiments.ipynb](../notebooks/04_model_experiments.ipynb) với kernel `.venv` và chạy toàn bộ. Có thể chạy cùng quy trình từ thư mục gốc bằng `& .\.venv\Scripts\python.exe -m src.train`.

[src/train.py](../src/train.py) dùng `DummyRegressor(strategy="median")`, `LinearRegression()` và `RandomForestRegressor(random_state=42)`. Random Forest giữ các siêu tham số mặc định khác.

## Output

Notebook hiển thị điểm của 15 lượt chấm và bảng tổng hợp ba mô hình, sắp xếp theo MAE trung bình. Tập Test dành cho đánh giá cuối.

## Kết quả

Kiểm định chéo dùng **5.533 dòng Train** sau loại trùng, thuộc **5.359 nhóm**. MAE và RMSE dưới đây làm tròn đến INR.

| Mô hình | MAE trung bình ± SD | RMSE trung bình ± SD | R² trung bình ± SD |
|---|---:|---:|---:|
| DummyRegressor (median) | 277.132 ± 18.468 | 535.243 ± 85.469 | −0,0471 ± 0,0083 |
| LinearRegression | 140.039 ± 10.472 | 280.300 ± 53.138 | 0,7102 ± 0,0668 |
| RandomForestRegressor | **79.544 ± 5.777** | **167.736 ± 50.864** | **0,8989 ± 0,0278** |

Notebook chạy bằng `nbclient` với kernel `.venv` và scikit-learn 1.10.0. Bảng tổng hợp trùng với kết quả chạy `python -m src.train`. Mỗi dòng Train xuất hiện đúng một lần ở phần validation, các nhóm trong hai phần của mỗi fold không giao nhau, và MAE của Dummy khớp với phép tính trực tiếp từ trung vị của từng phần fit. SHA-256 của CSV gốc và manifest giữ nguyên.

## Nhận xét và lý do lựa chọn mô hình

Dummy dự đoán trung vị của target trong phần fit của từng fold và tạo mốc so sánh theo MAE. Linear Regression cho thấy kết quả của mô hình tuyến tính trên các feature đã biến đổi. Random Forest có thể biểu diễn quan hệ phi tuyến và tương tác giữa các feature.

Random Forest có MAE trung bình thấp nhất, giảm khoảng **71,3%** so với Dummy, và cũng có RMSE trung bình thấp nhất. Vì vậy, đây là ứng viên ưu tiên cho bước đánh giá tiếp theo.

## Hạn chế

Kết quả chỉ phản ánh kiểm định chéo trên Train. Độ lệch chuẩn mô tả biến động giữa các fold. Khóa nhóm giảm nguy cơ các dòng có đầu vào giống nhau xuất hiện ở cả hai phía, nhưng chưa bao quát mọi bản ghi gần trùng. Chưa tối ưu siêu tham số, chấm điểm Test hoặc lưu mô hình chính thức.
