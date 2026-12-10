# 07. Model Persistence

## Mục đích

Lưu cùng một đối tượng chứa tiền xử lý đã fit và Random Forest. Khi dự đoán, ứng dụng có thể tải pipeline và truyền dữ liệu thô theo schema dưới đây.

## Input

- [Lần chia đã lưu](../data/splits/train_test_split.json) và CSV gốc `data/raw/cars.csv`. Dùng đúng 5.533 dòng Train sau loại trùng.
- Cấu hình [Phase 6](06_model_evaluation.md) được lưu đầy đủ trong [reports/metrics.json](../reports/metrics.json). Mô hình là `RandomForestRegressor` với 100 cây, `random_state=42`, `criterion="squared_error"` và các tham số còn lại giữ nguyên. Pipeline tắt chuẩn hóa cột số.

### Schema đầu vào dự đoán

Mỗi dòng cung cấp 11 trường. Có thể truyền `null` cho giá trị thiếu. Pipeline xử lý các giá trị thiếu hoặc sai định dạng theo quy tắc Phase 4.

| Trường | Kiểu dữ liệu | Ý nghĩa hoặc mẫu |
|---|---|---|
| `name` | Chuỗi | Tên xe để trích hãng, ví dụ `"Maruti Swift Dzire VDI"`. |
| `year` | Số nguyên | Năm sản xuất có bốn chữ số, ví dụ `2014`. |
| `km_driven` | Số không âm | Tổng quãng đường theo km, ví dụ `145500`. |
| `fuel` | Chuỗi | Nhiên liệu, ví dụ `"Diesel"`. |
| `seller_type` | Chuỗi | Nhóm người bán, ví dụ `"Individual"`. |
| `transmission` | Chuỗi | Hộp số, ví dụ `"Manual"`. |
| `owner` | Chuỗi | Lịch sử chủ xe, ví dụ `"First Owner"`. |
| `seats` | Số nguyên dương | Số ghế, ví dụ `5`. |
| `mileage` | Chuỗi kèm đơn vị | Ví dụ `"23.4 kmpl"`, `"23.4 km/l"` hoặc `"18 km/kg"`. |
| `engine` | Chuỗi kèm đơn vị | Dung tích, ví dụ `"1248 CC"`. |
| `max_power` | Chuỗi kèm đơn vị | Công suất, ví dụ `"74 bhp"`. |

Giá dự đoán trả về theo INR. `selling_price` và `torque` không nằm trong schema bắt buộc.

## Phương pháp

Phase 6 đã kết thúc tiến trình huấn luyện, nên lần này fit lại pipeline bằng `build_random_forest_pipeline()` trên toàn bộ Train sau loại trùng. So sánh tham số với cấu hình đã đánh giá ở Phase 6 trước khi fit. Lưu cả đối tượng pipeline bằng `joblib.dump(..., compress=3)`.

So sánh dự đoán trong RAM trước khi lưu với dự đoán sau khi tải trong cùng tiến trình. Sau đó gọi CLI trong một tiến trình Python mới với cùng dữ liệu đầu vào để kiểm tra việc tải và dự đoán độc lập.

## Implementation

[src/predict.py](../src/predict.py) cung cấp `load_model()` để tải pipeline và `predict_prices(rows, pipeline)` để dự đoán một giá cho mỗi dòng, giữ nguyên thứ tự và chỉ mục. Ứng dụng có thể tải một lần rồi tái sử dụng cho nhiều lượt dự đoán.

Từ thư mục gốc, CLI nhận một file JSON chứa một object hoặc một mảng object theo schema trên. Dùng `-` để đọc JSON từ stdin.

```powershell
& .\.venv\Scripts\python.exe -m src.predict cars.json
```

Để tái tạo pipeline trong môi trường phiên bản bên dưới, chạy đoạn Python sau từ thư mục gốc.

```python
from pathlib import Path

import joblib
from src.predict import DEFAULT_MODEL_PATH
from src.train import build_random_forest_pipeline, load_training_data

X_train, y_train, _ = load_training_data(Path.cwd())
pipeline = build_random_forest_pipeline()
pipeline.fit(X_train, y_train)
DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, DEFAULT_MODEL_PATH, compress=3)
```

## Output

- [models/model.joblib](../models/model.joblib) chứa các bước tiền xử lý đã fit và Random Forest đã fit.
- CLI trả về JSON có trường `predicted_price_inr` là một danh sách theo thứ tự dòng đầu vào.

## Kết quả

- Tệp `models/model.joblib` có **9.466.601 byte**. SHA-256 là `f81fa8dd17516cc3ce72c0c4e91c617b6a2047e0fd161305dc86d98f4ed91d45`.
- Đã kiểm tra 5 mẫu, gồm cả danh mục mới và đầu vào số đo sai định dạng hoặc thiếu. Chênh lệch tuyệt đối lớn nhất giữa dự đoán trước khi lưu và sau khi tải là **0 INR**, cả trong cùng tiến trình và khi gọi `python -m src.predict -` từ tiến trình mới. CLI xử lý được JSON một dòng hoặc danh sách.
- Đối chiếu SHA-256 xác nhận CSV gốc, tệp chia và chỉ số Phase 6 giữ nguyên.

| Thành phần | Phiên bản |
|---|---|
| Python | 3.14.7 |
| pandas | 3.1.2 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| scikit-learn | 1.10.0 |
| Joblib | 1.6.0 |

## Nhận xét

Pipeline mang theo các trung vị, danh sách nhãn one-hot và Random Forest đã fit. Khi dự đoán chỉ cần truyền dữ liệu thô đúng schema, giúp dùng lại chính xác quy tắc Phase 6.

## Hạn chế

Việc tải đã được kiểm tra với đúng các phiên bản ghi trong phần kết quả. Cần kiểm tra lại khi đổi phiên bản hoặc môi trường chạy. Chỉ tải tệp Joblib từ nguồn tin cậy. Phạm vi dừng ở lưu và tải mô hình, trước bước xây dựng website.
