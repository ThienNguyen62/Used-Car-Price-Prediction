# 04. Data Preprocessing

## 4.1. Data Cleaning & Feature Selection

### Mục đích

Chuyển các cột thô thành đầu vào có cấu trúc, tách biến mục tiêu và giữ cùng quy tắc chuyển đổi cho chuẩn bị dữ liệu có nhãn và dự đoán.

### Input

- CSV gốc `data/raw/cars.csv` và [lần chia Train/Test đã lưu](../data/splits/train_test_split.json).
- [Kết quả chất lượng dữ liệu Phase 2](02_data_understanding.md#26-data-understanding-report) và [kết quả EDA trên Train](03_eda.md).

### Phương pháp

1. Kiểm tra SHA-256 của CSV và độ phủ chỉ mục trước khi nạp Train/Test. Dùng lại toàn bộ chỉ mục đã lưu.
2. Trong từng tập riêng biệt, so sánh cả 13 cột thô, gồm cả giá bán, và giữ lần xuất hiện đầu tiên của mỗi dòng trùng hoàn toàn. Thực hiện bước này trước khi bỏ cột hoặc chuyển đổi đơn vị.
3. Trích hãng xe từ tiền tố `name`. Nhận diện riêng `Land Rover` và `Ashok Leyland` theo dữ liệu Train. Các tên còn lại dùng từ đầu tiên và tên rỗng được giữ dưới dạng thiếu.
4. Tách `mileage` thành `mileage_value` và `mileage_unit`. Chuẩn hóa cách viết `kmpl` thành `km/l` và giữ riêng `km/kg`. Giá trị 0 kèm đơn vị hợp lệ được giữ để đánh giá sau.
5. Chuyển `engine` và `max_power` thành số dương với đơn vị đầu vào lần lượt là `cc` và `bhp`. Các số đo có chuỗi rỗng, thiếu phần số hoặc đơn vị, hoặc sai định dạng quy định được chuyển thành giá trị thiếu.
6. Tách `selling_price` thành target. Dùng cùng quy tắc cố định cho Test và chỉ kiểm tra kích thước, cột và sự khớp chỉ mục.

### Implementation

Chạy toàn bộ [03_data_preprocessing.ipynb](../notebooks/03_data_preprocessing.ipynb) với kernel `.venv`. [src/preprocess.py](../src/preprocess.py) cung cấp ba điểm vào.

- `load_saved_split(project_dir)` đọc CSV và manifest rồi trả lại hai DataFrame thô theo chỉ mục đã lưu.
- `prepare_labeled_split(frame)` xử lý một tập có nhãn, loại dòng trùng hoàn toàn và trả về `X, y` cùng chỉ mục.
- `transform_features(frame)` dùng khi dự đoán. Hàm nhận các cột đầu vào thô, giữ nguyên số dòng, không cần `selling_price` hoặc `torque` và trả về các feature theo thứ tự cố định. Với số đo, đầu vào dự đoán dùng chuỗi kèm đơn vị, ví dụ `"21.3 kmpl"`, `"1248 CC"` và `"83 bhp"`.

### Output

Bốn đối tượng `X_train`, `y_train`, `X_test` và `y_test` nằm trong bộ nhớ. Mỗi bảng feature có 12 cột. Target là Series `selling_price` có cùng chỉ mục với bảng feature tương ứng.

### Kết quả

| Tập | Dòng trước | Cột thô trước | Dòng trùng đã bỏ | Dòng sau | Feature sau | Target sau |
|---|---:|---:|---:|---:|---:|---:|
| Train | 6.519 | 13 | 986 | 5.533 | 12 | 1 |
| Test | 1.609 | 13 | 216 | 1.393 | 12 | 1 |

Trên các dòng Train được giữ, số ô thiếu của `mileage` và `engine` đều giữ ở 164. `max_power` tăng từ 161 lên 165 ô thiếu sau khi chuyển đổi ba giá trị `"0"` thiếu đơn vị và một giá trị `" bhp"` thiếu phần số. Train có 32 hãng sau khi trích xuất.

Đã chạy `nbclient` với kernel `.venv` mới từ gốc dự án và từ `notebooks/`; mỗi lần chạy đủ 4/4 cell code. Kiểm tra trực tiếp module xác nhận hai cách ghi đơn vị mileage, dữ liệu số sai định dạng, target khớp chỉ mục và hàm dự đoán giữ nguyên số dòng. SHA-256 của CSV và manifest không đổi.

### Nhận xét và lý do lựa chọn Feature

- Giữ `year`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner` và `seats` dưới dạng đầu vào hiện có. EDA trên Train cho thấy `year` và `km_driven` có liên hệ với giá, còn các cột khác vẫn là ứng viên sẽ được đánh giá ở giai đoạn mô hình.
- Giữ hãng xe thay cho `name` đầy đủ để lưu thông tin thương hiệu. Giữ số đo `mileage_value`, `engine` và `max_power` dưới dạng số, đồng thời giữ `mileage_unit` để phân biệt các thang đo.
- Tạm bỏ `torque` vì cách ghi trộn đơn vị và thông tin RPM cần một quy tắc phân tích được xác minh riêng. Các quyết định trên dựa vào phạm vi bước 4.1 và dữ liệu Train.

### Hạn chế

Quy tắc theo tiền tố có thể nhận sai tên hãng nhiều từ chưa thấy hoặc tên xe có cách viết khác. Phép loại trùng chỉ xử lý các dòng giống hệt nhau. Các giá trị thiếu vẫn được giữ trong kết quả. Imputation, Encoding, Scaling và Training thuộc các bước tiếp theo.
