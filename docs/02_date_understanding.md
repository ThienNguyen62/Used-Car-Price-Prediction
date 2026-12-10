# 02. Data Collection & Data Understanding

## 2.1. Lựa chọn nguồn dữ liệu

### Phương pháp thu thập

Dự án sử dụng Public Dataset có sẵn thay vì tự thu thập dữ liệu bằng Web Scraping hoặc API.

Mục đích là tiết kiệm thời gian và tập trung vào quy trình Machine Learning.

### Thông tin nguồn dữ liệu

- Tên dataset: Vehicle Dataset from CarDekho.
- Người công bố: Nehal Birla và 2 cộng tác viên.
- Nền tảng phân phối: Kaggle.
- Định dạng: CSV.
- File lựa chọn: Car details v3.csv.
- Số lượng bản ghi dự kiến: 8.128.
- Số lượng thuộc tính dự kiến: 13.
- Target dự kiến: selling_price.
- Giấy phép: Open Database / Database Contents.

Nguồn: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

### Lý do lựa chọn

- Phù hợp với bài toán dự đoán giá ô tô cũ.
- Có dữ liệu giá bán để thực hiện Supervised Learning.
- Có nhiều dạng thuộc tính để thực hành tiền xử lý.
- Quy mô phù hợp với tài nguyên máy tính cá nhân.
- Phù hợp với phạm vi và thời gian của dự án.

### Hạn chế

- Chưa xác nhận đầy đủ phương pháp và thời điểm thu thập dữ liệu.
- Chưa xác nhận giá niêm yết hay giá giao dịch thực tế.
- Chưa kiểm chứng chất lượng dữ liệu.
- Không mặc định kết quả dự đoán có thể áp dụng cho thị trường Việt Nam.
## 2.2. Data Loading – Đọc dữ liệu

### Mục đích

Đọc dữ liệu từ file CSV vào bộ nhớ chương trình để phục vụ quá trình kiểm tra, phân tích và tiền xử lý dữ liệu.

### Công nghệ sử dụng

Sử dụng thư viện Pandas để đọc và biểu diễn dữ liệu dưới dạng DataFrame.

DataFrame là cấu trúc dữ liệu dạng bảng hai chiều, gồm các dòng, cột và chỉ mục.

### Input

- File: data/raw/cars.csv
- Định dạng: CSV.
- Trạng thái: Dữ liệu gốc, chưa qua xử lý.

### Processing

1. Đọc file CSV bằng pandas.read_csv().
2. Hiển thị 5 bản ghi đầu tiên bằng df.head().
3. Kiểm tra kích thước dữ liệu bằng df.shape.
4. Xác định danh sách thuộc tính bằng df.columns.

### Implementation

- File thực thi: src/data_understanding.py
- Lệnh thực thi: python src/data_understanding.py
- Thư mục thực thi: Thư mục gốc của dự án.

### Output

- Mẫu dữ liệu gồm 5 bản ghi đầu tiên.
- Số lượng bản ghi.
- Số lượng thuộc tính.
- Danh sách tên các thuộc tính.

### Nguyên tắc

- Không chỉnh sửa dữ liệu gốc.
- Chưa thực hiện Data Cleaning.
- Chưa loại bỏ bất kỳ thuộc tính nào.
- Chưa thực hiện Model Training.

### Kết quả thực tế

### Kết quả thực tế

Chương trình src/data_understanding.py đã đọc thành công dữ liệu từ file data/raw/cars.csv.

| Chỉ số | Kết quả |
|---|---|
| Số lượng bản ghi | 8.128 |
| Số lượng thuộc tính | 13 |
| Kích thước DataFrame | (8128, 13) |
| Tổng số ô dữ liệu | 105.664 |
| Số bản ghi hiển thị mẫu | 5 |
| Trạng thái đọc dữ liệu | Thành công |

Danh sách thuộc tính đã xác nhận:

- name
- year
- selling_price
- km_driven
- fuel
- seller_type
- transmission
- owner
- mileage
- engine
- max_power
- torque
- seats

### Nhận xét

- Cấu trúc dữ liệu thực tế phù hợp với thông tin dự kiến tại bước 2.1.
- Dữ liệu đã được đọc thành công dưới dạng Pandas DataFrame.
- Dữ liệu gốc chưa bị thay đổi.
- Chưa kiểm tra chất lượng, kiểu dữ liệu, giá trị thiếu và bản ghi trùng lặp.

### Kết luận

Hoàn thành bước Data Loading. Dataset đã sẵn sàng cho các bước tìm hiểu và đánh giá dữ liệu tiếp theo.


## 2.3. Data Dictionary – Từ điển dữ liệu

### Mục đích

Xác định ý nghĩa nghiệp vụ, đơn vị đo, loại dữ liệu và vai trò của từng thuộc tính trong dataset.

Data Dictionary giúp thống nhất cách hiểu dữ liệu giữa các thành viên và hỗ trợ quá trình phân tích, tiền xử lý, huấn luyện mô hình và xây dựng ứng dụng.

### Danh sách thuộc tính

| STT | Thuộc tính | Ý nghĩa | Loại dữ liệu nghiệp vụ | Đơn vị | Vai trò |
|---|---|---|---|---|---|
| 1 | name | Tên, hãng và dòng xe | Text | Không có | Candidate Feature |
| 2 | year | Năm sản xuất | Numerical | Năm | Candidate Feature |
| 3 | selling_price | Giá bán được ghi nhận | Numerical | INR | Target |
| 4 | km_driven | Tổng quãng đường đã đi | Numerical | km | Candidate Feature |
| 5 | fuel | Loại nhiên liệu | Categorical | Không có | Candidate Feature |
| 6 | seller_type | Loại người bán | Categorical | Không có | Candidate Feature |
| 7 | transmission | Loại hộp số | Categorical | Không có | Candidate Feature |
| 8 | owner | Lịch sử chủ sở hữu | Categorical | Không có | Candidate Feature |
| 9 | mileage | Hiệu suất nhiên liệu | Numerical có đơn vị | km/l hoặc km/kg | Candidate Feature |
| 10 | engine | Dung tích động cơ | Numerical có đơn vị | cc | Candidate Feature |
| 11 | max_power | Công suất tối đa | Numerical có đơn vị | bhp | Candidate Feature |
| 12 | torque | Mô-men xoắn động cơ | Mixed | N·m hoặc kgf·m, có thể kèm rpm | Candidate Feature |
| 13 | seats | Số chỗ ngồi | Numerical | Ghế | Candidate Feature |

### Xác định bài toán Machine Learning

- Loại bài toán: Supervised Learning – Regression.
- Tổng số thuộc tính: 13.
- Số lượng Candidate Features: 12.
- Số lượng Target: 1.
- Target Column: selling_price.

### Nguyên tắc sử dụng thuộc tính

- Không sử dụng selling_price làm Feature đầu vào.
- Feature phải có khả năng cung cấp tại thời điểm dự đoán.
- Không mặc định sử dụng toàn bộ Candidate Features.
- Danh sách Features chính thức sẽ được xác định sau quá trình phân tích và tiền xử lý dữ liệu.
- Cần đảm bảo tính nhất quán về đơn vị đo.

### Lưu ý

Loại dữ liệu trong Data Dictionary là loại dữ liệu theo ý nghĩa nghiệp vụ, không nhất thiết giống kiểu dữ liệu mà Pandas nhận diện khi đọc file CSV.

Ý nghĩa và đơn vị của các thuộc tính được xác định sơ bộ dựa trên tên cột và thông tin hiện có. Cần kiểm chứng các giá trị và cách biểu diễn thực tế trong những bước tiếp theo.

### Kết luận

Đã xác định sơ bộ ý nghĩa nghiệp vụ của 13 thuộc tính, gồm 12 Candidate Features và 1 Target.

Chưa thực hiện Feature Selection, Feature Engineering hoặc Data Preprocessing.

## 2.4. Data Types – Kiểm tra kiểu dữ liệu

### Mục đích

Xác định kiểu dữ liệu kỹ thuật của từng thuộc tính sau khi đọc dataset bằng Pandas.

Đối chiếu kiểu dữ liệu kỹ thuật với kiểu dữ liệu nghiệp vụ đã xác định trong Data Dictionary, từ đó phát hiện những thuộc tính có thể cần chuyển đổi trong giai đoạn Data Preprocessing.

### Phân loại

- Business Data Type: Kiểu dữ liệu theo ý nghĩa nghiệp vụ.
- Technical Data Type: Kiểu dữ liệu được sử dụng để biểu diễn và xử lý thông tin trong chương trình.

Hai loại kiểu dữ liệu này không nhất thiết giống nhau.

Ví dụ, dung tích động cơ là dữ liệu số theo ý nghĩa nghiệp vụ nhưng có thể được lưu dưới dạng chuỗi do chứa đơn vị đo.

### Input

- Pandas DataFrame được đọc từ data/raw/cars.csv.

### Implementation

- File thực thi: src/data_understanding.py.
- Sử dụng df.dtypes để kiểm tra kiểu dữ liệu của từng thuộc tính.

### Output

- Danh sách kiểu dữ liệu kỹ thuật của 13 thuộc tính.
- Cơ sở xác định các thuộc tính cần chuyển đổi kiểu dữ liệu.

### Nguyên tắc

- Chỉ kiểm tra và ghi nhận kiểu dữ liệu.
- Không thay đổi kiểu dữ liệu ở giai đoạn này.
- Không chỉnh sửa dữ liệu gốc.
- Các quyết định chuyển đổi sẽ được thực hiện trong Data Preprocessing.

### Kết quả thực tế

Chờ cập nhật sau khi thực thi chương trình.