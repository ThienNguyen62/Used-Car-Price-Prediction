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

- Notebook: [01_data_understanding.ipynb](../notebooks/01_data_understanding.ipynb).
- Chọn kernel Python từ `.venv`, khởi động lại kernel và dùng **Run All**. Xem [README](../README.md) để thiết lập môi trường.
- Bốn phần đầu lần lượt đọc CSV, xem 5 bản ghi đầu, kiểm tra kích thước và liệt kê tên cột.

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

Kết quả đọc tệp `data/raw/cars.csv` được đối chiếu với đầu ra của notebook.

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
- Kiểu dữ liệu và giá trị thiếu được ghi lần lượt ở mục 2.4 và 2.5.1.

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

- Cell **Data Types** trong notebook sử dụng `df.dtypes` để kiểm tra kiểu dữ liệu của từng thuộc tính.

### Output

- Danh sách kiểu dữ liệu kỹ thuật của 13 thuộc tính.
- Cơ sở xác định các thuộc tính cần chuyển đổi kiểu dữ liệu.

### Nguyên tắc

- Chỉ kiểm tra và ghi nhận kiểu dữ liệu.
- Không thay đổi kiểu dữ liệu ở giai đoạn này.
- Không chỉnh sửa dữ liệu gốc.
- Các quyết định chuyển đổi sẽ được thực hiện trong Data Preprocessing.

### Kết quả thực tế

Với pandas 3.1.2, các cột có kiểu dữ liệu sau.

| Kiểu dữ liệu | Cột |
|---|---|
| `int64` | `year`, `selling_price`, `km_driven` |
| `float64` | `seats` |
| `str` | `name`, `fuel`, `seller_type`, `transmission`, `owner`, `mileage`, `engine`, `max_power`, `torque` |

## 2.5. Data Quality – Kiểm tra chất lượng dữ liệu

### 2.5.1. Missing Values – Giá trị thiếu

Cell **Missing Values** dùng `df.isna().sum()` để đếm số giá trị thiếu theo từng cột. Tỷ lệ thiếu bằng số giá trị thiếu chia cho số bản ghi, nhân 100 và làm tròn đến hai chữ số thập phân.

Bảng kết quả bao gồm cả các cột có 0 giá trị thiếu. Phép kiểm tra chỉ thống kê những giá trị được pandas nhận diện là thiếu khi đọc CSV. Việc điền giá trị thiếu hoặc loại bỏ dữ liệu thuộc giai đoạn tiền xử lý.

| Cột có giá trị thiếu | Số ô thiếu | Tỷ lệ trên 8.128 dòng |
|---|---:|---:|
| `mileage` | 221 | 2,72% |
| `engine` | 221 | 2,72% |
| `max_power` | 215 | 2,65% |
| `torque` | 222 | 2,73% |
| `seats` | 221 | 2,72% |

Tổng cộng có 1.100 ô thiếu trên 5 cột. Tám cột còn lại có số ô thiếu bằng 0, bao gồm cột mục tiêu `selling_price`.

### 2.5.2. Duplicate Data – Bản ghi trùng lặp

Cell **Duplicate Data** dùng `df.duplicated(keep="first")` để so sánh toàn bộ 13 cột. Nếu một nhóm có nhiều dòng giống hệt nhau, phép đếm ghi nhận các dòng xuất hiện sau dòng đầu tiên. Tỷ lệ trùng được tính trên tổng số dòng.

| Chỉ số | Kết quả |
|---|---:|
| Tổng số dòng | 8.128 |
| Số dòng trùng sau lần xuất hiện đầu tiên | 1.202 |
| Tỷ lệ dòng trùng | 14,79% |
| Số dòng phân biệt theo toàn bộ 13 cột | 6.926 |

Notebook hiển thị đầy đủ 13 cột của 5 dòng trùng đầu tiên tại các chỉ mục 291, 296, 370, 371 và 372. Kết quả cho thấy khoảng một trong bảy dòng lặp lại toàn bộ giá trị của một dòng trước đó. Dữ liệu hiện có chưa đủ để xác định các dòng trùng tương ứng với cùng một xe hay cùng một giao dịch. Phép kiểm tra giữ nguyên DataFrame và tệp CSV gốc.

### 2.5.3. Data Validity – Tính hợp lệ của dữ liệu

#### Mục đích và đầu vào

Đối chiếu 13 thuộc tính của DataFrame đọc từ `data/raw/cars.csv` với từ điển dữ liệu ở mục 2.3. Phép kiểm tra tìm các ô thiếu, các vi phạm rõ ràng và các giá trị cần xác minh thêm.

#### Quy tắc theo thuộc tính

| Thuộc tính | Quy tắc kiểm tra |
|---|---|
| `name` | Tên xe cần có nội dung sau khi bỏ khoảng trắng hai đầu trên bản kiểm tra tạm thời. |
| `year` | Số nguyên có bốn chữ số, theo cách biểu diễn năm. |
| `selling_price` | Giá bán phải là số hữu hạn dương. |
| `km_driven` | Quãng đường phải là số hữu hạn không âm. |
| `fuel` | Nhãn tham chiếu gồm Diesel, Petrol, CNG và LPG. |
| `seller_type` | Nhãn tham chiếu gồm Individual, Dealer và Trustmark Dealer. |
| `transmission` | Nhãn tham chiếu gồm Manual và Automatic. |
| `owner` | Nhãn tham chiếu gồm First Owner, Second Owner, Third Owner, Fourth & Above Owner và Test Drive Car. |
| `mileage` | Kiểm tra số kèm `kmpl`, `km/l` hoặc `km/kg`. Số âm không hợp lệ. Giá trị 0 cần xác minh. |
| `engine` | Kiểm tra số dương kèm `cc`. |
| `max_power` | Kiểm tra số dương kèm `bhp`. |
| `torque` | Kiểm tra số dương với dạng N·m hoặc kgf·m, gồm cách viết `Nm` hoặc `kgm` trong CSV. Mẫu hỗ trợ một số cách ghi RPM đơn, khoảng RPM hoặc đơn vị đặt trong ngoặc. |
| `seats` | Số chỗ ngồi phải là số nguyên dương. |

#### Phương pháp và code

Cell **Data Validity** trong [notebook](../notebooks/01_data_understanding.ipynb) dùng `isna()` và `str.strip()` để đánh dấu giá trị thiếu trước. `pd.to_numeric()` kiểm tra các cột số, `str.lower().isin()` so sánh nhãn và `str.fullmatch()` nhận diện cấu trúc số kèm đơn vị. Phép kiểm tra chỉ dùng các Series và mặt nạ tạm thời.

Mỗi ô nhận tối đa một trạng thái cần báo cáo. **Thiếu** gồm NA và chuỗi rỗng hoặc chỉ có khoảng trắng. **Không hợp lệ** gồm vi phạm miền số rõ ràng hoặc chuỗi số đo không có chữ số. **Nghi ngờ** gồm nhãn ngoài danh sách tham chiếu, định dạng hoặc đơn vị chưa nhận diện và `mileage` bằng 0.

#### Đầu ra và kết quả

Notebook xuất số ô và tỷ lệ trên 8.128 dòng cho từng cột và trạng thái, số dòng bị đánh dấu theo từng trạng thái, cùng tối đa ba ô mẫu cho mỗi cặp cột và trạng thái. Mẫu có chỉ mục dòng, giá trị và lý do.

| Cột | Thiếu | Không hợp lệ | Nghi ngờ |
|---|---:|---:|---:|
| `mileage` | 221 (2,72%) | 0 | 17 (0,21%) |
| `engine` | 221 (2,72%) | 0 | 0 |
| `max_power` | 215 (2,65%) | 1 (0,01%) | 6 (0,07%) |
| `torque` | 222 (2,73%) | 0 | 35 (0,43%) |
| `seats` | 221 (2,72%) | 0 | 0 |

Tám cột còn lại có 0 ô bị đánh dấu. Có 1.100 ô thiếu trên 222 dòng, 1 ô không hợp lệ trên 1 dòng và 58 ô nghi ngờ trên 55 dòng. Một dòng có thể xuất hiện ở nhiều trạng thái qua các cột khác nhau. Toàn bộ notebook đã chạy bằng kernel `.venv`. DataFrame được đối chiếu với CSV đọc lại và SHA-256 của CSV giữ nguyên.

#### Nhận xét và hạn chế

- Tại chỉ mục 4933, `max_power` chứa `' bhp'`, có đơn vị nhưng thiếu phần số. Các giá trị như `'0'` ở cột này cần xác minh vì thiếu đơn vị.
- `mileage` có mẫu `'0.0 kmpl'`. Trong `torque`, `'250@ 1250-5000rpm'` thiếu đơn vị mô-men xoắn, còn `'380Nm(38.7kgm)@ 2500rpm'` dùng hai đơn vị và nằm ngoài mẫu đang hỗ trợ.
- Danh sách nhãn lấy từ dữ liệu quan sát, nên chỉ là mốc so sánh. Mẫu số đo kiểm tra khả năng nhận diện định dạng, không xác nhận độ chính xác vật lý hay quy đổi đơn vị. Kiểm tra năm chỉ xác nhận định dạng bốn chữ số. Dữ liệu hiện có chưa cung cấp căn cứ để đặt trần nghiệp vụ cho giá, quãng đường hay số ghế.

### 2.5.4. Data Consistency – Tính nhất quán của dữ liệu

#### Mục đích

Phát hiện khác biệt trong cách ghi dữ liệu và rà soát mối liên hệ quan sát được giữa nhiên liệu và đơn vị hiệu suất nhiên liệu.

#### Input

DataFrame gồm 8.128 dòng từ `data/raw/cars.csv`, từ điển dữ liệu ở mục 2.3 và các mẫu nhận diện ở mục 2.5.3. Các cột kiểm tra gồm `name`, bốn cột phân loại và bốn cột số đo.

#### Phương pháp

- Kiểm tra khoảng trắng ở đầu, cuối, chuỗi khoảng trắng lặp và ký tự trắng khác dấu cách ở bên trong.
- Với `fuel`, `seller_type`, `transmission` và `owner`, so sánh nhãn sau khi gộp khoảng trắng và bỏ phân biệt hoa/thường. Ghi nhận cách viết ít gặp hơn trong cùng nhóm nhãn và nhãn ngoài danh sách đã quan sát.
- Với `mileage`, `engine`, `max_power` và `torque`, thống kê cách viết đơn vị gốc, nhận diện biến thể hoa/thường và áp dụng mẫu cho toàn bộ chuỗi để kiểm tra bố cục. Việc tìm thấy ký hiệu đơn vị và việc nhận diện toàn bộ chuỗi là hai phép kiểm tra riêng.
- Lập bảng chéo `fuel`–`mileage`, dùng `km/l` làm nhãn nhóm cho `kmpl`. Trong mỗi nhóm nhiên liệu, cặp có tần suất thấp hơn cặp phổ biến nhất được đưa vào diện rà soát. Các dòng thiếu hoặc chưa nhận diện được đơn vị được báo riêng trong bảng chéo.

#### Implementation

Cell **Data Consistency** trong [notebook](../notebooks/01_data_understanding.ipynb) dùng `str.strip()`, `str.casefold()`, `str.extractall()`, `str.fullmatch()`, `value_counts()` và `pd.crosstab()`. Chỉ mục và giá trị mẫu lấy từ dữ liệu ban đầu. Nhãn nhóm tạm thời phục vụ đối chiếu.

#### Output

Bảng tổng hợp có số dòng bị đánh dấu, mẫu số đủ điều kiện và tỷ lệ cho từng phép kiểm tra. Mẫu số là số giá trị có nội dung, số dòng nhận diện được đơn vị đối với phép kiểm tra hoa/thường của đơn vị, hoặc số cặp đủ dữ liệu đối với phép đối chiếu nhiên liệu. Notebook hiển thị tối đa 3 mẫu mỗi phép kiểm tra có phát hiện, số lần xuất hiện theo cách viết đơn vị, 5 bố cục thường gặp nhất theo cột và bảng chéo nhiên liệu. Một dòng có thể được đánh dấu ở nhiều phép kiểm tra.

#### Kết quả thực tế

| Cột | Phát hiện | Số dòng trên số đủ điều kiện | Tỷ lệ |
|---|---|---:|---:|
| `name` | Khoảng trắng bên trong | 1 / 8.128 | 0,01% |
| `max_power` | Khoảng trắng đầu hoặc cuối | 1 / 7.913 | 0,01% |
| `max_power` | Chưa nhận diện được đơn vị | 6 / 7.913 | 0,08% |
| `max_power` | Bố cục ngoài mẫu hỗ trợ | 7 / 7.913 | 0,09% |
| `torque` | Khoảng trắng đầu hoặc cuối | 17 / 7.906 | 0,22% |
| `torque` | Khoảng trắng bên trong | 14 / 7.906 | 0,18% |
| `torque` | Cách viết hoa/thường ít gặp của đơn vị | 270 / 7.894 | 3,42% |
| `torque` | Chưa nhận diện được đơn vị | 12 / 7.906 | 0,15% |
| `torque` | Bố cục ngoài mẫu hỗ trợ | 35 / 7.906 | 0,44% |

Cả bốn cột phân loại không có nhãn ngoài danh sách tham chiếu hay biến thể hoa/thường ít gặp. `mileage` và `engine` không có bố cục ngoài mẫu hoặc đơn vị chưa nhận diện trong các ô có nội dung. Toàn bộ 9 cell code chạy thành công với kernel `.venv`.

| Nhiên liệu | km/l | km/kg | Thiếu `mileage` |
|---|---:|---:|---:|
| CNG | 0 | 53 | 4 |
| Diesel | 4.299 | 0 | 103 |
| LPG | 0 | 35 | 3 |
| Petrol | 3.520 | 0 | 111 |

Có 0/7.907 cặp lệch mẫu phổ biến quan sát theo nhiên liệu và 221 dòng thiếu `mileage`.

#### Nhận xét

- `torque` có nhiều cách ghi, chẳng hạn `'113.75nm@ 4000rpm'`, `'135 Nm at 2500  rpm '` và `'380Nm(38.7kgm)@ 2500rpm'`. Một dòng có thể chứa cả hai ký hiệu đơn vị.
- Sáu giá trị `'0'` ở `max_power` thiếu ký hiệu đơn vị. Giá trị `' bhp'` có ký hiệu nhưng thiếu phần số, nên nằm trong nhóm bố cục ngoài mẫu.

#### Hạn chế

Danh sách nhãn, cách viết phổ biến và các cặp nhiên liệu–đơn vị được xây dựng từ CSV hiện tại. Chúng chỉ phản ánh mẫu quan sát. Mẫu nhận diện có thể bỏ sót cách ghi hợp lệ và không xác minh hoặc quy đổi số đo. Phép kiểm tra giữ nguyên DataFrame và tệp CSV, được xác nhận bằng đối chiếu DataFrame và SHA-256.

## 2.6. Data Understanding Report

### Nguồn, đầu vào và quy trình

Theo nguồn ghi ở mục 2.1, dự án chọn tệp `Car details v3.csv` thuộc bộ *Vehicle Dataset from CarDekho* do Nehal Birla và cộng tác viên công bố trên Kaggle. Đầu vào của notebook là bản CSV lưu tại `data/raw/cars.csv`. [Nguồn dữ liệu](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

Quy trình Phase 2 đi từ chọn nguồn (2.1), đọc CSV và xem mẫu (2.2), xây dựng từ điển dữ liệu (2.3), đối chiếu kiểu kỹ thuật (2.4) đến kiểm tra thiếu, trùng, tính hợp lệ và tính nhất quán (2.5.1–2.5.4). Đầu ra gồm từ điển dữ liệu ở mục 2.3, mẫu và bảng kiểm tra trong notebook, cùng báo cáo tổng hợp này.

### Cấu trúc và vai trò thuộc tính

Kết quả đọc thực tế là **8.128 dòng × 13 cột**, tương ứng 105.664 ô. Notebook hiển thị 5 dòng đầu và xác nhận tên cột. Dự án xác định đây là bài toán hồi quy có giám sát với một target là `selling_price`. Từ điển dữ liệu hiện ghi đơn vị của target là INR.

| Vai trò | Thuộc tính | Kiểu pandas 3.1.2 |
|---|---|---|
| Target | `selling_price` | `int64` |
| Feature ứng viên dạng số | `year`, `km_driven` | `int64` |
| Feature ứng viên dạng số | `seats` | `float64` |
| Feature ứng viên dạng văn bản hoặc phân loại | `name`, `fuel`, `seller_type`, `transmission`, `owner` | `str` |
| Feature ứng viên chứa số đo hoặc thông tin hỗn hợp | `mileage`, `engine`, `max_power`, `torque` | `str` |

Mười hai feature vẫn là ứng viên. Khi chọn đầu vào cho mô hình, cần xác nhận thông tin có sẵn tại thời điểm dự đoán và tách `selling_price` làm biến mục tiêu.

### Chất lượng dữ liệu đã quan sát

| Kiểm tra | Kết quả thực tế |
|---|---|
| Giá trị thiếu | 1.100 ô trên 222 dòng. Thiếu ở `mileage` (221), `engine` (221), `max_power` (215), `torque` (222) và `seats` (221). `selling_price` có 0 ô thiếu. |
| Trùng lặp | 1.202 dòng lặp lại sau lần xuất hiện đầu tiên (14,79%) khi so sánh cả 13 cột. Có 6.926 dòng phân biệt theo phép so sánh này. |
| Tính hợp lệ | 1 ô không hợp lệ theo quy tắc kiểm tra, là `' bhp'` ở `max_power` tại chỉ mục 4933. Có 58 ô nghi ngờ trên 55 dòng, gồm `mileage` (17), `max_power` (6) và `torque` (35). |
| Nhãn và khoảng trắng | Bốn cột phân loại có 0 nhãn ngoài danh sách quan sát và 0 biến thể hoa/thường ít gặp. Có khoảng trắng bất thường ở `name`, `max_power` và `torque`. |
| Đơn vị và bố cục số đo | `torque` có 270/7.894 dòng dùng biến thể hoa/thường ít gặp và 35/7.906 dòng ngoài bố cục hỗ trợ. `max_power` có 7/7.913 dòng ngoài bố cục hỗ trợ, gồm 6 dòng chưa nhận diện đơn vị. `mileage` và `engine` có 0 giá trị có nội dung nằm ngoài mẫu hỗ trợ. |
| Đối chiếu nhiên liệu và hiệu suất | Trong 7.907 cặp đủ dữ liệu, Diesel và Petrol đi với `km/l`, còn CNG và LPG đi với `km/kg`. Có 0 cặp lệch khỏi mẫu quan sát và 221 dòng thiếu `mileage`. |

Các phép kiểm tra dùng mẫu số riêng và có thể đánh dấu cùng một dòng. Ví dụ, giá trị `' bhp'` vừa thiếu phần số vừa có khoảng trắng đầu, nên xuất hiện ở cả kiểm tra tính hợp lệ và tính nhất quán.

### Giả định và hạn chế

- Nguồn công bố và đơn vị nghiệp vụ được ghi theo thông tin hiện có. Chưa xác minh đầy đủ thời điểm, phương pháp thu thập, cách lấy mẫu và việc `selling_price` là giá niêm yết hay giá giao dịch. Khả năng áp dụng kết quả cho thị trường Việt Nam cũng chưa được xác minh.
- Hai dòng trùng trên 13 cột có thể là cùng một xe, cùng một giao dịch hoặc các quan sát khác nhau có cùng giá trị. CSV hiện thiếu định danh đủ để phân biệt các trường hợp đó.
- Danh sách nhãn, mẫu đơn vị và các cặp nhiên liệu được rút ra từ dữ liệu quan sát. Kết quả nhận diện định dạng chỉ xác nhận chuỗi khớp mẫu, còn ý nghĩa vật lý và các cách ghi ngoài mẫu cần đối chiếu thêm.

### Hướng xử lý dự kiến

1. Xác minh ý nghĩa của giá bán và rà soát các nhóm trùng trước khi quyết định giữ, gộp hay loại dòng. Nếu giữ các bản ghi tương đương, xem xét cách chia dữ liệu để tránh đưa cùng một nhóm vào cả tập huấn luyện và tập đánh giá.
2. Kiểm tra lại các mẫu nghi ngờ, nhất là `mileage` bằng 0, `max_power` thiếu số hoặc đơn vị và các chuỗi `torque` có hai đơn vị. Khi xây dựng bước chuyển đổi, giữ thông tin đơn vị đi kèm số đo và xác minh căn cứ trước khi quy đổi.
3. Đánh giá cách xử lý giá trị thiếu và chọn feature khi thực hiện các bước được duyệt tiếp theo. Các phép biến đổi cần học tham số phải được khớp trên tập huấn luyện.

### Kiến thức và khả năng tái lập

Phase 2 thực hành phân biệt ý nghĩa nghiệp vụ với kiểu lưu trữ, feature ứng viên với target, và giá trị thiếu với giá trị không hợp lệ hoặc nghi ngờ. Việc ghi rõ mẫu số, tiêu chí trùng và giới hạn của phép nhận diện giúp người khác đọc lại và kiểm chứng kết quả trước khi quyết định xử lý.

Đã dùng `nbclient` 0.11.0 chạy notebook từ đầu với hai kernel mới của `.venv`, một lần từ thư mục gốc và một lần từ `notebooks/`. Cả hai lần đều chạy 9/9 cell code, cho đầu ra văn bản trùng với bản đã lưu và vượt qua đối chiếu các số liệu chính. Môi trường kiểm tra dùng Python 3.14.7, pandas 3.1.2 và ipykernel 7.4.0. SHA-256 xác nhận notebook và CSV giữ nguyên. Phase 2 hoàn thành ở bước báo cáo. Làm sạch dữ liệu và EDA chưa được triển khai.
