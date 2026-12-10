# 03. Exploratory Data Analysis (EDA)

## Mục đích

Hiểu phân phối giá bán, so sánh giá giữa các nhóm và xem quan hệ tuyến tính với các thuộc tính số. Kết quả dùng để định hướng tiền xử lý. Tập Test được giữ riêng cho đánh giá cuối.

## Input

- CSV gốc `data/raw/cars.csv` và [báo cáo Phase 2](02_data_understanding.md#26-data-understanding-report).
- Target `selling_price` và 12 thuộc tính đầu vào thô để lập nhóm.
- Python từ `.venv` với pandas, NumPy, Matplotlib, Seaborn và ipykernel.

## Phương pháp

1. Đọc CSV độc lập. Nhóm theo toàn bộ 12 cột đầu vào, giữ cả các nhóm có ô thiếu. Các dòng có đầu vào giống hệt nhau ở cùng một nhóm dù giá bán khác nhau.
2. Dùng `random_state=42` với NumPy để chọn 20% số nhóm cho Test, làm tròn lên theo số nhóm. Phần nhóm còn lại thuộc Train. Tỷ lệ theo dòng phụ thuộc kích thước của từng nhóm.
3. Lưu chỉ mục dòng bắt đầu từ 0, SHA-256 của CSV, danh sách cột lập nhóm, seed và tỷ lệ mục tiêu. Khi chạy lại, nạp lần chia đã lưu, kiểm tra nguồn, độ phủ chỉ mục và xác nhận giao giữa các nhóm Train/Test bằng rỗng.
4. Chỉ dùng Train để tính thống kê, trung vị, tương quan Pearson và vẽ biểu đồ. Giá trong biểu đồ hiển thị theo triệu INR, còn thống kê được ghi theo INR.

## Implementation

Mở [02_eda.ipynb](../notebooks/02_eda.ipynb), chọn kernel `.venv` và chạy toàn bộ. Notebook dùng `groupby(..., dropna=False).ngroup()` để tạo nhóm, `np.random.default_rng()` để chia theo nhóm, `describe()` cho thống kê và `corr(method="pearson")` cho Heatmap. Các biểu đồ dùng pandas, Matplotlib và Seaborn.

## Output

- [Tệp lần chia](../data/splits/train_test_split.json) để tái sử dụng cùng CSV.
- Thống kê mô tả của `selling_price`, `year`, `km_driven` và `seats`.
- Bảy biểu đồ, mỗi biểu đồ có câu hỏi phân tích và nhận xét trong notebook.

## Kết quả

| Tập | Số dòng | Tỷ lệ dòng | Số nhóm |
|---|---:|---:|---:|
| Train | 6.519 | 80,20% | 5.359 |
| Test | 1.609 | 19,80% | 1.340 |

Có **0 nhóm giao nhau**. Cả 8.128 dòng đều thuộc đúng một tập.

| Biểu đồ | Kết quả trên Train |
|---|---|
| Histogram giá bán | Lệch phải. Trung vị 450.000 INR, trung bình 637.825,84 INR và giá cao nhất 10.000.000 INR. |
| Boxplot giá bán | Q1 là 260.000 INR và Q3 là 675.000 INR. Có 483 dòng vượt ngưỡng trên 1.297.500 INR theo quy tắc 1,5 IQR. |
| Scatter năm sản xuất và giá | Xe đời mới hơn có xu hướng giá cao hơn. Pearson r = +0,404. |
| Scatter quãng đường và giá | Xu hướng tuyến tính âm nhẹ, r = −0,211. Giá trị quãng đường tối đa 2.360.457 km kéo dài trục ngang. |
| Bar giá trung vị theo nhiên liệu | Diesel 550.000, Petrol 350.000, CNG 330.000 và LPG 175.000 INR. CNG có 49 dòng và LPG có 27 dòng. |
| Bar giá trung vị theo hộp số | Số tự động 1.000.000 INR (863 dòng), số sàn 400.000 INR (5.656 dòng). |
| Correlation Heatmap | Trong ba feature số được chọn, `year` có tương quan tuyến tính với giá lớn nhất theo trị tuyệt đối. `seats` gần 0 (r = +0,033). |

Đã chạy bằng `nbclient` với kernel `.venv` mới từ thư mục `notebooks/` để tạo lần chia, rồi chạy từ gốc dự án để kiểm tra tái sử dụng. Cả hai lần chạy **11/11 cell code** và tạo **7 biểu đồ**. SHA-256 của CSV giữ nguyên và lần chạy thứ hai giữ nguyên tệp chia.

## Nhận xét

Giá lệch phải và các xe cùng năm sản xuất vẫn có mức giá khác nhau đáng kể. Chênh lệch trung vị theo hộp số hoặc nhiên liệu mô tả các nhóm quan sát. Nhóm nhỏ và sự khác biệt về đời xe hoặc dòng xe có thể ảnh hưởng đến cách diễn giải.

## Hạn chế và đề xuất tiền xử lý

- Nhóm dựa trên đầu vào giống hệt nhau nên chưa bao quát mọi dòng gần trùng hoặc cùng xe. Phase 2 từng kiểm tra chất lượng trên toàn bộ CSV. Thống kê và biểu đồ của Phase 3 chỉ dùng Train.
- Các giá nằm ngoài râu Boxplot và quãng đường rất cao cần được đối chiếu trước khi quyết định xử lý. Tương quan Pearson chỉ mô tả quan hệ tuyến tính trên các cặp có đủ dữ liệu. Các cột số đo dạng chuỗi chưa tham gia ma trận.
- Khi được triển khai tiền xử lý, xem xét xử lý giá trị thiếu, tách số khỏi đơn vị và bảo toàn thông tin đơn vị. Khớp các phép biến đổi học tham số trên Train của từng lần chia và giữ nhóm khi tạo Validation hoặc kiểm định chéo. Chỉ dùng Test cho đánh giá cuối sau khi chốt pipeline.

Phase 3 dừng ở EDA. Dữ liệu gốc được giữ nguyên. Công việc làm sạch và huấn luyện chưa bắt đầu.
