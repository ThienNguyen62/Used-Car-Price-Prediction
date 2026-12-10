# 01. Business Understanding

## 1. Giới thiệu dự án

- Tên dự án: Used Car Price Prediction.
- Lĩnh vực: Machine Learning.
- Loại bài toán: Regression.
- Phương pháp học: Supervised Learning.
- Hình thức sản phẩm: Web Application.

Dự án xây dựng hệ thống dự đoán giá bán ô tô đã qua sử dụng dựa trên dữ liệu lịch sử và các đặc điểm của phương tiện.

## 2. Bối cảnh nghiệp vụ

Giá bán ô tô cũ phụ thuộc vào nhiều yếu tố như hãng xe, năm sản xuất, số kilomet đã đi, loại nhiên liệu, hộp số và tình trạng phương tiện.

Người mua và người bán có thể gặp khó khăn khi xác định mức giá phù hợp do thiếu thông tin hoặc kinh nghiệm định giá.

Hệ thống sử dụng Machine Learning để học mối quan hệ giữa các đặc điểm của phương tiện và giá bán được ghi nhận trong dữ liệu lịch sử, từ đó đưa ra mức giá tham khảo cho phương tiện mới.

## 3. Mục tiêu dự án

### 3.1. Mục tiêu nghiệp vụ

- Hỗ trợ người dùng tham khảo giá bán ô tô cũ.
- Giảm công sức tra cứu và so sánh giá thủ công.
- Cung cấp giao diện dự đoán đơn giản, dễ sử dụng.

### 3.2. Mục tiêu kỹ thuật

- Xây dựng quy trình Machine Learning End-to-End.
- Thu thập và phân tích dữ liệu.
- Tiền xử lý dữ liệu.
- Xây dựng baseline.
- Huấn luyện và so sánh các mô hình.
- Đánh giá khả năng tổng quát hóa.
- Lưu trữ và tái sử dụng mô hình.
- Tích hợp mô hình vào ứng dụng web.
- Kiểm thử và tài liệu hóa hệ thống.

## 4. Đối tượng sử dụng

| Đối tượng | Nhu cầu |
|---|---|
| Người bán xe | Tham khảo mức giá bán phù hợp |
| Người mua xe | Tham khảo giá trị của phương tiện |
| Người học ML | Nghiên cứu quy trình xây dựng hệ thống ML |

## 5. Xác định bài toán Machine Learning

Bài toán thuộc nhóm Supervised Learning vì dữ liệu huấn luyện chứa giá bán đã được ghi nhận.

Bài toán thuộc dạng Regression vì đầu ra cần dự đoán là một giá trị số.

### 5.1. Input

Các thuộc tính dự kiến:

- Hãng hoặc tên xe.
- Năm sản xuất.
- Số kilomet đã đi.
- Loại nhiên liệu.
- Loại hộp số.
- Số đời chủ sở hữu.
- Các thông số kỹ thuật khác nếu phù hợp.

Danh sách thuộc tính chính thức sẽ được xác định sau giai đoạn Data Understanding và Data Preprocessing.

### 5.2. Output

- Giá bán ô tô dự đoán.
- Đơn vị tiền tệ: INR (Indian Rupee), theo dataset dự kiến.

### 5.3. Nguồn dữ liệu

- Dataset dự kiến: Vehicle Dataset from CarDekho.
- Nền tảng cung cấp: Kaggle.
- Định dạng: CSV.
- Đường dẫn: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

## 6. Yêu cầu chức năng

| Mã | Chức năng | Mô tả |
|---|---|---|
| F01 | Tổng quan | Giới thiệu dự án và quy trình ML |
| F02 | Phân tích dữ liệu | Hiển thị thống kê và biểu đồ dữ liệu |
| F03 | Đánh giá mô hình | Hiển thị và so sánh kết quả các mô hình |
| F04 | Dự đoán giá xe | Nhập thông tin xe và nhận kết quả dự đoán |

## 7. Yêu cầu kỹ thuật

| Thành phần | Công nghệ dự kiến |
|---|---|
| Ngôn ngữ | Python |
| Xử lý dữ liệu | Pandas, NumPy |
| Trực quan hóa | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Lưu mô hình | Joblib |
| Web Application | Streamlit |
| Testing | Pytest |
| Version Control | Git, GitHub |

## 8. Chiến lược xây dựng mô hình

### 8.1. Baseline

Sử dụng DummyRegressor để tạo mốc đánh giá ban đầu.

### 8.2. Candidate Models

- Linear Regression.
- Random Forest Regressor.

### 8.3. Evaluation Metrics

- MAE: Mean Absolute Error.
- RMSE: Root Mean Squared Error.
- R²: Coefficient of Determination.

Các mô hình cần được đánh giá trên dữ liệu chưa sử dụng để huấn luyện. Tập test cuối cùng không được sử dụng để điều chỉnh hoặc lựa chọn mô hình.

## 9. Tiêu chí thành công

- Dữ liệu có nguồn gốc rõ ràng.
- Quy trình tiền xử lý có khả năng tái lập.
- Có baseline để so sánh.
- Mô hình được đánh giá khách quan.
- Mô hình lựa chọn có kết quả tốt hơn baseline.
- Pipeline có thể lưu và tải lại.
- Website có thể dự đoán trên dữ liệu mới.
- Hệ thống có kiểm thử và tài liệu hướng dẫn.

## 10. Phạm vi và giới hạn

### 10.1. Trong phạm vi

- Sử dụng dataset có sẵn.
- Phân tích và tiền xử lý dữ liệu.
- Huấn luyện mô hình hồi quy.
- Đánh giá và so sánh mô hình.
- Xây dựng ứng dụng web chạy local.
- Kiểm thử chức năng dự đoán.

### 10.2. Ngoài phạm vi

- Thu thập giá xe theo thời gian thực.
- Xây dựng hệ thống đăng nhập.
- Xây dựng cơ sở dữ liệu riêng.
- Triển khai hệ thống production.
- Tích hợp dịch vụ bên ngoài.
- Xây dựng hệ thống giao dịch mua bán xe.

### 10.3. Giới hạn nghiệp vụ

Kết quả dự đoán chỉ mang tính tham khảo và phục vụ mục đích học tập.

Mô hình phụ thuộc vào chất lượng, thời điểm thu thập và phạm vi thị trường của dataset. Không mặc định rằng mô hình có thể áp dụng trực tiếp cho thị trường ô tô Việt Nam.

## 11. Quy trình thực hiện

1. Business Understanding.
2. Data Collection & Data Understanding.
3. Exploratory Data Analysis.
4. Data Preprocessing.
5. Baseline & Model Training.
6. Model Evaluation.
7. Model Persistence.
8. Web Application.
9. Testing & Documentation.