# Pipeline – Quy trình xử lý thống nhất

Dự án dự đoán giá ô tô cũ đi qua chín bước dưới đây. Đọc các tài liệu theo thứ tự **01 → 09**. Kết quả của mỗi bước là cơ sở để thực hiện bước tiếp theo.

[00. Kiến trúc hệ thống](00_system_architecture.md) mô tả các thành phần hiện có, luồng Training và Inference, cùng phạm vi dự kiến của Phase 8.

| Bước | Tài liệu | Nội dung chính | Tiến độ |
|---|---|---|---|
| 01 | [Business Understanding](01_business_understanding.md) | Xác định bài toán, mục tiêu và phạm vi dự đoán giá xe cũ. | Đã có tài liệu |
| 02 | [Data Understanding](02_data_understanding.md) | Xác định nguồn, lập từ điển dữ liệu và kiểm tra chất lượng CSV. | Đã hoàn thành |
| 03 | [Exploratory Data Analysis](03_eda.md) | Chia Train/Test theo nhóm, lưu lần chia và phân tích trên Train. | Đã hoàn thành |
| 04 | [Data Preprocessing](04_data_preprocessing.md) | Làm sạch, chọn thuộc tính và xây dựng pipeline tiền xử lý chỉ fit trên Train. | Đã hoàn thành |
| 05 | [Model Training](05_model_training.md) | Xây dựng baseline và so sánh ba mô hình bằng kiểm định chéo theo nhóm trên Train. | Đã hoàn thành |
| 06 | [Model Evaluation](06_model_evaluation.md) | Đánh giá Random Forest đã chốt trên Test và phân tích sai số. | Đã hoàn thành |
| 07 | [Model Persistence](07_model_persistence.md) | Lưu mô hình cùng pipeline và xác minh dự đoán sau khi tải. | Đã hoàn thành |
| 08 | [Web Application](08_web_application.md) | Xây dựng giao diện nhập thông tin xe và nhận giá dự đoán. | Dự kiến |
| 09 | [Testing](09_testing.md) | Tổng hợp kiểm thử pipeline, dự đoán và ứng dụng. | Dự kiến |

[Ghi chú Streamlit](streamlit.md) là tài liệu tham khảo cho bước 08.
