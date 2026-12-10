# 06. Model Evaluation

## Mục đích

Đánh giá khả năng dự đoán của mô hình đã chọn trên tập Test giữ riêng. Đối chiếu kết quả với kiểm định chéo trên Train và xem các trường hợp sai nhiều sau khi đã chốt mô hình.

## Input

- `data/raw/cars.csv` và [lần chia Train/Test đã lưu](../data/splits/train_test_split.json).
- [Quy tắc tiền xử lý Phase 4](04_data_preprocessing.md) và [kết quả kiểm định chéo Phase 5](05_model_training.md#kết-quả).
- `selling_price` là target. MAE và RMSE dùng đơn vị INR theo từ điển dữ liệu hiện có.

## Phương pháp

1. Tái sử dụng các chỉ mục đã lưu và loại các dòng trùng hoàn toàn trong từng tập riêng.
2. Khởi tạo đúng pipeline Random Forest từ Phase 5. Giữ `random_state=42`, các siêu tham số mặc định còn lại và cấu hình không chuẩn hóa cột số.
3. Fit cả tiền xử lý và mô hình trên **5.533 dòng Train**, sau đó dự đoán **1.393 dòng Test** và tính MAE, RMSE, R².
4. So sánh điểm Test với trung bình và độ lệch chuẩn của 5 fold đã ghi ở Phase 5. Xem biểu đồ và năm sai số tuyệt đối lớn nhất sau khi chấm. Sai số có dấu bằng giá thực tế trừ giá dự đoán.

## Implementation

Mở [05_model_evaluation.ipynb](../notebooks/05_model_evaluation.ipynb) với kernel `.venv` và chạy toàn bộ. [src/evaluate.py](../src/evaluate.py) dùng chung hàm tạo pipeline Random Forest trong `src/train.py`. Điểm kiểm định chéo được đối chiếu từ kết quả Phase 5 đã lưu đến bốn chữ số thập phân. Có thể chạy riêng phần tính và lưu chỉ số từ thư mục gốc bằng `& .\.venv\Scripts\python.exe -m src.evaluate`.

## Output

- [reports/metrics.json](../reports/metrics.json) ghi cấu hình mô hình, số dòng, chỉ số Test, tham chiếu CV và độ chênh Test so với trung bình CV.
- Notebook lưu biểu đồ **Actual vs Predicted**, phân bố sai số và bảng năm trường hợp sai nhiều nhất kèm chỉ mục dòng gốc.

## Kết quả

| Chỉ số | CV Phase 5, trung bình ± SD | Test | Test − trung bình CV |
|---|---:|---:|---:|
| MAE (INR) | 79.544,06 ± 5.777,20 | **80.259,61** | +715,55 |
| RMSE (INR) | 167.736,41 ± 50.864,34 | **162.344,48** | −5.391,92 |
| R² | 0,8989 ± 0,0278 | **0,8872** | −0,0117 |

Notebook chạy thành công bằng `nbclient` với kernel `.venv` và tạo đủ hai biểu đồ. Kiểm tra xác nhận dự đoán hữu hạn, các chỉ số khớp với phép tính trực tiếp từ sai số, JSON đọc lại đúng và các nhóm đầu vào không giao nhau giữa Train và Test. SHA-256 của CSV và manifest giữ nguyên.

## Nhận xét và lý do lựa chọn mô hình

Random Forest đã được chọn từ Phase 5 vì MAE kiểm định chéo thấp nhất, giảm 71,3% so với Dummy. Kết quả Test giữ nguyên quyết định đó. MAE trên Test cao hơn trung bình CV khoảng 716 INR, còn RMSE thấp hơn khoảng 5.392 INR.

Sai số có dấu có trung vị khoảng −4.978 INR và trải từ −1,73 đến +2,54 triệu INR. Trung vị âm cho thấy ở vị trí trung tâm, giá dự đoán hơi cao hơn giá thực tế. Hai đầu phân bố vẫn có những sai số lớn theo cả hai hướng.

| Dòng CSV | Xe | Thực tế (INR) | Dự đoán (INR) | Thực tế − dự đoán (INR) |
|---:|---|---:|---:|---:|
| 135 | Land Rover Discovery Sport TD4 SE | 4.500.000 | 1.964.930 | +2.535.070 |
| 369 | Volkswagen GTI 1.8 TSI | 800.000 | 2.529.780 | −1.729.780 |
| 7335 | Chevrolet Trailblazer LTZ 4X2 AT | 1.295.000 | 2.770.640 | −1.475.640 |

Cả năm trường hợp sai nhiều nhất đều là xe số tự động. Đây là đặc điểm của năm trường hợp đã xem. Cần số liệu theo nhóm rộng hơn để kết luận về chất lượng dự đoán theo hộp số.

## Hạn chế

Điểm Test phản ánh một lần chia giữ riêng. Dữ liệu hiện có chưa xác nhận đầy đủ giá niêm yết hay giá giao dịch và thiếu một số thông tin như tình trạng xe. Điều này giới hạn khả năng giải thích các sai số lớn. Test chỉ dùng để chấm và phân tích sau khi chốt mô hình. Chưa tối ưu siêu tham số, lưu mô hình chính thức hoặc triển khai website.
