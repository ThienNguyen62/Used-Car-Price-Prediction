# 00. System Architecture

## 1. Tổng quan kiến trúc

Used Car Price Prediction là dự án học tập dự đoán giá bán ô tô cũ theo INR. Kiến trúc hiện tại tổ chức mã Python theo hai luồng. **Training** chạy ngoại tuyến, từ CSV và lần chia đã lưu đến mô hình đã fit. **Inference** nhận thông tin xe theo schema thô, tải pipeline Joblib và trả về giá dự đoán qua CLI hoặc hàm Python.

Phases 1–7 đã có tài liệu và các đầu ra tương ứng đến bước lưu mô hình. **Phase 8** dự kiến bổ sung giao diện Streamlit tại `app.py`. Tệp này hiện là khung rỗng. Theo thiết kế dự kiến, Streamlit gọi hàm Python trong cùng tiến trình để dùng lại pipeline hiện có. [Tiến độ theo phase](README.md)

## 2. Kiến trúc phân lớp

| Lớp | Thành phần | Trách nhiệm và trạng thái |
|---|---|---|
| Điểm vào | `notebooks/`, `python -m src.train`, `python -m src.evaluate`, `python -m src.predict` | Đã triển khai. Notebook giải thích và chạy thí nghiệm. CLI chạy kiểm định chéo, đánh giá Test hoặc dự đoán từ JSON tùy lệnh. |
| Dữ liệu và feature | `src/preprocess.py` | Đã triển khai. Xác minh lần chia khớp CSV, chuẩn bị từng tập có nhãn, loại dòng trùng và xây dựng bộ tiền xử lý. |
| Huấn luyện và đánh giá | `src/train.py`, `src/evaluate.py` | Đã triển khai. Tạo pipeline, so sánh mô hình bằng GroupKFold, fit Random Forest đã chọn, tính chỉ số và xuất báo cáo. |
| Tải và dự đoán | `src/predict.py` | Đã triển khai. Tải pipeline đã fit, nhận DataFrame hoặc JSON qua CLI và trả một giá cho mỗi dòng. |
| Lưu trữ tệp | `data/`, `models/`, `reports/` | Đã triển khai. Lưu CSV, chỉ mục chia, pipeline Joblib và chỉ số JSON. |
| Giao diện web | `app.py`, Streamlit | Dự kiến ở Phase 8. Nhập thông tin xe, chuyển thành dữ liệu đúng schema, gọi hàm dự đoán và hiển thị kết quả. |

## 3. Training Architecture

```mermaid
flowchart TD
    Raw["data/raw/cars.csv"] --> EDA["02_eda.ipynb: tạo lần chia theo nhóm"]
    EDA --> Split["data/splits/train_test_split.json"]
    Raw --> Load["preprocess.py: xác minh CSV và nạp chỉ mục"]
    Split --> Load
    Load --> Train["Train: 5.533 dòng sau loại trùng"]
    Load --> Test["Test giữ riêng: 1.393 dòng sau loại trùng"]
    Train --> CV["train.py: GroupKFold 5 fold, fit pipeline trong mỗi fold"]
    CV --> Select["Phase 5: chọn Random Forest theo MAE"]
    Select --> EvalFit["Phase 6: fit pipeline trên toàn bộ Train"]
    Train --> EvalFit
    EvalFit --> Score["evaluate.py: dự đoán và chấm trên Test"]
    Test --> Score
    Score --> Metrics["reports/metrics.json và notebook đánh giá"]
    Select --> PersistFit["Phase 7: tái fit cùng cấu hình trên Train"]
    Train --> PersistFit
    PersistFit --> Artifact["models/model.joblib: tiền xử lý và Random Forest"]
```

Phase 5 so sánh Dummy trung vị, Linear Regression và Random Forest trên cùng năm fold. Phase 6 dùng cấu hình Random Forest đã chọn để đánh giá trên Test. Phase 7 tái fit cấu hình đó trong một tiến trình riêng vì đối tượng đã fit ở Phase 6 không còn trong bộ nhớ. Cả ba bước dùng chung hàm `build_random_forest_pipeline()` cho Random Forest. [Huấn luyện](05_model_training.md) · [Đánh giá](06_model_evaluation.md) · [Lưu mô hình](07_model_persistence.md)

## 4. Inference Architecture

```mermaid
flowchart LR
    JSON["JSON từ tệp hoặc stdin"] --> CLI["src.predict CLI: JSON thành DataFrame"]
    CLI --> Predict["predict_prices: truyền dữ liệu thô"]
    Python["Lời gọi Python: DataFrame"] --> Predict
    Artifact["models/model.joblib"] --> Loader["load_model: tải bằng Joblib"]
    Loader --> Predict
    Predict --> Features["Tiền xử lý đã fit: feature, imputation, one-hot"]
    Features --> RF["Random Forest đã fit"]
    RF --> Price["Giá dự đoán theo INR"]
    Price --> Output["CLI: JSON hoặc Python: Series"]
    Browser["Trình duyệt, Phase 8 dự kiến"] -.-> Web["app.py và Streamlit, Phase 8 dự kiến"]
    Web -.-> Predict
    Loader -.-> Web
    Price -.-> Web
```

Hiện tại CLI nhận một object hoặc một mảng object JSON và trả `predicted_price_inr` theo thứ tự đầu vào. Hàm Python nhận DataFrame và giữ chỉ mục trong Series đầu ra. Ý tưởng cho Phase 8 là tải pipeline ở lớp giao diện và truyền đối tượng đã tải cho `predict_prices()`. [Schema 11 trường và ví dụ đầu vào](07_model_persistence.md#schema-đầu-vào-dự-đoán)

## 5. Luồng dữ liệu và tương tác giữa các module

1. Notebook EDA tạo hoặc tái sử dụng manifest ghi SHA-256 của CSV, danh sách cột lập nhóm, seed và chỉ mục. Nhóm chia dựa trên 12 cột đầu vào thô gồm cả `torque`, với `selling_price` được tách riêng. Sau khi chia, thống kê và biểu đồ EDA chỉ dùng Train.
2. `load_saved_split()` trong `preprocess.py` kiểm tra SHA-256 và độ phủ chỉ mục. `prepare_raw_labeled_split()` bỏ dòng trùng hoàn toàn trong từng tập rồi tách `X` và `y`. Dữ liệu CSV gốc được giữ nguyên.
3. `train.py` lấy Train từ `preprocess.py`, dựng lại nhóm theo manifest và dùng `GroupKFold` để giữ mỗi nhóm ở một phía trong từng fold. `cross_validate()` fit lại cả bộ tiền xử lý và estimator trong từng lần huấn luyện fold.
4. `evaluate.py` gọi cùng hàm tạo Random Forest từ `train.py`, fit trên Train, dự đoán Test rồi ghi MAE, RMSE và R². Báo cáo so sánh với kết quả CV đã ghi ở Phase 5. Notebook đánh giá dùng các dòng dự đoán để vẽ biểu đồ và xem sai số.
5. Pipeline Joblib tham chiếu các hàm chuyển đổi trong `src.preprocess`. Khi `predict.py` tải pipeline, các hàm này chuẩn hóa đầu vào, trích hãng từ `name`, tách giá trị và đơn vị `mileage`, đọc `engine` và `max_power`, rồi áp dụng imputation và one-hot đã fit. `torque` và `selling_price` nằm ngoài schema dự đoán. Luồng này chỉ cần tệp mô hình, mã chuyển đổi và dữ liệu của lượt dự đoán.

## 6. Cấu trúc thư mục và trách nhiệm tệp

Cây dưới đây liệt kê các tệp dự án và đầu ra chính. `.venv/`, siêu dữ liệu Git và bộ nhớ đệm Python được lược khỏi sơ đồ.

```text
UsedCarPricePrediction/
├── AGENTS.MD                            # Quy tắc phát triển, kiểm thử và ML
├── README.md                            # Hướng dẫn chạy và tiến độ dự án
├── requirements.txt                     # Danh sách phụ thuộc Python
├── note.md                              # Ghi chú lệnh thiết lập môi trường
├── .gitignore                           # Quy tắc loại tệp cục bộ khỏi Git
├── app.py                               # Tệp rỗng, dự kiến giao diện Phase 8
├── data/
│   ├── raw/cars.csv                     # Dataset gốc chỉ đọc
│   └── splits/train_test_split.json     # Chỉ mục, cột lập nhóm, seed và SHA-256
├── notebooks/
│   ├── 01_data_understanding.ipynb       # Cấu trúc và chất lượng dữ liệu
│   ├── 02_eda.ipynb                      # Chia tập theo nhóm và EDA trên Train
│   ├── 03_data_preprocessing.ipynb       # Kiểm tra quy tắc và pipeline tiền xử lý
│   ├── 04_model_experiments.ipynb        # So sánh ba mô hình bằng CV trên Train
│   └── 05_model_evaluation.ipynb         # Đánh giá Test và phân tích sai số
├── src/
│   ├── preprocess.py                    # Nạp lần chia, chuẩn bị dữ liệu, tạo pipeline
│   ├── train.py                         # Kiểm định chéo và cấu hình mô hình
│   ├── evaluate.py                      # Chấm Test và ghi chỉ số
│   └── predict.py                       # Tải pipeline, dự đoán qua Python và CLI
├── models/model.joblib                  # Pipeline Random Forest đã fit
├── reports/metrics.json                 # Cấu hình và chỉ số CV/Test
├── tests/                               # Thư mục dự kiến cho kiểm thử tự động
└── docs/
    ├── README.md                        # Mục lục theo trình tự thực hiện
    ├── 00_system_architecture.md         # Kiến trúc và ranh giới các thành phần
    ├── 01_business_understanding.md      # Mục tiêu, phạm vi và tiêu chí dự án
    ├── 02_data_understanding.md          # Nguồn, schema và chất lượng dữ liệu
    ├── 03_eda.md                         # Lần chia và kết quả khám phá Train
    ├── 04_data_preprocessing.md          # Quy tắc làm sạch và biến đổi feature
    ├── 05_model_training.md              # Baseline và kết quả kiểm định chéo
    ├── 06_model_evaluation.md            # Chỉ số Test và phân tích sai số
    ├── 07_model_persistence.md          # Joblib, phiên bản và schema dự đoán
    ├── 08_web_application.md            # Tệp rỗng, dự kiến tài liệu Phase 8
    ├── 09_testing.md                    # Tệp rỗng, dự kiến tài liệu kiểm thử
    └── streamlit.md                     # Ghi chú tham khảo giao diện Streamlit
```

## 7. Technology Stack

| Công nghệ | Vai trò và lý do lựa chọn | Trạng thái |
|---|---|---|
| Python, `.venv` | Dùng chung một ngôn ngữ cho notebook, mã ML và CLI. Môi trường ảo tách thư viện dự án khỏi các môi trường khác. | Đang dùng |
| pandas, NumPy | pandas xử lý CSV, dữ liệu bảng và phép nhóm. NumPy hỗ trợ chia nhóm tái lập và thao tác số. | Đang dùng |
| Jupyter, ipykernel | Chạy từng bước phân tích và lưu đầu ra để đối chiếu trong notebook. | Đang dùng |
| Matplotlib, Seaborn | Vẽ phân phối, quan hệ giữa thuộc tính và sai số mô hình trong notebook. | Đang dùng |
| scikit-learn | Ghép tiền xử lý và estimator trong `Pipeline`, tái fit theo fold bằng `GroupKFold` và dùng bộ chỉ số hồi quy thống nhất. | Đang dùng |
| Joblib | Lưu và tải pipeline scikit-learn cùng các tham số đã fit. | Đang dùng |
| CSV, JSON và CLI | CSV giữ dữ liệu bảng gốc. JSON phù hợp với manifest, chỉ số và trao đổi dữ liệu với CLI hoặc mã Python. | Đang dùng |
| Streamlit | Dự kiến dùng widget Python để thu thập dữ liệu và hiển thị giá trong trình duyệt. | Phase 8 |
| pytest | Đã khai báo trong phụ thuộc. Thư mục `tests/` hiện rỗng. Các bước trước đã xác minh qua notebook và lệnh kiểm tra trực tiếp. | Dự kiến cho bộ kiểm thử tự động |

## 8. Quyết định kiến trúc, nguyên tắc và hạn chế

- **Giữ lần chia cố định.** Nhóm theo đầu vào giúp giảm nguy cơ các dòng có feature giống nhau lọt qua ranh giới Train/Test hoặc giữa các fold. Khóa nhóm dựa trên giá trị giống hệt nhau nên có thể bỏ sót bản ghi gần trùng hoặc cùng xe.
- **Giữ Test cho đánh giá cuối.** MAE trên các fold của Train quyết định mô hình được chọn. Test chỉ dùng sau khi chốt Random Forest. Các thống kê chất lượng ở Phase 2 đã quan sát toàn bộ CSV và cần được tính đến khi diễn giải tính độc lập của Test.
- **Gói tiền xử lý cùng mô hình.** Chuyển đổi, imputation và one-hot nằm chung với estimator, nhờ đó huấn luyện và dự đoán dùng cùng quy tắc. Random Forest dùng nhánh số không scaling. Nhánh Linear Regression trong thí nghiệm dùng scaling.
- **Giữ ranh giới giữa dựng mô hình và phục vụ dự đoán.** CLI dự đoán tải tệp Joblib và không kích hoạt huấn luyện. Chỉ tải artifact từ nguồn tin cậy và kiểm tra lại khả năng tương thích khi đổi phiên bản. [Phiên bản đã xác minh](07_model_persistence.md#kết-quả)
- **Giới hạn phạm vi phục vụ.** Bản hiện tại chạy cục bộ qua Python và CLI. Phase 8 dự kiến bổ sung trình duyệt và Streamlit gọi trực tiếp module dự đoán. REST API, cơ sở dữ liệu, xác thực và hạ tầng triển khai chưa thuộc kiến trúc hiện tại.
- **Giới hạn dữ liệu.** Kết quả đánh giá dựa trên một lần chia của bộ dữ liệu CarDekho. Ý nghĩa giá niêm yết hay giao dịch và khả năng áp dụng sang thị trường khác vẫn cần xác minh.
