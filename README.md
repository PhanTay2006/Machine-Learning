# 🏥 Dự đoán Nguy cơ Tái nhập viện của Bệnh nhân Tiểu đường

Dự án này là bài tập Lập trình (Midterm Project) ứng dụng các kỹ thuật Khoa học dữ liệu (Data Science) và Học máy (Machine Learning) để dự đoán khả năng một bệnh nhân tiểu đường sẽ phải tái nhập viện.

Mô hình được phát triển dựa trên thuật toán **XGBoost** kết hợp phương pháp xử lý dữ liệu mất cân bằng **SMOTE** và kỹ thuật tinh chỉnh ngưỡng (Threshold Tuning = `0.42` trong Web App), ưu tiên nâng cao khả năng phát hiện các ca bệnh có rủi ro cao (Recall lớp dương tính tăng mạnh từ `0.3701` lên `0.5835`).

> **Lưu ý kỹ thuật về nhãn mục tiêu (`readmitted`):** Theo đúng code xử lý trong `data_preprocessor.py` (áp dụng phương pháp của *Liu et al., 2024*), biến mục tiêu được nhị phân hóa bằng cách gộp cả `<30` và `>30` thành nhãn `1` (**Có tái nhập viện**), và `NO` thành nhãn `0` (**Không tái nhập viện**).

---

## 🛠 Lộ trình Kỹ thuật (Technical Pipeline)
Dự án được xây dựng theo chuẩn OOP (Lập trình Hướng đối tượng) với các module tách biệt:
1. **Làm sạch dữ liệu (`data_preprocessor.py`)**: Loại bỏ trùng lặp theo `patient_nbr` (giữ lần khám đầu tiên), gom nhóm mã chẩn đoán ICD-9, loại bỏ các đặc trưng thừa, nhị phân hóa `readmitted` (`NO → 0`, `<30` & `>30 → 1`) và tạo đặc trưng mới (Feature Engineering) như `service_utilization`, `medication_intensity`.
2. **Chuẩn hóa dữ liệu (`data_standardizer.py`)**: One-Hot Encoding (`drop_first=True`), chia tách Train/Test phân tầng (`stratify=y`, 80/20) và `StandardScaler` chỉ `fit` trên tập Train để tránh Data Leakage.
3. **Huấn luyện & so sánh mô hình (`Bai1_ModelTraining.ipynb`)**: Cân bằng tập Train bằng `SMOTE`, huấn luyện 3 mô hình (Logistic Regression, Random Forest, XGBoost), tinh chỉnh ngưỡng cắt (`0.30 → 0.68`, bước `0.02`) theo Weighted F1-Score, và đánh giá bằng Accuracy, Precision, Recall, F1-Score, AUC-ROC.
4. **Giao diện người dùng (`app.py`)**: Xây dựng Web App tương tác trực quan bằng Streamlit, tích hợp `predict_pipeline.py` và ngưỡng cảnh báo `0.42`.

---

## 📊 Kết quả Thực nghiệm & Đánh giá Mô hình

Các số liệu dưới đây được **chạy tái lập trực tiếp từ `diabetic_data.csv` và pipeline gốc trong repo** (`Bai1_ModelTraining.ipynb` với `random_state=42`, đồng thời kiểm chứng lại file mô hình đã lưu `model_xgboost.pkl`).

### 1. Tóm tắt Dữ liệu & Cân bằng SMOTE

| Giai đoạn | Số dòng | Số cột / đặc trưng | Phân bố nhãn (`0`: Không tái nhập viện / `1`: Có tái nhập viện) |
| :--- | :---: | :---: | :--- |
| Dữ liệu thô (`diabetic_data.csv`) | `101,766` | `50` | `NO`: `54,864` · `>30`: `35,545` · `<30`: `11,357` |
| Sau làm sạch (`DiabeticDataCleaner`) | `71,518` | `43` | `0`: `42,985` (60.1%) · `1`: `28,533` (39.9%) |
| Tập Train (80%, Stratified) | `57,214` | `109` | `0`: `34,388` · `1`: `22,826` |
| Tập Test (20%, Stratified) | `14,304` | `109` | `0`: `8,597` · `1`: `5,707` |
| Tập Train sau **SMOTE** (50:50) | `68,776` | `109` | `0`: `34,388` · `1`: `34,388` |

### 2. So sánh 3 Mô hình trên Tập Test (`14,304` mẫu)

*(Mỗi mô hình được tối ưu ngưỡng theo Weighted F1-Score trên dải `0.30 → 0.68`, bước `0.02`.)*

| Mô hình | Threshold tối ưu | Accuracy | Precision (W) | Recall (W) | F1-Score (W) | AUC-ROC | Train Time (s) | Test Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.52` | `0.6009` | `0.5888` | `0.6009` | `0.5908` | `0.5955` | `82.40` | `0.0181` |
| Random Forest | `0.52` | `0.6272` | `0.6153` | `0.6272` | `0.6149` | `0.6390` | `3.56` | `0.2250` |
| **XGBoost** *(tốt nhất)* | **`0.46`** | **`0.6301`** | **`0.6237`** | **`0.6301`** | **`0.6256`** | **`0.6578`** | `97.20` | `0.1179` |

> **Nhận xét:** **XGBoost** dẫn đầu trên toàn bộ các chỉ số phân loại (AUC-ROC **`0.6578`**, cao hơn Random Forest `+0.0188` và Logistic Regression `+0.0623`; Weighted F1-Score **`0.6256`**), vì vậy được lựa chọn đóng gói làm mô hình triển khai chính thức (`model_xgboost.pkl`).

### 3. Biểu đồ Trực quan hóa (`metrics_dashboard.png`)

![So sánh hiệu suất 3 mô hình Machine Learning](metrics_dashboard.png)

### 4. Kiểm chứng Mô hình Đã Lưu (`model_xgboost.pkl`) & Tác động của Threshold Tuning

File **`model_xgboost.pkl`** (kết hợp `training_columns.pkl` khớp chính xác **109/109** cột với `X_test`) đạt **AUC-ROC = `0.6577`** (trùng khớp với bản huấn luyện lại `0.6578`).

Bảng dưới thể hiện sự đánh đổi lâm sàng khi hạ ngưỡng quyết định từ `0.50` xuống `0.46` (tối ưu Weighted F1) và **`0.42`** (ngưỡng triển khai thực tế trong `app.py`):

| Ngưỡng (Threshold) | Accuracy | F1 (W) | Class `1` Precision | Class `1` Recall | Class `1` F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` *(mặc định)* | `0.6384` | `0.6185` | `0.5724` | `0.3701` | `0.4495` | `[[7019, 1578], [3595, 2112]]` |
| `0.46` *(tối ưu Weighted F1)* | `0.6301` | **`0.6260`** | `0.5408` | `0.4834` | `0.5105` | `[[6254, 2343], [2948, 2759]]` |
| **`0.42`** *(triển khai `app.py`)* | `0.6149` | `0.6180` | `0.5153` | **`0.5835`** | **`0.5473`** | `[[5465, 3132], [2377, 3330]]` |

**Classification Report chi tiết của `model_xgboost.pkl` tại ngưỡng `0.42` (`app.py`):**

| Lớp | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `No Readmit (0)` | `0.6969` | `0.6357` | `0.6649` | `8,597` |
| `Readmitted (1)` | `0.5153` | `0.5835` | `0.5473` | `5,707` |

- So với ngưỡng mặc định `0.50`, ngưỡng **`0.42`** giúp **Recall lớp `Readmitted (1)` tăng `+21.34%`** (`0.3701 → 0.5835`), phát hiện đúng thêm **`1,218`** ca tái nhập viện (`2,112 → 3,330` ca trên `5,707` ca thực tế) và đẩy **F1 của lớp dương tính tăng từ `0.4495` lên `0.5473`**. Đây là đánh đổi có chủ đích trong bài toán y tế nhằm giảm thiểu bỏ sót bệnh nhân có nguy cơ cao (False Negative).

*(Môi trường tái lập số liệu: Python + `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.10.0`, `xgboost 3.5.0`, `imbalanced-learn 0.14.2`, `joblib 1.6.0`.)*

---

## 📁 Cấu trúc Thư mục Quan trọng

```text
├── Bai1_ModelTraining.ipynb       # Notebook chính chứa toàn bộ quá trình train và EDA
├── data_preprocessor.py           # Module OOP tiền xử lý dữ liệu
├── data_standardizer.py           # Module OOP chuẩn hóa dữ liệu
├── predict_pipeline.py            # "Bộ não" xử lý dữ liệu người dùng nhập trên Web
├── app.py                         # Giao diện Web Streamlit
├── diabetic_data.csv              # Bộ dữ liệu Diabetes 130-US Hospitals (101,766 dòng)
├── metrics_dashboard.png          # Biểu đồ so sánh hiệu suất & Confusion Matrix 3 mô hình
├── requirements.txt               # Danh sách thư viện cần cài đặt
├── model_xgboost.pkl              # Mô hình AI đã được huấn luyện tốt nhất (AUC-ROC 0.6577)
├── scaler.pkl                     # Trọng số chuẩn hóa dữ liệu (StandardScaler)
└── training_columns.pkl           # Danh sách 109 cột phục vụ One-Hot Encoding
```

---

## 🚀 Hướng dẫn Cài đặt & Chạy Demo

### Bước 1: Cài đặt thư viện môi trường
Để chạy được mã nguồn và giao diện, vui lòng cài đặt các thư viện Python bằng cách mở Command Prompt / Terminal và chạy lệnh sau:
```bash
pip install -r requirements.txt
```

### Bước 2: Chạy giao diện Web App
Di chuyển Terminal vào thư mục của dự án, sau đó khởi động Streamlit bằng lệnh:
```bash
streamlit run app.py
```
Trình duyệt web sẽ tự động bật lên tại địa chỉ `http://localhost:8501`.

### Bước 3: Trải nghiệm Demo
- Tại cột bên trái (Sidebar), hệ thống cung cấp các thanh trượt và nút bấm để điều chỉnh 12 thông số lâm sàng của bệnh nhân.
- (Mẹo) Bấm nút **"🤖 Auto-fill Bệnh nhân rủi ro cao"** để tự động nạp một mẫu bệnh án phức tạp.
- Bấm nút **"DỰ ĐOÁN NGUY CƠ"** và theo dõi thanh đo lường rủi ro (Gauge) cùng những phân tích yếu tố y tế ngay phía dưới màn hình!

---

## 👨‍💻 Công nghệ Sử dụng
* **Ngôn ngữ:** Python 3
* **Machine Learning:** Scikit-learn, XGBoost, Imbalanced-learn (SMOTE)
* **Xử lý & Trực quan dữ liệu:** Pandas, Numpy, Matplotlib, Seaborn
* **Giao diện Web:** Streamlit

---

## 🚀 Cải tiến Pipeline Thuần Machine Learning (Không Data Leakage)

### 1. Vì sao bản cũ bị chững & SMOTE / SMOTEENN không hiệu quả?
- **Tỷ lệ lớp `60/40` không mất cân bằng nặng:** `X_train` có `34,388` mẫu `0` và `22,826` mẫu `1`. GBDT học xác suất tốt hơn trên dữ liệu gốc; **SMOTE** nội suy tuyến tính trên hơn 100 cột nhị phân One-Hot làm lệch phân bố prior và phá hỏng calibration (`LogLoss` tăng xấu đi). **SMOTEENN** còn xóa nhầm bệnh nhân thật ở vùng giao thoa.
- **Pipeline cũ làm mất tín hiệu lâm sàng quan trọng:** gộp và xóa 3 luồng khám (`number_inpatient`, `number_emergency`, `number_outpatient`), cắt `discharge_disposition_id` về top-4, gộp thô mã ICD-9 thành 9 nhóm, bỏ `payer_code` và tune ngưỡng trên `X_test`.

### 2. Kiến trúc cải tiến (`improved_pipeline.py`) — Cam kết Zero Data Leakage
- **Giữ nguyên tập chia gốc:** `71,518` bệnh nhân duy nhất (`train=57,214`, `test=14,304`, kiểm chứng `0` `patient_nbr` trùng giữa Train và Test).
- **Stateless Row-Wise Feature Engineering (`102` đặc trưng):**
  - Giữ riêng 3 luồng khám (`number_inpatient`, `number_emergency`, `number_outpatient`) + bổ sung `total_prior_visits`, `log_*`, các tỷ lệ `ratio`, cờ `any_prior_*`.
  - Giữ nguyên mã chẩn đoán **ICD-9 chi tiết** (`diag_1/2/3`) + mã **3 ký tự** (`diag_*_3d`) + 9 nhóm thô + **8 cờ bệnh nền Charlson/Elixhauser** (suy tim `428`, suy thận `584–586`, biến chứng tiểu đường `250.1–250.9`, COPD, mạch vành, mạch máu não, ác tính, nhiễm trùng huyết).
  - Bảo toàn chi tiết `discharge_disposition_id`, `admission_source_id`, `payer_code`, `medical_specialty`, cờ khuyết thiếu (`has_weight`, `has_payer_code`, `has_medical_specialty`, `has_race`), `is_expired_or_hospice`.
  - Biến tương tác phân loại (`specialty_x_discharge`, `primary_diag_x_discharge`), tỷ lệ cường độ điều trị (`labs_per_diag`, `meds_per_diag`, `diabetes_med_ratio`), và quỹ đạo đổi thuốc (`num_med_up`, `num_med_down`, `insulin_changed`, `high_a1c_insulin_change`).
- **Mọi biến đổi có thống kê chỉ `fit` bên trong 5-Fold CV của `X_train`:** frequency encoding (`8` cột), `pd.CategoricalDtype`, `TargetEncoder(cv=5)`, trọng số blend (`SLSQP`) và toàn bộ ngưỡng quyết định đều chọn strictly trên **OOF của `X_train`**, tuyệt đối **không đụng `X_test`/`y_test`**.
- **Chỉ dùng thuật toán thuần ML (không Deep Learning):** `LightGBM`, `CatBoost`, `XGBoost` (native categoricals), `HistGradientBoostingClassifier`, `LogisticRegression`, kết hợp **Convex Logit Blend** & **Meta-Stack LR**.

### 3. Bảng So sánh Trước & Sau Cải tiến (Tập Test `14,304` mẫu)

| Mô hình (Pure ML) | OOF AUC | **Test AUC** | Δ(OOF−Test) | Test LogLoss | Acc@0.50 | F1 (W)@OOF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Old Baseline* (`XGB + SMOTE`, notebook) | — | `0.6578` | — | `0.6348` | `0.6392` *(0.6301 @0.46)* | `0.6256` |
| Ablation: Old pipeline **bỏ SMOTE** (`XGB 5F`) | `0.6554` | `0.6634` | `-0.0080` | `0.6311` | `0.6437` | `0.6277` |
| Ablation: New FE + **`XGB + SMOTE`** (`5F`) | `0.6771` | `0.6741` | `+0.0030` | `0.6300` | `0.6430` | `0.6354` |
| New FE + **Logistic Regression** (`5F`) | `0.6794` | `0.6787` | `+0.0007` | `0.6201` | `0.6497` | `0.6368` |
| New FE + **LightGBM** (`native cat, 5F`) | `0.6843` | `0.6795` | `+0.0048` | `0.6198` | `0.6532` | `0.6417` |
| New FE + **XGBoost** (`native cat, 5F`) | `0.6874` | `0.6861` | `+0.0013` | `0.6156` | `0.6535` | `0.6438` |
| New FE + **HistGB** (`TargetEncoder, 5F`) | `0.6863` | `0.6863` | `-0.0001` | `0.6158` | `0.6537` | `0.6450` |
| New FE + **CatBoost** (`native cat, 5F`) | `0.6903` | **`0.6894`** | `+0.0009` | `0.6143` | `0.6550` | `0.6454` |
| **Ensemble: Convex Logit Blend** *(nested OOF)* | `0.6926` | **`0.6901`** | `+0.0025` | `0.6137` | **`0.6555`** | **`0.6478`** |
| Ensemble: Meta-Stack LR *(nested OOF)* | `0.6926` | `0.6900` | `+0.0026` | **`0.6136`** | `0.6551` *(0.6552 @0.515)* | `0.6462` |

- **Trọng số Convex Logit Blend:** `CatBoost: 0.4761` · `XGBoost: 0.2663` · `LightGBM: 0.1644` · `HistGB: 0.0932` · `LogReg: 0.0000`.
- **Tổng mức cải thiện so với bản cũ (`XGB + SMOTE`):**
  - **Test AUC-ROC:** `0.6578 →` **`0.6901`** (**+0.0323**), độ lệch `Δ(OOF−Test)` chỉ `+0.0025` (chứng minh không overfitting / không rò rỉ dữ liệu).
  - **Test LogLoss:** `0.6348 →` **`0.6137`** (**−0.0211**, xác suất đáng tin cậy hơn rõ rệt).
  - **Test Accuracy @ 0.50:** `0.6392 →` **`0.6555`** (**+1.63%**, hoặc **+2.54%** so với `0.6301` @ `0.46`).
  - **Test Weighted F1:** `0.6256 →` **`0.6478`** (**+0.0222**).
- **Sàng lọc nhạy cao (Recall ≈ `58%`):**

| Phiên bản | Ngưỡng | Accuracy | Precision (`1`) | Recall (`1`) | F1 (`1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `app.py` cũ (`XGB + SMOTE`) | `0.42` | `0.6149` | `0.5153` | `0.5835` | `0.5473` |
| **CatBoost mới** | `0.425` *(OOF)* | `0.6417` | `0.5484` | `0.5777` | `0.5627` |
| **Ensemble mới** | `0.425` *(OOF)* | **`0.6454`** *(+3.05%)* | **`0.5531`** | `0.5795` | **`0.5660`** |

- **Kiểm tra minh bạch (loại bỏ `335` ca tử vong/hospice `ID 11, 13, 14, 19, 20, 21` khỏi tập Test — còn `13,969` mẫu):** `OldPipe_XGB_SMOTE` đạt AUC `0.6531` (Acc@0.50 `0.6332`) trong khi **Ensemble mới** đạt AUC **`0.6797`** (**+0.0266**) / Acc@0.50 **`0.6481`** (**+1.49%**) — chứng minh **~82% mức tăng AUC** đến từ tín hiệu lâm sàng thực sự.

### 4. Biểu đồ So sánh Trước & Sau (`improvement_comparison.png`)

![So sánh hiệu suất trước và sau cải tiến Pure-ML](improvement_comparison.png)

### 5. Chạy lại thực nghiệm cải tiến
```bash
pip install lightgbm catboost scipy
python improved_pipeline.py
```
