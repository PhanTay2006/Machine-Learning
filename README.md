# 🏥 Dự đoán Nguy cơ Tái nhập viện của Bệnh nhân Tiểu đường

Dự án này là bài tập Lập trình (Midterm Project) ứng dụng các kỹ thuật Khoa học dữ liệu (Data Science) và Học máy (Machine Learning) để dự đoán khả năng một bệnh nhân tiểu đường sẽ phải tái nhập viện trong vòng 30 ngày. 

Mô hình được phát triển dựa trên thuật toán **XGBoost** kết hợp phương pháp xử lý dữ liệu mất cân bằng **SMOTE** và kỹ thuật tinh chỉnh ngưỡng (Threshold Tuning = 0.42), đảm bảo phát hiện chính xác các ca bệnh có rủi ro cao.

---

## 🛠 Lộ trình Kỹ thuật (Technical Pipeline)
Dự án được xây dựng theo chuẩn OOP (Lập trình Hướng đối tượng) với các module tách biệt:
1. **Làm sạch dữ liệu (`data_preprocessor.py`)**: Gom nhóm mã chẩn đoán ICD-9, loại bỏ các đặc trưng thừa, và tính toán đặc trưng mới (Feature Engineering) như `medication_intensity`.
2. **Chuẩn hóa dữ liệu (`data_standardizer.py`)**: One-Hot Encoding, StandardScaler và chia tách Train/Test nghiêm ngặt để tránh Data Leakage.
3. **Huấn luyện mô hình (`Bai1_ModelTraining.ipynb`)**: EDA, cân bằng dữ liệu bằng SMOTE, đánh giá mô hình bằng Precision, Recall, F1-Score, và ROC-AUC. 
4. **Giao diện người dùng (`app.py`)**: Xây dựng Web App tương tác trực quan bằng Streamlit.

---

## 📁 Cấu trúc Thư mục Quan trọng

```text
├── Bai1_ModelTraining.ipynb       # Notebook chính chứa toàn bộ quá trình train và EDA
├── data_preprocessor.py           # Module OOP tiền xử lý dữ liệu
├── data_standardizer.py           # Module OOP chuẩn hóa dữ liệu
├── predict_pipeline.py            # "Bộ não" xử lý dữ liệu người dùng nhập trên Web
├── app.py                         # Giao diện Web Streamlit
├── requirements.txt               # Danh sách thư viện cần cài đặt
├── dataset_statistics_report.csv  # Bảng báo cáo giới hạn Min/Max của dữ liệu
├── model_xgboost.pkl              # Mô hình AI đã được huấn luyện tốt nhất
├── scaler.pkl                     # Trọng số chuẩn hóa dữ liệu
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
