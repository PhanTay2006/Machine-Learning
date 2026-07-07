import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

class DiabeticDataStandardizer:
    """
    Lớp (Class) Chuẩn hóa dữ liệu theo chuẩn bài báo Liu (2024).
    Nhiệm vụ: Nhận DataFrame đã được làm sạch, thực hiện One-Hot Encoding, 
    chia tập Train/Test, và Standard Scaling (tránh rò rỉ dữ liệu - data leakage).
    """
    def __init__(self, target_col='readmitted', test_size=0.2, random_state=42):
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        
        # Danh sách các cột dạng số (Numerical) cần chuẩn hóa Scaling
        self.numerical_cols = [
            'time_in_hospital', 'num_lab_procedures', 'num_procedures', 
            'num_medications', 'number_diagnoses', 'service_utilization', 'age'
        ]

    def prepare_data(self, df):
        """
        Thực hiện toàn bộ quy trình chuẩn hóa và chia dữ liệu.
        Trả về: X_train, X_test, y_train, y_test
        """
        print("1. Đang tách Features (X) và Target (y)...")
        if self.target_col not in df.columns:
            raise ValueError(f"Không tìm thấy cột mục tiêu '{self.target_col}' trong dữ liệu!")
            
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        
        print("2. Đang thực hiện One-Hot Encoding cho các biến phân loại...")
        # Sử dụng drop_first=True để tránh bẫy biến giả (Multicollinearity) cho Logistic Regression
        X_encoded = pd.get_dummies(X, drop_first=True)
        
        print(f"3. Đang chia tập dữ liệu (Train: {100-self.test_size*100}%, Test: {self.test_size*100}%)...")
        # Sử dụng stratify=y để đảm bảo tỷ lệ nhãn giữa tập Train và Test bằng nhau
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=self.test_size, 
            random_state=self.random_state, stratify=y
        )
        
        print("4. Đang thực hiện Standard Scaling cho các biến số...")
        # Lọc ra các cột số thực sự có trong tập dữ liệu
        nums_to_scale = [c for c in self.numerical_cols if c in X_train.columns]
        
        # QUAN TRỌNG: Chỉ fit (học Mean và Std) trên tập Train để tránh Data Leakage
        X_train[nums_to_scale] = self.scaler.fit_transform(X_train[nums_to_scale])
        # Áp dụng công thức đã học lên tập Test
        X_test[nums_to_scale] = self.scaler.transform(X_test[nums_to_scale])
        
        print(f"-> HOÀN TẤT! Kích thước X_train: {X_train.shape}, X_test: {X_test.shape}")
        return X_train, X_test, y_train, y_test

    def save_scaler(self, file_path='scaler.pkl'):
        """Lưu scaler lại để sau này dùng dự đoán trên dữ liệu mới (Bài 3)"""
        joblib.dump(self.scaler, file_path)
        print(f"Đã lưu Scaler Model tại: {file_path}")

# ==========================================
# CÁCH SỬ DỤNG CHO BƯỚC MODEL TRAINING
# ==========================================
if __name__ == "__main__":
    from data_preprocessor import DiabeticDataCleaner
    
    # Bước 1: Lấy dữ liệu sạch từ Cleaner
    DATA_PATH = r'F:\Midterm_Summer\diabetes+130-us+hospitals+for+years+1999-2008\diabetic_data.csv'
    df_raw = pd.read_csv(DATA_PATH, na_values='?', low_memory=False)
    
    cleaner = DiabeticDataCleaner()
    df_clean = cleaner.transform(df_raw)
    
    # Bước 2: Bắt đầu Chuẩn hóa
    print("\n--- BẮT ĐẦU CHUẨN HÓA DỮ LIỆU ---")
    standardizer = DiabeticDataStandardizer(test_size=0.2)
    X_train, X_test, y_train, y_test = standardizer.prepare_data(df_clean)
    
    # Lưu lại Scaler cho Giao diện Streamlit (Bài 3)
    standardizer.save_scaler(r'F:\Midterm_Summer\scaler.pkl')
