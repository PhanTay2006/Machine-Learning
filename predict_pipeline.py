import pandas as pd
import numpy as np
import joblib
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from data_preprocessor import DiabeticDataCleaner

class DiabeticPredictionPipeline:
    def __init__(self, base_dir=r'F:\Midterm_Summer'):
        self.base_dir = base_dir
        self.model_path = os.path.join(base_dir, 'model_xgboost.pkl')
        self.scaler_path = os.path.join(base_dir, 'scaler.pkl')
        self.cols_path = os.path.join(base_dir, 'training_columns.pkl')
        self.data_path = os.path.join(base_dir, 'diabetes+130-us+hospitals+for+years+1999-2008', 'diabetic_data.csv')
        
        # Load pre-trained assets
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
            
        self.scaler = joblib.load(self.scaler_path)
        self.training_columns = joblib.load(self.cols_path)
        
        # We need a base row with all original 50 columns to feed into the cleaner
        # We just load 1 row from raw data to act as a template
        self.template_df = pd.read_csv(self.data_path, na_values='?', low_memory=False, nrows=1)
        
        self.cleaner = DiabeticDataCleaner()
        
        # Các cột dạng số cần scale
        self.numerical_cols = [
            'time_in_hospital', 'num_lab_procedures', 'num_procedures', 
            'num_medications', 'number_diagnoses', 'service_utilization', 'age'
        ]
        
    def predict(self, user_input_dict):
        """
        Nhận vào 1 dictionary thông tin người dùng, xử lý và trả về xác suất tái nhập viện.
        """
        # 1. Tạo 1 bản sao từ row mẫu
        df_input = self.template_df.copy()
        
        # 2. Ghi đè các thông tin người dùng nhập vào
        for col, value in user_input_dict.items():
            if col in df_input.columns:
                df_input.at[0, col] = value
                
        # 3. Chạy qua DataCleaner (Tiền xử lý y hệt như lúc train)
        df_clean = self.cleaner.transform(df_input)
        
        # Nếu có cột mục tiêu thì xóa đi vì ta đang cần dự đoán
        if 'readmitted' in df_clean.columns:
            df_clean = df_clean.drop(columns=['readmitted'])
            
        # 4. One-Hot Encoding (KHÔNG dùng drop_first ở đây vì đây là 1 dòng duy nhất,
        # nếu dùng nó sẽ drop luôn category duy nhất đó)
        X_encoded = pd.get_dummies(df_clean)
        
        # 5. Căn chỉnh (Align) các cột cho khớp 100% với lúc train (109 cột)
        # Các cột có lúc train mà không có lúc predict sẽ được điền 0
        X_aligned = X_encoded.reindex(columns=self.training_columns, fill_value=0)
        
        # 6. Standard Scaling
        nums_to_scale = [c for c in self.numerical_cols if c in X_aligned.columns]
        X_aligned[nums_to_scale] = self.scaler.transform(X_aligned[nums_to_scale])
        
        # 7. Dự đoán
        y_prob = self.model.predict_proba(X_aligned)[:, 1][0]
        
        return y_prob

# Test nhanh nếu chạy file trực tiếp
if __name__ == '__main__':
    pipeline = DiabeticPredictionPipeline()
    sample_patient = {
        'age': '[70-80)',
        'gender': 'Female',
        'time_in_hospital': 10,
        'num_medications': 50,
        'number_diagnoses': 9,
        'number_outpatient': 2,
        'number_emergency': 1,
        'number_inpatient': 3,
        'A1Cresult': '>8',
        'insulin': 'Up',
        'change': 'Ch',
        'diabetesMed': 'Yes'
    }
    prob = pipeline.predict(sample_patient)
    print(f"Xác suất tái nhập viện: {prob:.4f}")
