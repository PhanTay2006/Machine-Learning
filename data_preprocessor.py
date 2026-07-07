import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class DiabeticDataCleaner:
    """
    Lớp (Class) tiền xử lý và làm sạch dữ liệu cho bộ dataset Diabetes 130-US Hospitals.
    Được thiết kế theo chuẩn OOP để dễ dàng quản lý, bảo trì và tái sử dụng.
    """
    def __init__(self):
        # Khởi tạo các cấu hình (Configurations)
        self.cols_to_drop = [
            'encounter_id', 'patient_nbr', 
            'weight', 'payer_code', 'examide', 'citoglipton'
        ]
        
        self.age_dict = {
            '[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35, 
            '[40-50)': 45, '[50-60)': 55, '[60-70)': 65, '[70-80)': 75, 
            '[80-90)': 85, '[90-100)': 95
        }
        
        self.diag_cols = ['diag_1', 'diag_2', 'diag_3']
        self.id_cols = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id']

    def _remove_duplicates(self, df):
        """Giữ lại lần khám đầu tiên của mỗi bệnh nhân"""
        return df.sort_values('encounter_id').drop_duplicates(subset=['patient_nbr'], keep='first')

    def _drop_unnecessary_columns(self, df):
        """Xóa các cột khuyết nhiều và hằng số"""
        return df.drop(columns=self.cols_to_drop, errors='ignore')

    def _create_service_utilization(self, df):
        """Gom 3 cột khám bệnh thành 1 cột mức độ sử dụng dịch vụ và tạo đặc trưng mới"""
        if all(col in df.columns for col in ['number_outpatient', 'number_emergency', 'number_inpatient']):
            df['service_utilization'] = df['number_outpatient'] + df['number_emergency'] + df['number_inpatient']
            df.drop(columns=['number_outpatient', 'number_emergency', 'number_inpatient'], inplace=True)
            
        # TẠO FEATURE MỚI: Mức độ dùng thuốc mỗi ngày nằm viện (Rất hiệu quả để phát hiện bệnh nặng)
        if 'num_medications' in df.columns and 'time_in_hospital' in df.columns:
            df['medication_intensity'] = df['num_medications'] / df['time_in_hospital']
            
        return df

    def _map_age(self, df):
        """Chuyển đổi khoảng tuổi thành số trung bình"""
        if 'age' in df.columns:
            df['age'] = df['age'].map(self.age_dict)
        return df

    @staticmethod
    def _map_single_diagnosis(code):
        """Logic gom nhóm ICD-9 (dùng làm helper tĩnh)"""
        if pd.isna(code): return 'Other'
        code = str(code).strip()
        if code.startswith('V') or code.startswith('E'): return 'Other'
        try:
            num = float(code)
        except ValueError:
            return 'Other'
            
        if 390 <= num <= 459 or num == 785: return 'Circulatory'
        elif 460 <= num <= 519 or num == 786: return 'Respiratory'
        elif 520 <= num <= 579 or num == 787: return 'Digestive'
        elif 250 <= num < 251: return 'Diabetes'
        elif 800 <= num <= 999: return 'Injury'
        elif 710 <= num <= 739: return 'Musculoskeletal'
        elif 580 <= num <= 629 or num == 788: return 'Genitourinary'
        elif 140 <= num <= 239: return 'Neoplasms'
        else: return 'Other'

    def _group_diagnoses(self, df):
        """Áp dụng gom nhóm ICD-9 cho các cột diag"""
        for col in self.diag_cols:
            if col in df.columns:
                df[col] = df[col].apply(self._map_single_diagnosis)
        return df

    def _group_ids(self, df):
        """Gom nhóm các ID nhập/xuất viện ít gặp thành 'Other' và nhóm chuyên khoa"""
        for col in self.id_cols:
            if col in df.columns:
                top_cats = df[col].value_counts().nlargest(4).index
                df[col] = df[col].apply(lambda x: x if x in top_cats else 'Other')
                
        # Gom nhóm medical_specialty (Giữ lại các khoa chính giống bài báo Liu 2024)
        if 'medical_specialty' in df.columns:
            top_specs = ['InternalMedicine', 'Family/GeneralPractice', 'Surgery-General', 'Cardiology']
            df['medical_specialty'] = df['medical_specialty'].apply(lambda x: x if pd.isna(x) or x in top_specs else 'Other')
            
        return df

    def _fill_missing_and_binarize(self, df):
        """Dien Missing Values va binarize cot Target theo Liu (2024)"""
        df.fillna('Unknown', inplace=True)
        if 'readmitted' in df.columns:
            # Gộp <30 và >30 thành 1 (Có tái nhập viện), NO thành 0 (Không tái nhập viện)
            df['readmitted'] = df['readmitted'].apply(lambda x: 0 if x == 'NO' else 1)
        return df

    def transform(self, raw_df):
        """
        Hàm chính (Main method) để thực thi toàn bộ luồng làm sạch (Pipeline).
        Trả về một DataFrame đã sạch sẽ.
        """
        # Tránh ảnh hưởng trực tiếp đến dữ liệu gốc
        df = raw_df.copy()
        
        # Chạy pipeline các bước
        df = self._remove_duplicates(df)
        df = self._drop_unnecessary_columns(df)
        df = self._create_service_utilization(df)
        df = self._map_age(df)
        df = self._group_diagnoses(df)
        df = self._group_ids(df)
        df = self._fill_missing_and_binarize(df)
        
        return df

# ==========================================
# TEST HOẶC HƯỚNG DẪN SỬ DỤNG
# ==========================================
if __name__ == "__main__":
    # Đường dẫn đến file CSV
    DATA_PATH = r'F:\Midterm_Summer\diabetes+130-us+hospitals+for+years+1999-2008\diabetic_data.csv'
    
    # 1. Đọc dữ liệu thô
    print("Đang đọc dữ liệu thô...")
    df_raw = pd.read_csv(DATA_PATH, na_values='?', low_memory=False)
    
    # 2. Khởi tạo Object Cleaner
    cleaner = DiabeticDataCleaner()
    
    # 3. Chạy hàm transform để lấy DataFrame sạch
    print("Đang tiến hành làm sạch bằng class OOP...")
    df_clean = cleaner.transform(df_raw)
    
    # 4. Kiểm tra kết quả
    print(f"Kích thước sau khi làm sạch: {df_clean.shape}")
    print(df_clean.head())
    

    df_clean.to_csv(r'F:\Midterm_Summer\diabetes_cleaned_oop.csv', index=False)
