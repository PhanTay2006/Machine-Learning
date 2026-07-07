import streamlit as st
import pandas as pd
import time
from predict_pipeline import DiabeticPredictionPipeline

# Cấu hình giao diện Streamlit
st.set_page_config(page_title="Diabetic Readmission Predictor", page_icon="🏥", layout="wide")

# CSS để giao diện đẹp hơn
st.markdown("""
<style>
.stProgress > div > div > div > div {
    background-color: #f44336;
}
.big-font {
    font-size: 24px !important;
    font-weight: bold;
}
.result-box {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    margin-top: 20px;
}
.safe {
    background-color: #d4edda;
    color: #155724;
    border: 1px solid #c3e6cb;
}
.danger {
    background-color: #f8d7da;
    color: #721c24;
    border: 1px solid #f5c6cb;
}
</style>
""", unsafe_allow_html=True)

# Khởi tạo Pipeline (Load model 1 lần duy nhất để tối ưu tốc độ)
@st.cache_resource
def load_pipeline():
    return DiabeticPredictionPipeline()

pipeline = load_pipeline()

st.title("🏥 Dự đoán Nguy cơ Tái nhập viện của Bệnh nhân Tiểu đường")
st.markdown("Dựa trên thuật toán Học máy **XGBoost** với **SMOTE**, kết hợp phương pháp luận của *Liu et al. (2024)*.")
st.markdown("---")

# -----------------
# 1. BÊN TRÁI: NHẬP LIỆU (SIDEBAR)
# -----------------
st.sidebar.header("📋 Thông tin Bệnh nhân")

# Nút Auto-fill
if st.sidebar.button("🤖 Auto-fill Bệnh nhân rủi ro cao"):
    st.session_state['age'] = '[70-80)'
    st.session_state['gender'] = 'Female'
    st.session_state['time_in_hospital'] = 12
    st.session_state['num_medications'] = 45
    st.session_state['number_diagnoses'] = 9
    st.session_state['number_outpatient'] = 3
    st.session_state['number_emergency'] = 2
    st.session_state['number_inpatient'] = 4
    st.session_state['a1c'] = '>8'
    st.session_state['insulin'] = 'Up'
    st.session_state['change'] = 'Ch'
    st.session_state['diabetesMed'] = 'Yes'

# Form nhập liệu
with st.sidebar.form("patient_form"):
    age = st.selectbox("Độ tuổi", ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'], index=7 if 'age' not in st.session_state else ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'].index(st.session_state['age']))
    gender = st.radio("Giới tính", ['Male', 'Female'], index=1 if 'gender' in st.session_state and st.session_state['gender'] == 'Female' else 0)
    time_in_hospital = st.slider("Số ngày nằm viện", 1, 14, st.session_state.get('time_in_hospital', 5))
    num_medications = st.slider("Số lượng thuốc sử dụng", 1, 81, st.session_state.get('num_medications', 15))
    number_diagnoses = st.slider("Số lượng chẩn đoán", 1, 16, st.session_state.get('number_diagnoses', 5))
    
    st.markdown("---")
    st.markdown("**Lịch sử khám bệnh (Năm trước)**")
    number_outpatient = st.number_input("Số lần khám Ngoại trú", min_value=0, max_value=50, value=st.session_state.get('number_outpatient', 0))
    number_emergency = st.number_input("Số lần Cấp cứu", min_value=0, max_value=50, value=st.session_state.get('number_emergency', 0))
    number_inpatient = st.number_input("Số lần Nội trú", min_value=0, max_value=50, value=st.session_state.get('number_inpatient', 0))
    
    st.markdown("---")
    st.markdown("**Kết quả lâm sàng**")
    a1c = st.selectbox("Xét nghiệm A1C", ['None', 'Norm', '>7', '>8'], index=['None', 'Norm', '>7', '>8'].index(st.session_state.get('a1c', 'None')))
    insulin = st.selectbox("Mức Insulin", ['No', 'Steady', 'Up', 'Down'], index=['No', 'Steady', 'Up', 'Down'].index(st.session_state.get('insulin', 'No')))
    change = st.radio("Có thay đổi phác đồ không?", ['No', 'Ch'], index=['No', 'Ch'].index(st.session_state.get('change', 'No')))
    diabetesMed = st.radio("Có dùng thuốc tiểu đường?", ['No', 'Yes'], index=['No', 'Yes'].index(st.session_state.get('diabetesMed', 'Yes')))
    
    submit_button = st.form_submit_button("🔍 DỰ ĐOÁN NGUY CƠ", use_container_width=True)

# -----------------
# 2. BÊN PHẢI: XỬ LÝ & HIỂN THỊ KẾT QUẢ
# -----------------

if submit_button:
    # Gói dữ liệu nhập vào thành dictionary
    user_input = {
        'age': age,
        'gender': gender,
        'time_in_hospital': time_in_hospital,
        'num_medications': num_medications,
        'number_diagnoses': number_diagnoses,
        'number_outpatient': number_outpatient,
        'number_emergency': number_emergency,
        'number_inpatient': number_inpatient,
        'A1Cresult': a1c,
        'insulin': insulin,
        'change': change,
        'diabetesMed': diabetesMed
    }
    
    with st.spinner('Đang tính toán với mô hình AI (XGBoost)...'):
        time.sleep(1) # Tạo cảm giác AI đang xử lý
        prob = pipeline.predict(user_input)
        
        # Ngưỡng tốt nhất tìm được từ Bài 2
        THRESHOLD = 0.42
        
        st.subheader("📊 KẾT QUẢ DỰ ĐOÁN")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown(f"### Xác suất Tái nhập viện: **{prob * 100:.1f}%**")
            st.progress(float(prob))
            st.markdown(f"*Ngưỡng cảnh báo rủi ro cao: {THRESHOLD * 100}%*")
            
        with col2:
            if prob >= THRESHOLD:
                st.markdown("""
                <div class="result-box danger">
                    <h2 style="color: #721c24; margin: 0;">⚠️ NGUY CƠ CAO</h2>
                    <p style="margin: 5px 0 0 0;">Bệnh nhân có khả năng tái nhập viện trong 30 ngày. Yêu cầu lên kế hoạch xuất viện và theo dõi chặt chẽ.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-box safe">
                    <h2 style="color: #155724; margin: 0;">✅ AN TOÀN</h2>
                    <p style="margin: 5px 0 0 0;">Bệnh nhân có rủi ro thấp. Đủ điều kiện xuất viện theo phác đồ thông thường.</p>
                </div>
                """, unsafe_allow_html=True)
                
        # Phân tích các yếu tố chính
        st.markdown("---")
        st.markdown("### 🔍 Phân tích các yếu tố lâm sàng chính:")
        
        reasons = []
        if time_in_hospital > 7: reasons.append("Nằm viện khá lâu (> 7 ngày).")
        if num_medications > 20: reasons.append("Sử dụng lượng lớn thuốc trong quá trình điều trị.")
        if number_inpatient > 1: reasons.append("Bệnh nhân đã từng tái nhập viện nội trú nhiều lần trong năm qua.")
        if a1c == '>8': reasons.append("Chỉ số đường huyết (HbA1c) đang ở mức nguy hiểm (>8%).")
        
        # Kỹ thuật feature engineering
        med_intensity = num_medications / time_in_hospital
        if med_intensity > 4: reasons.append(f"Mức độ dùng thuốc cực kỳ dày đặc ({med_intensity:.1f} loại/ngày).")
        
        if reasons:
            for r in reasons:
                st.warning("- " + r)
        else:
            st.success("Không phát hiện yếu tố lâm sàng nào báo động.")

else:
    # Màn hình chờ mặc định
    st.info("👈 Vui lòng nhập thông tin bệnh nhân ở cột bên trái và bấm **'DỰ ĐOÁN NGUY CƠ'**.")
    st.markdown("---")
    st.markdown("**Hướng dẫn sử dụng nhanh:**")
    st.markdown("- Sử dụng nút **Auto-fill** để tự động điền một mẫu bệnh án có rủi ro cao.")
    st.markdown("- Mô hình sẽ tự động trích xuất các đặc trưng và báo cáo xác suất nhập viện.")
