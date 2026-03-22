import streamlit as st
import pandas as pd
import joblib
import os

# 1. ตั้งค่าหน้าเว็บ
st.set_page_config(page_title="Music Hit Predictor", page_icon="🎵", layout="wide")

# 2. โหลดโมเดล (แก้ไข Path ให้หาไฟล์ที่วางอยู่คู่กับ app.py ทันที)
current_dir = os.path.dirname(__file__)
# แก้ไขบรรทัดนี้: ตัด 'model' ออก เพื่อให้หาไฟล์ music_hit_model.pkl เจอแน่นอน
model_path = os.path.join(current_dir, 'music_hit_model.pkl')

@st.cache_resource
def load_model():
    return joblib.load(model_path)

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"❌ ไม่พบไฟล์โมเดล! ระบบพยายามค้นหาที่: {model_path}\nกรุณาตรวจสอบว่าคุณได้อัปโหลดไฟล์ music_hit_model.pkl ขึ้น GitHub หรือยัง")
    st.stop()

# 3. ส่วนหัวของเว็บ
col_header1, col_header2 = st.columns([1, 8])
with col_header1:
    st.image("https://cdn-icons-png.flaticon.com/512/3844/3844724.png", width=80) 
with col_header2:
    st.title("Music Hit Predictor App")
    st.markdown("แอปพลิเคชันนี้ใช้ **Machine Learning** ทำนายโอกาสที่เพลงของคุณจะเป็น **'เพลงฮิต'** 🎧")

st.divider()

# 4. แถบด้านข้างสำหรับรับข้อมูล
st.sidebar.header("🎛️ ปรับแต่งคุณลักษณะดนตรี")
loudness = st.sidebar.slider("Loudness (ความดัง dB)", -60.0, 0.0, -10.0)
acousticness = st.sidebar.slider("Acousticness (ความเป็นอคูสติก)", 0.0, 1.0, 0.2)
energy = st.sidebar.slider("Energy (พลังงาน/ความหนักแน่น)", 0.0, 1.0, 0.5)
danceability = st.sidebar.slider("Danceability (ความน่าเต้น)", 0.0, 1.0, 0.8)

# 5. ส่วนประมวลผลและทำนาย
if st.sidebar.button("🔮 ทำนายผลเลย!"):
    input_data = pd.DataFrame([[
        loudness, acousticness, energy, danceability
    ]], columns=['Loudness', 'Acousticness', 'Energy', 'Danceability'])
    
    try:
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        st.subheader("🎹 สรุปข้อมูลเพลงของคุณ")
        met1, met2, met3, met4 = st.columns(4)
        met1.metric("Loudness", f"{loudness} dB")
        met2.metric("Acousticness", f"{acousticness:.2f}")
        met3.metric("Energy", f"{energy:.2f}")
        met4.metric("Danceability", f"{danceability:.2f}")
        
        st.divider()
        
        col_result, col_reason = st.columns(2)
        with col_result:
            st.subheader("📊 ผลการทำนาย")
            if prediction == 1:
                st.success(f"### 🎉 มีโอกาสเป็น 'เพลงฮิต' สูงมาก!\n\n**ความมั่นใจ: {prediction_proba[1]*100:.2f}%**")
                st.balloons()
            else:
                st.warning(f"### 📉 อาจจะ 'เฉพาะกลุ่มไปนิดนึง'\n\n**โอกาสฮิต: {prediction_proba[1]*100:.2f}%**")
                
        with col_reason:
            st.subheader("💡 ทำไมโมเดลถึงทายแบบนี้?")
            rf_model = model.named_steps['classifier']
            importances = rf_model.feature_importances_
            importance_dict = dict(zip(input_data.columns, importances))
            sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            
            for feature, imp in sorted_importance:
                st.write(f"**{feature}**")
                st.progress(float(imp))
                
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาด! {e}")

st.write("")
st.caption("⚠️ **Disclaimer:** ผลการทำนายมาจากโมเดล Machine Learning เพื่อการศึกษาเท่านั้น")