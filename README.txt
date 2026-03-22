# 🎵 Music Hit Prediction Project (1950-Now)

โปรเจคนี้เป็นส่วนหนึ่งของวิชา ML Deployment โดยใช้ข้อมูลเพลงยอดนิยมกว่า 10,000 เพลงเพื่อวิเคราะห์และทำนายโอกาสที่เพลงจะเป็น "เพลงฮิต"

## 📌 วัตถุประสงค์ (Problem Definition)
เพื่อศึกษาว่าคุณลักษณะทางดนตรี (Audio Features) เช่น Danceability, Energy หรือ Tempo มีผลต่อความนิยมของเพลงในแต่ละยุคสมัยอย่างไร และสร้างโมเดลเพื่อทำนายความสำเร็จของเพลง

## 🛠️ โครงสร้างโปรเจค
- `data/`: เก็บชุดข้อมูลหลัก (CSV)
- `notebooks/`: ไฟล์สำหรับการวิเคราะห์ข้อมูล (EDA) และการทดลองโมเดล
- `src/`: Code สำหรับการทำ Preprocessing Pipeline และ Web App (Streamlit)
- `models/`: เก็บโมเดลที่ผ่านการ Train แล้วในรูปแบบ .pkl
- `requirements.txt`: รายการ Library ที่จำเป็นต้องใช้

## 🚀 วิธีการใช้งาน
1. ติดตั้ง Library: `pip install -r requirements.txt`
2. รัน App: `streamlit run src/app.py`

## 📊 ข้อมูลที่ใช้
ชุดข้อมูลจาก Spotify ประกอบด้วยเพลงตั้งแต่ปี 1950 - ปัจจุบัน โดยเน้น Features สำคัญ เช่น Acousticness, Valence และ Loudness