import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="Waste Predictive Model", page_icon="♻️", layout="wide")

# --------- ECO GREEN DESIGN ---------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e8f5e9, #f1f8e9, #ffffff);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #216b45 !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #d9f0df, #eff8ef);
    border-right: 1px solid #c5e3ce;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #cce5d2;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 4px 12px rgba(40,100,60,0.07);
}

[data-testid="stMetricValue"] {
    color: #23834f;
}

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, #43a66b, #176b43);
    color: white !important;
    border: none;
    border-radius: 14px;
    padding: 10px 18px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #145c38;
    color: white !important;
}

[data-testid="stDataFrame"] {
    border-radius: 15px;
    overflow: hidden;
}

div[data-baseweb="select"] > div {
    border-radius: 12px;
}

div[data-baseweb="input"] > div {
    border-radius: 12px;
}

hr {
    border-color: #cce5d2;
}
</style>
""", unsafe_allow_html=True)

st.title("♻️ Waste Predictive Model")
st.caption("ระบบบันทึก วิเคราะห์ และพยากรณ์ปริมาณขยะภายในโรงเรียน")

POINTS = ["โรงอาหาร", "ร้านค้าสวัสดิการ", "หน้าอาคารเรียนคลองเขม้า"]
TYPES = {"ขยะพลาสติก": "plastic", "ขวดน้ำพลาสติก": "bottle", "ขยะกระดาษ": "paper"}

if "records" not in st.session_state:
    st.session_state.records = pd.DataFrame(columns=["ครั้งที่", "วันที่", "จุดทิ้งขยะ", "plastic", "bottle", "paper"])

df = st.session_state.records
page = st.sidebar.radio("เมนูหลัก", ["ภาพรวม", "บันทึกข้อมูล", "นำเข้าข้อมูล", "วิเคราะห์และพยากรณ์", "คำแนะนำการจัดการ"])

if page == "ภาพรวม":
    st.subheader("ภาพรวมข้อมูลขยะ")
    if df.empty:
        st.info("ยังไม่มีข้อมูล เริ่มบันทึกได้ที่เมนูด้านซ้าย")
    else:
        total = df[["plastic", "bottle", "paper"]].sum()
        a, b, c = st.columns(3)
        a.metric("รายการบันทึก", len(df))
        b.metric("ปริมาณรวม", f"{total.sum():.2f}")
        c.metric("จุดเก็บข้อมูล", df["จุดทิ้งขยะ"].nunique())
        chart = pd.DataFrame({"ประเภทขยะ": ["ขยะพลาสติก", "ขวดน้ำพลาสติก", "ขยะกระดาษ"], "ปริมาณ": total.values})
        st.plotly_chart(px.bar(chart, x="ประเภทขยะ", y="ปริมาณ", title="ปริมาณขยะแต่ละประเภท"), use_container_width=True)
        st.dataframe(df, use_container_width=True)

elif page == "บันทึกข้อมูล":
    st.subheader("บันทึกปริมาณขยะ")
    with st.form("entry"):
        x, y = st.columns(2)
        round_no = x.number_input("ครั้งที่", min_value=1, value=max(1, len(df)+1), step=1)
        date = y.date_input("วันที่")
        point = st.selectbox("จุดเก็บข้อมูล", POINTS)
        st.write("กรอกปริมาณขยะ (ใช้หน่วยเดียวกับที่กำหนดในโครงงาน)")
        x, y, z = st.columns(3)
        plastic = x.number_input("ขยะพลาสติก", min_value=0.0, step=0.1)
        bottle = y.number_input("ขวดน้ำพลาสติก", min_value=0.0, step=0.1)
        paper = z.number_input("ขยะกระดาษ", min_value=0.0, step=0.1)
        save = st.form_submit_button("บันทึกข้อมูล", use_container_width=True)
    if save:
        row = pd.DataFrame([{"ครั้งที่": int(round_no), "วันที่": str(date), "จุดทิ้งขยะ": point,
                             "plastic": plastic, "bottle": bottle, "paper": paper}])
        st.session_state.records = pd.concat([df, row], ignore_index=True)
        st.success("บันทึกข้อมูลแล้ว")
        st.warning("รุ่นเริ่มต้นเก็บข้อมูลไว้ในเซสชันปัจจุบัน ควรดาวน์โหลด CSV สำรองก่อนปิดหน้าเว็บ")

elif page == "นำเข้าข้อมูล":
    st.subheader("นำเข้าข้อมูลจากไฟล์ CSV")
    st.write("ต้องมีคอลัมน์: ครั้งที่, วันที่, จุดทิ้งขยะ, plastic, bottle, paper")
    file = st.file_uploader("เลือกไฟล์ CSV", type=["csv"])
    if file:
        try:
            imported = pd.read_csv(file)
            required = ["ครั้งที่", "วันที่", "จุดทิ้งขยะ", "plastic", "bottle", "paper"]
            if not set(required).issubset(imported.columns):
                st.error("คอลัมน์ในไฟล์ไม่ครบตามที่กำหนด")
            else:
                st.dataframe(imported[required], use_container_width=True)
                if st.button("นำเข้าข้อมูล"):
                    st.session_state.records = pd.concat([df, imported[required]], ignore_index=True)
                    st.success("นำเข้าข้อมูลเรียบร้อย")
        except Exception as e:
            st.error(f"อ่านไฟล์ไม่สำเร็จ: {e}")
    if not df.empty:
        st.download_button("ดาวน์โหลดข้อมูลสำรอง CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           "waste_data_backup.csv", "text/csv", use_container_width=True)

elif page == "วิเคราะห์และพยากรณ์":
    st.subheader("วิเคราะห์และพยากรณ์")
    if len(df) < 2:
        st.info("ต้องมีข้อมูลอย่างน้อย 2 รายการก่อนจึงจะวิเคราะห์ได้")
    else:
        kind = st.selectbox("เลือกประเภทขยะ", list(TYPES))
        col = TYPES[kind]
        grouped = df.groupby("ครั้งที่", as_index=False)[col].mean().sort_values("ครั้งที่")
        st.plotly_chart(px.scatter(grouped, x="ครั้งที่", y=col, trendline="ols", title=f"แนวโน้ม{kind}"), use_container_width=True)
        model = LinearRegression().fit(grouped[["ครั้งที่"]], grouped[col])
        next_round = int(grouped["ครั้งที่"].max()) + 1
        pred = max(0, float(model.predict(pd.DataFrame({"ครั้งที่": [next_round]}))[0]))
        fitted = model.predict(grouped[["ครั้งที่"]])
        a, b, c = st.columns(3)
        a.metric(f"พยากรณ์ครั้งที่ {next_round}", f"{pred:.2f}")
        b.metric("R²", f"{r2_score(grouped[col], fitted):.3f}")
        c.metric("MAE", f"{mean_absolute_error(grouped[col], fitted):.3f}")
        st.warning("ผลพยากรณ์เป็นค่าประมาณจากข้อมูลที่ป้อน ควรเพิ่มข้อมูลและตรวจสอบความแม่นยำก่อนนำไปใช้จริง")

else:
    st.subheader("คำแนะนำการจัดการขยะ")
    st.markdown("""
    **ขยะพลาสติก:** ลดพลาสติกใช้ครั้งเดียว ใช้ภาชนะซ้ำ และแยกพลาสติกสะอาดเพื่อรีไซเคิล

    **ขวดน้ำพลาสติก:** พกขวดน้ำส่วนตัว เทน้ำออกก่อนแยก และรวบรวมส่งรีไซเคิล

    **ขยะกระดาษ:** ใช้กระดาษสองหน้า แยกกระดาษแห้งสะอาด และนำกลับมาใช้ใหม่

    **หลัก 3Rs:** Reduce (ลดการใช้), Reuse (ใช้ซ้ำ), Recycle (นำกลับมาใช้ใหม่)
    """)

st.sidebar.divider()
st.sidebar.caption("รุ่นต้นแบบสำหรับโครงงานโรงเรียน")
