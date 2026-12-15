import io
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ------------------------------------------------------------
# Waste Predictive Model - single-file Streamlit application
# ------------------------------------------------------------
st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOCATIONS = ["โรงอาหาร", "หน้าอาคารคลองเขม้า", "ร้านค้าสวัสดิการ"]
WASTES = ["ขยะพลาสติก", "ขวดน้ำพลาสติก", "ขยะกระดาษ"]
COLUMNS = ["ครั้งที่", "วันที่", "จุดทิ้งขยะ", "ประเภทขยะ", "ปริมาณ (กก.)"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Kanit:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] {font-family:'Kanit',sans-serif;}
.stApp {background:linear-gradient(135deg,#f7fcf8 0%,#eef8f0 55%,#e8f4eb 100%);color:#203b2d;}
section[data-testid="stSidebar"] {background:#e4f2e7;border-right:1px solid #c8dfce;}
section[data-testid="stSidebar"] * {color:#244b35;}
div[data-testid="stMetric"] {background:#ffffff;border:1px solid #d5e9d9;padding:16px;border-radius:16px;box-shadow:0 2px 10px rgba(36,75,53,.06);}
.stButton>button {border-radius:12px;font-weight:600;background:#dff1e3;color:#24583a;border:1px solid #b8d9c0;}
.stButton>button:hover {background:#cce8d2;color:#17472c;border-color:#8fc49b;}
h1,h2,h3 {color:#286342;}
[data-testid="stDataFrame"], [data-testid="stTable"] {background:#fff;border-radius:12px;}
</style>
""", unsafe_allow_html=True)

st.title("♻️ Waste Predictive Model")
st.caption("ระบบบันทึก วิเคราะห์ และพยากรณ์ปริมาณขยะภายในโรงเรียน")

def empty_data():
    return pd.DataFrame(columns=COLUMNS)

def normalize_date(value):
    try:
        d = pd.to_datetime(value, errors="coerce")
        if pd.isna(d):
            return date.today().isoformat()
        if d.year > 2400:
            d = d.replace(year=d.year - 543)
        return d.date().isoformat()
    except Exception:
        return date.today().isoformat()

def clean_frame(df):
    if df is None or df.empty:
        return empty_data()
    x = df.copy()
    aliases = {
        "รอบ": "ครั้งที่", "ครั้ง": "ครั้งที่", "วันที่บันทึก": "วันที่",
        "สถานที่": "จุดทิ้งขยะ", "จุดทิ้ง": "จุดทิ้งขยะ",
        "ชนิดขยะ": "ประเภทขยะ", "ประเภท": "ประเภทขยะ",
        "น้ำหนัก": "ปริมาณ (กก.)", "ปริมาณ": "ปริมาณ (กก.)",
        "kg": "ปริมาณ (กก.)", "กิโลกรัม": "ปริมาณ (กก.)"
    }
    x.columns = [str(c).strip() for c in x.columns]
    x = x.rename(columns={c: aliases.get(c.lower(), aliases.get(c, c)) for c in x.columns})
    if "ประเภทขยะ" not in x.columns:
        x["ประเภทขยะ"] = "ขยะพลาสติก"
    if "จุดทิ้งขยะ" not in x.columns:
        x["จุดทิ้งขยะ"] = LOCATIONS[0]
    if "ครั้งที่" not in x.columns:
        x["ครั้งที่"] = np.arange(1, len(x) + 1)
    if "วันที่" not in x.columns:
        x["วันที่"] = date.today().isoformat()
    if "ปริมาณ (กก.)" not in x.columns:
        candidates = [c for c in x.columns if c not in COLUMNS]
        if candidates:
            x["ปริมาณ (กก.)"] = x[candidates[0]]
        else:
            x["ปริมาณ (กก.)"] = np.nan
    x["ครั้งที่"] = pd.to_numeric(x["ครั้งที่"], errors="coerce")
    x["ปริมาณ (กก.)"] = pd.to_numeric(
        x["ปริมาณ (กก.)"].astype(str).str.replace(",", "", regex=False)
        .str.replace("กก.", "", regex=False).str.strip(), errors="coerce"
    )
    x["วันที่"] = x["วันที่"].apply(normalize_date)
    x["จุดทิ้งขยะ"] = x["จุดทิ้งขยะ"].astype(str).str.strip()
    x["ประเภทขยะ"] = x["ประเภทขยะ"].astype(str).str.strip()
    x = x[x["ปริมาณ (กก.)"].notna() & (x["ปริมาณ (กก.)"] >= 0)]
    x["ครั้งที่"] = x["ครั้งที่"].fillna(1).astype(int)
    return x[COLUMNS].reset_index(drop=True)

def read_upload(file):
    name = file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        # รองรับทั้งตารางแนวยาว (มีคอลัมน์จุดทิ้ง/ประเภทขยะ)
        # และตารางแนวกว้างที่มีหัวตาราง 2 ชั้นแบบไฟล์ตัวอย่าง
        raw = pd.read_excel(file, header=None)
        raw = raw.dropna(how="all")
        if raw.empty:
            raise ValueError("ไม่พบข้อมูลในไฟล์ Excel")

        def norm_cell(v):
            if pd.isna(v):
                return ""
            return re.sub(r"\s+", "", str(v)).strip()

        # ค้นหาแถวหัวข้อประเภทขยะและแถวหัวข้อจุดทิ้งใน 12 แถวแรก
        waste_row = None
        location_row = None
        for ridx in range(min(12, len(raw))):
            vals = [norm_cell(v) for v in raw.iloc[ridx].tolist()]
            waste_hits = sum(any(k in v for k in ["ขยะพลาสติก", "ขวดน้ำพลาสติก", "ขยะกระดาษ"]) for v in vals)
            location_hits = sum(any(k in v for k in ["โรงอาหาร", "หน้าอาคาร", "ร้านค้า", "ร้านสวัสดิการ"]) for v in vals)
            if waste_hits >= 2 and waste_row is None:
                waste_row = ridx
            if location_hits >= 2 and location_row is None:
                location_row = ridx

        if waste_row is not None and location_row is not None and waste_row != location_row:
            # เติมหัวข้อที่ Excel เว้นว่างไว้เพราะมีการ merge cell
            top = raw.iloc[waste_row].ffill()
            bottom = raw.iloc[location_row]
            header_start = min(waste_row, location_row)
            data_start = max(waste_row, location_row) + 1
            records = []
            for ridx in range(data_start, len(raw)):
                row = raw.iloc[ridx]
                round_value = pd.to_numeric(row.iloc[0], errors="coerce")
                if pd.isna(round_value):
                    continue
                for cidx in range(1, len(raw.columns)):
                    waste_name = norm_cell(top.iloc[cidx])
                    loc_name = norm_cell(bottom.iloc[cidx])
                    waste = next((w for w in WASTES if norm_cell(w) in waste_name), None)
                    location = next((loc for loc in LOCATIONS if norm_cell(loc) in loc_name or
                                     (loc == "หน้าอาคารคลองเขม้า" and "หน้าอาคาร" in loc_name) or
                                     (loc == "ร้านค้าสวัสดิการ" and ("ร้านค้า" in loc_name or "ร้านสวัสดิการ" in loc_name))), None)
                    if waste is None or location is None:
                        continue
                    amount = pd.to_numeric(
                        str(row.iloc[cidx]).replace(",", "").replace("กก.", "").strip(),
                        errors="coerce"
                    )
                    if pd.isna(amount):
                        continue
                    records.append({
                        "ครั้งที่": int(round_value),
                        "วันที่": date.today().isoformat(),
                        "จุดทิ้งขยะ": location,
                        "ประเภทขยะ": waste,
                        "ปริมาณ (กก.)": float(amount)
                    })
            if not records:
                raise ValueError("พบหัวตารางแบบแบ่งกลุ่ม แต่ยังอ่านค่าตัวเลขไม่ได้ กรุณาตรวจสอบตำแหน่งแถวหัวตารางใน Excel")
            result = clean_frame(pd.DataFrame(records))
            return result, f"อ่าน Excel แบบหัวตาราง 2 ชั้นได้ {len(result)} รายการ"

        # ทางเลือก: ไฟล์ Excel แบบตารางมาตรฐานที่มีชื่อคอลัมน์ในแถวแรก
        file.seek(0)
        flat = pd.read_excel(file)
        result = clean_frame(flat)
        if result.empty:
            raise ValueError("ไม่พบข้อมูลที่มีปริมาณตัวเลขใน Excel")
        return result, f"อ่านไฟล์ Excel ได้ {len(result)} รายการ"
    if name.endswith(".csv"):
        raw = pd.read_csv(file)
        return clean_frame(raw), "อ่านไฟล์ CSV แล้ว"
    if name.endswith(".pdf"):
        try:
            import pdfplumber
        except Exception:
            raise ValueError("ยังไม่ได้ติดตั้ง pdfplumber สำหรับอ่าน PDF")
        frames = []
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                for table in (page.extract_tables() or []):
                    if table and len(table) > 1:
                        frames.append(pd.DataFrame(table[1:], columns=table[0]))
        if not frames:
            raise ValueError("ไม่พบตารางที่อ่านข้อความได้ใน PDF")
        return clean_frame(pd.concat(frames, ignore_index=True)), "อ่านข้อความตารางจาก PDF แล้ว"
    if name.endswith((".png", ".jpg", ".jpeg")):
        try:
            from PIL import Image, ImageOps, ImageEnhance
            import pytesseract
        except Exception:
            raise ValueError("ต้องติดตั้ง Pillow และ pytesseract พร้อม Tesseract OCR ก่อน")
        image = Image.open(file).convert("RGB")
        # อ่านตัวเลขแยกทีละช่อง สำหรับตาราง 20 รอบ x 9 คอลัมน์ตามภาพตัวอย่าง
        w, h = image.size
        x_marks = [0, 142, 296, 445, 606, 751, 903, 1067, 1210, 1377, 1533]
        x_marks = [round(v / 1536 * w) for v in x_marks]
        y_top, y_bottom = round(145 / 1131 * h), round(1081 / 1131 * h)
        y_marks = [round(y_top + (y_bottom-y_top) * i / 20) for i in range(21)]
        locs = [LOCATIONS[0], LOCATIONS[1], LOCATIONS[2]] * 3
        wastes = [WASTES[0]] * 3 + [WASTES[1]] * 3 + [WASTES[2]] * 3
        rows, missing = [], []
        for r in range(20):
            for c in range(9):
                left, right = x_marks[c+1] + 4, x_marks[c+2] - 4
                top, bottom = y_marks[r] + 3, y_marks[r+1] - 3
                cell = image.crop((left, top, right, bottom)).convert("L")
                cell = ImageOps.autocontrast(cell)
                cell = ImageEnhance.Contrast(cell).enhance(1.5)
                cell = cell.resize((cell.width * 3, cell.height * 3))
                raw = pytesseract.image_to_string(
                    cell, config="--psm 7 -c tessedit_char_whitelist=0123456789.,"
                ).strip().replace(" ", "")
                match = re.search(r"\\d+(?:[.,]\\d+)?", raw)
                if not match:
                    missing.append((r + 1, c + 1))
                    continue
                rows.append({
                    "ครั้งที่": r + 1,
                    "วันที่": date.today().isoformat(),
                    "จุดทิ้งขยะ": locs[c],
                    "ประเภทขยะ": wastes[c],
                    "ปริมาณ (กก.)": float(match.group(0).replace(",", "."))
                })
        if not rows:
            raise ValueError("ไม่สามารถอ่านตัวเลขจากช่องตารางได้ กรุณาใช้ภาพที่คมชัดและถ่ายตรงจากด้านหน้า")
        message = f"อ่านได้ {len(rows)} จาก 180 ช่อง"
        if missing:
            message += f" ยังอ่านไม่ชัด {len(missing)} ช่อง"
        return clean_frame(pd.DataFrame(rows)), message + " กรุณาตรวจสอบข้อมูลก่อนยืนยันนำเข้า"
    raise ValueError("รองรับไฟล์ XLSX, XLS, CSV, PDF, PNG, JPG และ JPEG")

if "data" not in st.session_state:
    st.session_state.data = empty_data()

pages = [
    "ภาพรวม", "บันทึกข้อมูล", "นำเข้าข้อมูล", "วิเคราะห์และพยากรณ์", "คำแนะนำการจัดการ"
]
page = st.sidebar.radio("เมนูหลัก", pages)
st.sidebar.markdown("---")
st.sidebar.caption("หน่วยปริมาณขยะ: กิโลกรัม (กก.)")
st.sidebar.caption(f"ข้อมูลปัจจุบัน {len(st.session_state.data)} รายการ")

df = st.session_state.data.copy()

if page == "ภาพรวม":
    st.header("📊 ภาพรวมข้อมูลขยะ")
    if df.empty:
        st.info("ยังไม่มีข้อมูล เริ่มบันทึกหรือนำเข้าไฟล์ได้จากเมนูด้านซ้าย")
    else:
        a, b, c, d = st.columns(4)
        a.metric("ปริมาณขยะรวม", f"{df['ปริมาณ (กก.)'].sum():,.2f} กก.")
        b.metric("จำนวนรายการ", f"{len(df):,}")
        c.metric("จุดทิ้งขยะ", df["จุดทิ้งขยะ"].nunique())
        d.metric("ประเภทขยะ", df["ประเภทขยะ"].nunique())
        by_waste = df.groupby("ประเภทขยะ", as_index=False)["ปริมาณ (กก.)"].sum()
        by_loc = df.groupby("จุดทิ้งขยะ", as_index=False)["ปริมาณ (กก.)"].sum()
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("ปริมาณตามประเภทขยะ")
            st.plotly_chart(px.bar(by_waste, x="ประเภทขยะ", y="ปริมาณ (กก.)",
                                   color="ประเภทขยะ", text_auto=".2f"), use_container_width=True)
        with col2:
            st.subheader("ปริมาณตามจุดทิ้งขยะ")
            st.plotly_chart(px.bar(by_loc, x="จุดทิ้งขยะ", y="ปริมาณ (กก.)",
                                   color="จุดทิ้งขยะ", text_auto=".2f"), use_container_width=True)
        st.subheader("ข้อมูลล่าสุด")
        st.dataframe(df.sort_values("ครั้งที่", ascending=False), use_container_width=True, hide_index=True)

elif page == "บันทึกข้อมูล":
    st.header("✍️ บันทึกข้อมูลขยะ")
    with st.form("entry_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            round_no = st.number_input("ครั้งที่", min_value=1, max_value=10000, value=int(df["ครั้งที่"].max() + 1) if not df.empty else 1)
            record_date = st.date_input("วันที่", value=date.today())
            location = st.selectbox("จุดทิ้งขยะ", LOCATIONS)
        with c2:
            waste = st.selectbox("ประเภทขยะ", WASTES)
            amount = st.number_input("ปริมาณ (กก.)", min_value=0.0, value=0.0, step=0.1)
        submitted = st.form_submit_button("บันทึกข้อมูล", use_container_width=True)
    if submitted:
        new = pd.DataFrame([{
            "ครั้งที่": round_no, "วันที่": record_date.isoformat(),
            "จุดทิ้งขยะ": location, "ประเภทขยะ": waste, "ปริมาณ (กก.)": amount
        }])
        st.session_state.data = pd.concat([df, new], ignore_index=True)
        st.success("บันทึกข้อมูลเรียบร้อยแล้ว")
    if not st.session_state.data.empty:
        st.subheader("จัดการข้อมูล")
        edited = st.data_editor(st.session_state.data, num_rows="dynamic", use_container_width=True, key="editor")
        if st.button("บันทึกการแก้ไขตาราง"):
            st.session_state.data = clean_frame(edited)
            st.success("ปรับปรุงข้อมูลแล้ว")

elif page == "นำเข้าข้อมูล":
    st.header("📥 นำเข้าข้อมูล")
    st.write("เลือกไฟล์ Excel, CSV, PDF หรือรูปภาพตาราง PNG/JPG")
    uploaded = st.file_uploader("เลือกไฟล์", type=["xlsx", "xls", "csv", "pdf", "png", "jpg", "jpeg"])
    mode = st.radio("วิธีนำเข้าข้อมูล", ["เพิ่มต่อจากข้อมูลเดิม", "แทนที่ข้อมูลเดิม"], horizontal=True)
    if uploaded is not None and st.button("อ่านและแสดงตัวอย่างข้อมูล", type="primary"):
        try:
            imported, message = read_upload(uploaded)
            st.session_state.import_preview = imported
            st.session_state.import_mode = mode
            st.success(message)
        except Exception as exc:
            st.error(str(exc))
    if "import_preview" in st.session_state:
        preview = st.session_state.import_preview
        st.subheader(f"ตัวอย่างข้อมูลที่อ่านได้ ({len(preview)} รายการ)")
        st.dataframe(preview, use_container_width=True, hide_index=True)
        st.warning("โปรดตรวจสอบวันที่ จุดทิ้ง ประเภทขยะ และปริมาณให้ถูกต้องก่อนยืนยัน โดยเฉพาะข้อมูลที่อ่านจากภาพหรือ PDF")
        if st.button("ยืนยันนำเข้าข้อมูล", type="primary"):
            if st.session_state.import_mode == "แทนที่ข้อมูลเดิม":
                st.session_state.data = clean_frame(preview)
            else:
                st.session_state.data = clean_frame(pd.concat([st.session_state.data, preview], ignore_index=True))
            del st.session_state.import_preview
            st.success("นำเข้าข้อมูลเรียบร้อยแล้ว")

elif page == "วิเคราะห์และพยากรณ์":
    st.header("🔮 วิเคราะห์และพยากรณ์")
    if len(df) < 2:
        st.info("ต้องมีข้อมูลอย่างน้อย 2 รายการจึงจะเริ่มพยากรณ์ได้")
    else:
        selected_waste = st.selectbox("เลือกประเภทขยะ", ["ทั้งหมด"] + WASTES)
        selected_loc = st.selectbox("เลือกจุดทิ้งขยะ", ["ทั้งหมด"] + LOCATIONS)
        subset = df.copy()
        if selected_waste != "ทั้งหมด":
            subset = subset[subset["ประเภทขยะ"] == selected_waste]
        if selected_loc != "ทั้งหมด":
            subset = subset[subset["จุดทิ้งขยะ"] == selected_loc]
        if len(subset) < 2:
            st.warning("ข้อมูลที่เลือกมีน้อยเกินไปสำหรับการพยากรณ์")
        else:
            grouped = subset.groupby("ครั้งที่", as_index=False)["ปริมาณ (กก.)"].mean().sort_values("ครั้งที่")
            model = LinearRegression()
            X = grouped[["ครั้งที่"]]
            y = grouped["ปริมาณ (กก.)"]
            model.fit(X, y)
            next_round = int(grouped["ครั้งที่"].max()) + 1
            prediction = max(0.0, float(model.predict(pd.DataFrame({"ครั้งที่": [next_round]}))[0]))
            fitted = model.predict(X)
            mae = mean_absolute_error(y, fitted)
            a, b, c = st.columns(3)
            a.metric("คาดการณ์ครั้งถัดไป", f"{prediction:.2f} กก.")
            b.metric("ค่าคลาดเคลื่อนเฉลี่ย (MAE)", f"{mae:.2f} กก.")
            c.metric("จำนวนรอบที่ใช้", f"{len(grouped)}")
            future = pd.DataFrame({"ครั้งที่": [next_round], "ปริมาณ (กก.)": [prediction], "ประเภท": ["ค่าพยากรณ์"]})
            hist = grouped.copy()
            hist["ประเภท"] = "ข้อมูลจริง"
            chart = pd.concat([hist, future], ignore_index=True)
            st.plotly_chart(px.line(chart, x="ครั้งที่", y="ปริมาณ (กก.)", color="ประเภท",
                                    markers=True, title="แนวโน้มและค่าพยากรณ์"), use_container_width=True)
            st.caption("การพยากรณ์ใช้ Linear Regression จากข้อมูลที่มี ผลเป็นค่าประมาณ ไม่ใช่ค่าที่รับประกัน")

else:
    st.header("🌱 คำแนะนำการจัดการขยะ")
    tips = {
        "ขยะพลาสติก": ["ลดการใช้พลาสติกแบบใช้ครั้งเดียว", "แยกพลาสติกที่สะอาดเพื่อส่งรีไซเคิล", "ส่งเสริมการใช้ภาชนะส่วนตัว"],
        "ขวดน้ำพลาสติก": ["เทน้ำออกและบีบขวดก่อนทิ้ง", "แยกฝาขวดและฉลากตามแนวทางของโรงเรียน", "จัดจุดรับคืนขวดเพื่อรีไซเคิล"],
        "ขยะกระดาษ": ["ใช้กระดาษให้ครบทั้งสองหน้า", "แยกกระดาษแห้งออกจากขยะเปียก", "รวบรวมกระดาษเพื่อนำกลับมาใช้หรือรีไซเคิล"]
    }
    for waste, items in tips.items():
        with st.expander(waste, expanded=True):
            for tip in items:
                st.markdown(f"- {tip}")
    if not df.empty:
        st.subheader("ข้อสังเกตจากข้อมูล")
        totals = df.groupby("ประเภทขยะ")["ปริมาณ (กก.)"].sum().sort_values(ascending=False)
        st.write(f"ประเภทขยะที่มีปริมาณรวมสูงสุดคือ **{totals.index[0]}** ({totals.iloc[0]:,.2f} กก.)")

st.sidebar.markdown("---")
st.sidebar.subheader("📤 ส่งออกข้อมูล")
if not st.session_state.data.empty:
    csv_bytes = st.session_state.data.to_csv(index=False).encode("utf-8-sig")
    st.sidebar.download_button("ดาวน์โหลด CSV", csv_bytes, "waste_data.csv", "text/csv", use_container_width=True)
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=landscape(A4))
        styles = getSampleStyleSheet()
        content = [Paragraph("Waste Predictive Model - Report", styles["Title"]), Spacer(1, 12)]
        table_data = [COLUMNS] + st.session_state.data[COLUMNS].astype(str).values.tolist()
        table = Table(table_data, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#174b36")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#eaf5ee")]),
            ("FONTSIZE", (0,0), (-1,-1), 8),
        ]))
        content.append(table)
        doc.build(content)
        st.sidebar.download_button("ดาวน์โหลด PDF", pdf_buffer.getvalue(), "waste_report.pdf", "application/pdf", use_container_width=True)
    except Exception:
        st.sidebar.caption("หากส่งออก PDF ไม่ได้ ให้ติดตั้ง reportlab ใน requirements.txt")
else:
    st.sidebar.caption("เพิ่มข้อมูลก่อนจึงจะส่งออกได้")
