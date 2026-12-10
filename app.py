import io
import re
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    from PIL import Image
    import pytesseract
    OCR_OK = True
except Exception:
    Image = None
    pytesseract = None
    OCR_OK = False

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    PDF_OK = True
except Exception:
    PDF_OK = False

st.set_page_config(page_title="Waste Predictive Model", page_icon="♻️", layout="wide")

LOCATIONS = ["โรงอาหาร", "หน้าอาคารคลองเขม้า", "ร้านสวัสดิการ"]
WASTES = ["ขยะพลาสติก", "ขวดน้ำพลาสติก", "ขยะกระดาษ"]


def txt(x):
    return "" if pd.isna(x) else str(x).strip().lower()


def find_col(cols, words):
    for word in words:
        for col in cols:
            if txt(word) == txt(col) or txt(word) in txt(col):
                return col
    return None


def fix_date(value):
    if pd.isna(value) or str(value).strip() == "":
        return pd.NaT
    d = pd.to_datetime(value, errors="coerce", dayfirst=True)
    if pd.isna(d):
        return pd.NaT
    if d.year > 2400:
        d = d.replace(year=d.year - 543)
    return d



def fix_location(value):
    s = txt(value)
    if "โรงอาหาร" in s or "canteen" in s:
        return "โรงอาหาร"
    if "คลองเขม้า" in s or "หน้าอาคาร" in s:
        return "หน้าอาคารคลองเขม้า"
    if "สวัสดิการ" in s or "welfare" in s:
        return "ร้านสวัสดิการ"
    return str(value).strip() if s else ""
def fix_waste_type(value):
    s = txt(value)
    # ตรวจคำว่า "ขวด" ก่อน "พลาสติก" เพื่อไม่ให้ขวดน้ำถูกจัดเป็นพลาสติกทั่วไป
    if "ขวด" in s or "bottle" in s:
        return "ขวดน้ำพลาสติก"
    if "plastic" in s or "พลาสติก" in s:
        return "ขยะพลาสติก"
    if "paper" in s or "กระดาษ" in s:
        return "ขยะกระดาษ"
    return str(value).strip() if s else ""


def clean_data(df):
    for c in ["ครั้งที่", "วันที่", "จุดทิ้ง", "ประเภทขยะ", "ปริมาณ (kg)"]:
        if c not in df.columns:
            df[c] = np.nan
    df = df[["ครั้งที่", "วันที่", "จุดทิ้ง", "ประเภทขยะ", "ปริมาณ (kg)"]].copy()
    df["วันที่"] = df["วันที่"].apply(fix_date)
    df["จุดทิ้ง"] = df["จุดทิ้ง"].apply(fix_location)
    df["ประเภทขยะ"] = df["ประเภทขยะ"].apply(fix_waste_type)
    df["ปริมาณ (kg)"] = pd.to_numeric(df["ปริมาณ (kg)"], errors="coerce")
    df = df.dropna(subset=["ปริมาณ (kg)"])
    df = df[df["จุดทิ้ง"].astype(str).str.len() > 0]
    df = df[df["ประเภทขยะ"].isin(WASTES)]
    df["ครั้งที่"] = df["ครั้งที่"].fillna("ไม่ระบุ").astype(str).str.replace(r"\.0$", "", regex=True)
    return df.reset_index(drop=True)


def parse_excel(file):
    book = pd.ExcelFile(file)
    all_rows = []
    date_lookup = {}

    # Read the full wide-format sheet: first row is waste headings,
    # second row contains the three locations for each waste category.
    for sheet in book.sheet_names:
        raw = pd.read_excel(book, sheet_name=sheet, header=None)
        if sheet.strip().lower() == "sheet1" and raw.shape[1] >= 10:
            for r in range(2, len(raw)):
                round_no = raw.iloc[r, 0]
                if pd.isna(round_no):
                    continue
                for c in range(1, min(10, raw.shape[1])):
                    location = fix_location(raw.iloc[1, c])
                    waste_index = (c - 1) // 3
                    if location and waste_index < 3:
                        quantity = pd.to_numeric(raw.iloc[r, c], errors="coerce")
                        if pd.notna(quantity):
                            all_rows.append({
                                "ครั้งที่": round_no, "วันที่": pd.NaT,
                                "จุดทิ้ง": location, "ประเภทขยะ": WASTES[waste_index],
                                "ปริมาณ (kg)": float(quantity)
                            })

        # Find dates in a second, long-format sheet where available.
        regular = pd.read_excel(book, sheet_name=sheet)
        round_col = find_col(regular.columns, ["ครั้งที่", "รอบ", "round"])
        date_col = find_col(regular.columns, ["วันที่", "date"])
        if round_col is not None and date_col is not None:
            temp = regular.copy()
            temp["_round"] = temp[round_col].ffill()
            temp["_date"] = temp[date_col].apply(fix_date)
            for _, row in temp.dropna(subset=["_round", "_date"]).iterrows():
                date_lookup[str(row["_round"]).replace(".0", "").strip()] = row["_date"]

    if not all_rows:
        # Fallback for a regular long-format workbook.
        for sheet in book.sheet_names:
            frame = pd.read_excel(book, sheet_name=sheet)
            cols = frame.columns
            r = find_col(cols, ["ครั้งที่", "รอบ", "round"])
            d = find_col(cols, ["วันที่", "date"])
            loc = find_col(cols, ["จุดทิ้ง", "สถานที่", "location"])
            p = find_col(cols, ["plastic", "พลาสติก"])
            b = find_col(cols, ["ขวด", "bottle"])
            pa = find_col(cols, ["กระดาษ", "paper"])
            if loc is None:
                continue
            for _, row in frame.iterrows():
                location = fix_location(row[loc])
                if not location:
                    continue
                for col, waste in [(p, WASTES[0]), (b, WASTES[1]), (pa, WASTES[2])]:
                    if col is not None:
                        q = pd.to_numeric(row[col], errors="coerce")
                        if pd.notna(q):
                            all_rows.append({
                                "ครั้งที่": row[r] if r else "ไม่ระบุ",
                                "วันที่": fix_date(row[d]) if d else pd.NaT,
                                "จุดทิ้ง": location, "ประเภทขยะ": waste,
                                "ปริมาณ (kg)": float(q)
                            })

    data = clean_data(pd.DataFrame(all_rows))
    if date_lookup and not data.empty:
        def map_date(row):
            key = str(row["ครั้งที่"]).replace(".0", "").strip()
            return date_lookup.get(key, row["วันที่"])
        data["วันที่"] = data.apply(map_date, axis=1)
    return data


def parse_csv(file):
    frame = pd.read_csv(file)
    cols = frame.columns
    r = find_col(cols, ["ครั้งที่", "รอบ", "round"])
    d = find_col(cols, ["วันที่", "date"])
    loc = find_col(cols, ["จุดทิ้ง", "สถานที่", "location"])
    p = find_col(cols, ["plastic", "พลาสติก"])
    b = find_col(cols, ["ขวด", "bottle"])
    pa = find_col(cols, ["กระดาษ", "paper"])
    rows = []
    if loc is None:
        raise ValueError("ไม่พบคอลัมน์จุดทิ้ง")
    for _, row in frame.iterrows():
        for col, waste in [(p, WASTES[0]), (b, WASTES[1]), (pa, WASTES[2])]:
            if col is not None:
                q = pd.to_numeric(row[col], errors="coerce")
                if pd.notna(q):
                    rows.append({"ครั้งที่": row[r] if r else "ไม่ระบุ",
                                 "วันที่": fix_date(row[d]) if d else pd.NaT,
                                 "จุดทิ้ง": row[loc], "ประเภทขยะ": waste,
                                 "ปริมาณ (kg)": q})
    return clean_data(pd.DataFrame(rows))

def parse_pdf(file):
    if pdfplumber is None:
        raise ValueError("ไม่มี pdfplumber ในระบบ กรุณาเพิ่ม pdfplumber ใน requirements.txt")
    rows = []
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                if not table or len(table) < 2:
                    continue
                header = [str(x or "").strip() for x in table[0]]
                frame = pd.DataFrame(table[1:], columns=header)
                cols = frame.columns
                r = find_col(cols, ["ครั้งที่", "รอบ", "round"])
                d = find_col(cols, ["วันที่", "date"])
                loc = find_col(cols, ["จุดทิ้ง", "สถานที่", "location"])
                p = find_col(cols, ["plastic", "พลาสติก"])
                b = find_col(cols, ["ขวด", "bottle"])
                pa = find_col(cols, ["กระดาษ", "paper"])
                if loc is None:
                    continue
                for _, row in frame.iterrows():
                    for col, waste in [(p, WASTES[0]), (b, WASTES[1]), (pa, WASTES[2])]:
                        if col is not None:
                            q = pd.to_numeric(row[col], errors="coerce")
                            if pd.notna(q):
                                rows.append({"ครั้งที่": row[r] if r else "ไม่ระบุ",
                                             "วันที่": fix_date(row[d]) if d else pd.NaT,
                                             "จุดทิ้ง": row[loc], "ประเภทขยะ": waste,
                                             "ปริมาณ (kg)": q})
    if not rows:
        raise ValueError("ไม่พบตารางข้อมูลใน PDF หรือ PDF เป็นภาพสแกน")
    return clean_data(pd.DataFrame(rows))


def parse_image(file):
    """อ่านข้อความจากภาพตาราง โดยคาดว่าแต่ละแถวมีจุดทิ้งและประเภทขยะอยู่ในแถวเดียวกัน"""
    if not OCR_OK:
        raise ValueError("ระบบอ่านภาพยังไม่พร้อม กรุณาตรวจสอบ requirements.txt และ packages.txt")

    image = Image.open(file).convert("RGB")
    try:
        raw_text = pytesseract.image_to_string(image, lang="tha+eng", config="--psm 6")
    except Exception as exc:
        raise ValueError("อ่านภาพไม่สำเร็จ กรุณาตรวจสอบว่าติดตั้ง Tesseract ภาษาไทยแล้ว: " + str(exc))

    rows = []
    for line in raw_text.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        location = fix_location(line)
        if location not in LOCATIONS:
            continue

        # ตรวจประเภทขยะ โดยตรวจคำว่า 'ขวด' ก่อนคำว่า 'พลาสติก'
        waste = None
        lower_line = line.lower()
        if "ขวด" in line or "bottle" in lower_line:
            waste = WASTES[1]
        elif "กระดาษ" in line or "paper" in lower_line:
            waste = WASTES[2]
        elif "พลาสติก" in line or "plastic" in lower_line:
            waste = WASTES[0]
        if waste is None:
            continue

        numbers = re.findall(r"(?<![A-Za-z])\d+(?:[.,]\d+)?", line)
        if not numbers:
            continue
        quantity = pd.to_numeric(numbers[-1].replace(",", "."), errors="coerce")
        if pd.isna(quantity):
            continue

        round_match = re.search(r"(?:ครั้งที่|ครั้ง|รอบ)\s*[:：]?\s*(\d+)", line)
        round_no = round_match.group(1) if round_match else "ไม่ระบุ"
        date_match = re.search(r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", line)
        date_value = fix_date(date_match.group(1)) if date_match else pd.NaT
        rows.append({
            "ครั้งที่": round_no, "วันที่": date_value,
            "จุดทิ้ง": location, "ประเภทขยะ": waste,
            "ปริมาณ (kg)": float(quantity)
        })

    if not rows:
        raise ValueError("อ่านข้อความจากภาพได้ แต่ยังจับคู่จุดทิ้ง ประเภทขยะ และปริมาณไม่ได้ กรุณาใช้ภาพตารางที่ชัดเจน หรือกรอกข้อมูลในเมนู 'บันทึกข้อมูล'")
    return clean_data(pd.DataFrame(rows)), raw_text

def pdf_report(data):
    if not PDF_OK:
        raise ValueError("กรุณาเพิ่ม reportlab ใน requirements.txt")
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4))
    styles = getSampleStyleSheet()
    font = "Helvetica"
    for path in ["/usr/share/fonts/truetype/tlwg/Garuda.ttf",
                 "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"]:
        try:
            pdfmetrics.registerFont(TTFont("ThaiFont", path))
            font = "ThaiFont"
            break
        except Exception:
            pass
    style = ParagraphStyle("Thai", parent=styles["BodyText"], fontName=font, fontSize=9, leading=13)
    title = ParagraphStyle("ThaiTitle", parent=styles["Title"], fontName=font, alignment=1)
    story = [Paragraph("รายงานวิเคราะห์ปริมาณขยะ", title), Spacer(1, 12)]
    story.append(Paragraph(
        f"ปริมาณรวม {data['ปริมาณ (kg)'].sum():,.2f} kg | จำนวน {len(data)} รายการ", style
    ))
    summary = data.groupby(["จุดทิ้ง", "ประเภทขยะ"], as_index=False)["ปริมาณ (kg)"].sum()
    table_data = [["จุดทิ้ง", "ประเภทขยะ", "ปริมาณรวม (kg)"]]
    for _, x in summary.iterrows():
        table_data.append([x["จุดทิ้ง"], x["ประเภทขยะ"], f"{x['ปริมาณ (kg)']:,.2f}"])
    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#247A57")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(Spacer(1, 10))
    story.append(table)
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


st.title("♻️ Waste Predictive Model")
st.caption("ระบบวิเคราะห์และพยากรณ์ปริมาณขยะจากข้อมูลที่นำเข้า")

if "waste_data" not in st.session_state:
    st.session_state.waste_data = pd.DataFrame()

menu = st.sidebar.radio(
    "เมนูหลัก",
    ["Dashboard", "บันทึกข้อมูล", "นำเข้าไฟล์", "วิเคราะห์และพยากรณ์", "คำแนะนำ"]
)
st.sidebar.markdown("---")
st.sidebar.caption("หน่วยปริมาณขยะ: กิโลกรัม (kg)")

data = st.session_state.waste_data

if menu == "นำเข้าไฟล์":
    st.header("นำเข้าข้อมูล")
    st.caption("รองรับรูปภาพ JPG/PNG, Excel, CSV และ PDF")
    uploaded = st.file_uploader(
        "เลือกรูปภาพหรือตารางข้อมูลขยะ",
        type=["jpg", "jpeg", "png", "xlsx", "xls", "csv", "pdf"]
    )
    if uploaded is not None:
        try:
            filename = uploaded.name.lower()
            if filename.endswith((".jpg", ".jpeg", ".png")):
                parsed, ocr_text = parse_image(uploaded)
                with st.expander("อ่านข้อความที่ระบบตรวจพบจากรูปภาพ"):
                    st.text(ocr_text if ocr_text.strip() else "ไม่พบข้อความ")
                st.warning("โปรดตรวจสอบตารางข้อมูลที่อ่านได้ก่อนนำไปใช้ เพราะ OCR อาจอ่านตัวเลขหรือภาษาไทยคลาดเคลื่อนได้")
            elif filename.endswith((".xlsx", ".xls")):
                parsed = parse_excel(uploaded)
            elif filename.endswith(".csv"):
                parsed = parse_csv(uploaded)
            else:
                parsed = parse_pdf(uploaded)
            if parsed.empty:
                st.error("ไม่พบข้อมูลที่นำมาใช้วิเคราะห์ได้")
            else:
                st.session_state.waste_data = parsed
                data = parsed
                st.success(f"นำเข้าข้อมูลสำเร็จ {len(parsed)} รายการ")
        except Exception as e:
            st.error(f"อ่านไฟล์ไม่สำเร็จ: {e}")

    if not data.empty:
        st.subheader("ตัวอย่างข้อมูลที่ระบบอ่านได้")
        preview = data.copy()
        preview["วันที่"] = preview["วันที่"].apply(lambda x: x.strftime("%d/%m/%Y") if pd.notna(x) else "ไม่ระบุ")
        st.dataframe(preview, use_container_width=True)
        st.download_button("ดาวน์โหลดข้อมูลที่อ่านได้ (CSV)",
                           data=data.to_csv(index=False).encode("utf-8-sig"),
                           file_name="waste_data_cleaned.csv", mime="text/csv")
        if st.button("ล้างข้อมูลที่นำเข้า"):
            st.session_state.waste_data = pd.DataFrame()
            st.rerun()
    else:
        st.info("กรุณาเลือกไฟล์ข้อมูลเพื่อเริ่มต้นใช้งาน")

elif menu == "บันทึกข้อมูล":
    st.header("บันทึกข้อมูลขยะ")
    with st.form("manual_entry"):
        round_no = st.text_input("ครั้งที่ / รอบ")
        date_value = st.date_input("วันที่", value=None)
        location = st.selectbox("จุดทิ้งขยะ", LOCATIONS)
        waste = st.selectbox("ประเภทขยะ", WASTES)
        quantity = st.number_input("ปริมาณ (kg)", min_value=0.0, step=0.1)
        submitted = st.form_submit_button("บันทึกข้อมูล")
    if submitted:
        new_row = pd.DataFrame([{
            "ครั้งที่": round_no or "ไม่ระบุ",
            "วันที่": pd.to_datetime(date_value) if date_value else pd.NaT,
            "จุดทิ้ง": location, "ประเภทขยะ": waste, "ปริมาณ (kg)": quantity
        }])
        st.session_state.waste_data = pd.concat([data, new_row], ignore_index=True)
        st.success("บันทึกข้อมูลแล้ว")
        st.rerun()
    if not data.empty:
        st.subheader("ข้อมูลที่บันทึกไว้")
        st.dataframe(data, use_container_width=True)

elif menu == "Dashboard":
    st.header("Dashboard ภาพรวม")
    if data.empty:
        st.info("ยังไม่มีข้อมูล กรุณาไปที่เมนู 'นำเข้าไฟล์' หรือ 'บันทึกข้อมูล'")
    else:
        a, b, c, d = st.columns(4)
        a.metric("ปริมาณขยะรวม", f"{data['ปริมาณ (kg)'].sum():,.2f} kg")
        b.metric("จำนวนรายการ", f"{len(data):,}")
        c.metric("จำนวนจุดทิ้ง", data["จุดทิ้ง"].nunique())
        d.metric("ประเภทขยะ", data["ประเภทขยะ"].nunique())
        st.subheader("ปริมาณขยะตามประเภท")
        by_type = data.groupby("ประเภทขยะ", as_index=False)["ปริมาณ (kg)"].sum()
        st.plotly_chart(px.bar(by_type, x="ประเภทขยะ", y="ปริมาณ (kg)",
                               color="ประเภทขยะ", title="ปริมาณขยะแต่ละประเภท (kg)",
                               text_auto=".2f"), use_container_width=True)
        st.subheader("ปริมาณขยะตามจุดทิ้ง")
        by_loc = data.groupby("จุดทิ้ง", as_index=False)["ปริมาณ (kg)"].sum()
        st.plotly_chart(px.bar(by_loc, x="จุดทิ้ง", y="ปริมาณ (kg)",
                               color="จุดทิ้ง", title="ปริมาณขยะแต่ละจุดทิ้ง (kg)",
                               text_auto=".2f"), use_container_width=True)
        st.subheader("ตารางสรุปจุดทิ้งและประเภทขยะ")
        pivot = data.pivot_table(index="จุดทิ้ง", columns="ประเภทขยะ",
                                 values="ปริมาณ (kg)", aggfunc="sum", fill_value=0)
        st.dataframe(pivot, use_container_width=True)

elif menu == "วิเคราะห์และพยากรณ์":
    st.header("วิเคราะห์และพยากรณ์")
    if data.empty:
        st.info("กรุณานำเข้าข้อมูลก่อน")
    else:
        st.subheader("เลือกข้อมูลที่ต้องการวิเคราะห์")
        loc_choice = st.selectbox("จุดทิ้ง", ["ทั้งหมด"] + sorted(data["จุดทิ้ง"].unique().tolist()))
        waste_choice = st.selectbox("ประเภทขยะ", ["ทั้งหมด"] + WASTES)
        selected = data.copy()
        if loc_choice != "ทั้งหมด":
            selected = selected[selected["จุดทิ้ง"] == loc_choice]
        if waste_choice != "ทั้งหมด":
            selected = selected[selected["ประเภทขยะ"] == waste_choice]
        st.metric("ปริมาณรวมของข้อมูลที่เลือก", f"{selected['ปริมาณ (kg)'].sum():,.2f} kg")
        trend = selected.groupby("ครั้งที่", as_index=False)["ปริมาณ (kg)"].sum()
        trend["_round_num"] = pd.to_numeric(trend["ครั้งที่"], errors="coerce")
        trend = trend.dropna(subset=["_round_num"]).sort_values("_round_num")
        if len(trend) >= 2:
            model = LinearRegression()
            X = trend[["_round_num"]]
            y = trend["ปริมาณ (kg)"]
            model.fit(X, y)
            next_round = float(trend["_round_num"].max() + 1)
            prediction = max(0.0, float(model.predict(pd.DataFrame({"_round_num": [next_round]}))[0]))
            st.subheader("ผลการพยากรณ์ด้วย Linear Regression")
            st.metric(f"คาดการณ์รอบที่ {int(next_round)}", f"{prediction:,.2f} kg")
            fitted = model.predict(X)
            mae = mean_absolute_error(y, fitted)
            st.caption(f"ค่า MAE บนข้อมูลชุดที่ใช้ฝึก: {mae:,.2f} kg (เป็นค่าประเมินเบื้องต้น ไม่ใช่ผลทดสอบกับข้อมูลใหม่)")
            future = pd.DataFrame({"ครั้งที่": trend["ครั้งที่"], "ปริมาณ (kg)": y, "ชนิด": "ข้อมูลจริง"})
            future_pred = pd.DataFrame({"ครั้งที่": [str(int(next_round))],
                                        "ปริมาณ (kg)": [prediction], "ชนิด": ["ค่าพยากรณ์"]})
            chart_data = pd.concat([future, future_pred], ignore_index=True)
            st.plotly_chart(px.bar(chart_data, x="ครั้งที่", y="ปริมาณ (kg)", color="ชนิด",
                                   barmode="group", title="ปริมาณจริงและค่าพยากรณ์"),
                            use_container_width=True)
        else:
            st.warning("ต้องมีข้อมูลอย่างน้อย 2 รอบที่ระบุเลขรอบเป็นตัวเลข จึงจะพยากรณ์ได้")
        st.subheader("ข้อมูลที่นำมาวิเคราะห์")
        st.dataframe(selected, use_container_width=True)

elif menu == "คำแนะนำ":
    st.header("คำแนะนำในการจัดการขยะ")
    st.markdown("""
    - **ขยะพลาสติก:** ลดการใช้พลาสติกแบบใช้ครั้งเดียว และแยกขยะเพื่อส่งรีไซเคิล
    - **ขวดน้ำพลาสติก:** เทน้ำออกและแยกขวดออกจากขยะทั่วไปก่อนนำไปรีไซเคิล
    - **ขยะกระดาษ:** แยกกระดาษที่สะอาดและแห้งออกจากเศษอาหารหรือวัสดุเปียก
    - **จุดทิ้งขยะ:** ตรวจสอบจุดที่มีปริมาณขยะสูง แล้ววางถังแยกประเภทให้เหมาะสม
    """)
    if not data.empty:
        totals = data.groupby("จุดทิ้ง")["ปริมาณ (kg)"].sum().sort_values(ascending=False)
        st.write(f"จุดทิ้งที่มีปริมาณขยะรวมสูงสุดจากข้อมูลปัจจุบันคือ **{totals.index[0]}** ({totals.iloc[0]:,.2f} kg)")

# PDF export is available from any menu after data is loaded.
if not data.empty:
    st.sidebar.markdown("---")
    st.sidebar.subheader("ส่งออกรายงาน")
    try:
        pdf_bytes = pdf_report(data)
        st.sidebar.download_button("ดาวน์โหลดรายงาน PDF", data=pdf_bytes,
                                    file_name="waste_report.pdf", mime="application/pdf")
    except Exception as e:
        st.sidebar.caption(f"PDF: {e}")
    st.sidebar.download_button("ดาวน์โหลดข้อมูล CSV",
                               data=data.to_csv(index=False).encode("utf-8-sig"),
                               file_name="waste_data.csv", mime="text/csv")
    


