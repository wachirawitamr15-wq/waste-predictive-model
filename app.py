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


# =========================
# PREMIUM UI THEME
# =========================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Kanit:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Kanit', sans-serif; }
.stApp { background: linear-gradient(135deg, #f3faf6 0%, #f5f8ff 52%, #eef7f3 100%); }
[data-testid="stHeader"] { background: rgba(255,255,255,0); }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1450px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #103c32 0%, #145744 55%, #1b6b50 100%); }
[data-testid="stSidebar"] * { color: #f4fff8 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #d7f3e4 !important; }
[data-testid="stSidebar"] div[role="radiogroup"] label { background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.12); border-radius: 12px; padding: 9px 12px; margin: 5px 0; transition: .2s; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,.18); }
[data-testid="stMetric"] { background: linear-gradient(145deg,#ffffff,#f1faf5); border: 1px solid #dcefe4; border-radius: 18px; padding: 18px 20px; box-shadow: 0 8px 24px rgba(18,83,58,.07); }
[data-testid="stMetricLabel"] { color: #527365 !important; font-weight: 500; }
[data-testid="stMetricValue"] { color: #145b43 !important; font-weight: 700; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button { border: 0; border-radius: 12px; background: linear-gradient(100deg,#176b4e,#28a36d); color: white; font-weight: 600; padding: .55rem 1.1rem; box-shadow: 0 5px 14px rgba(24,119,78,.18); }
.stButton > button:hover, .stDownloadButton > button:hover { color: white; border: 0; filter: brightness(1.06); transform: translateY(-1px); }
[data-testid="stFileUploader"] section { background: #ffffff; border: 2px dashed #9bcdb1; border-radius: 18px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #deebe3; border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] { background: rgba(255,255,255,.8); border: 1px solid #deebe3; border-radius: 14px; }
h1, h2, h3 { color: #174c3a; }
.hero { background: linear-gradient(115deg,#103e33 0%,#17684d 58%,#2c9b68 100%); color: white; padding: 27px 30px; border-radius: 24px; margin: 0 0 24px 0; box-shadow: 0 14px 34px rgba(15,77,53,.20); position: relative; overflow: hidden; }
.hero:after { content:'♻'; position:absolute; right:28px; top:-28px; font-size:150px; color:rgba(255,255,255,.09); transform:rotate(-15deg); }
.hero h1 { color:white !important; font-size: clamp(1.65rem,3vw,2.35rem); margin:0 0 6px 0; font-weight:700; }
.hero p { color:#e2f7eb !important; margin:0; font-size:1rem; }
.section-kicker { color:#25845b; font-size:.82rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; margin-bottom:3px; }
@media(max-width:700px){ .block-container{padding:1rem .8rem 2rem;} .hero{padding:22px 20px;} .hero:after{font-size:90px;right:8px;top:-10px;} }
</style>
""", unsafe_allow_html=True)
px.defaults.template = "plotly_white"

LOCATIONS = ["โรงอาหาร", "หน้าอาคารคลองเขม้า", "ร้านค้าสวัสดิการ"]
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
        return "ร้านค้าสวัสดิการ"
    return str(value).strip() if s else ""


def fix_waste_type(value):
    s = txt(value)
    # ตรวจคำว่า ขวด ก่อน พลาสติก เพราะชื่อขวดน้ำพลาสติกมีคำว่าพลาสติกด้วย
    if "ขวด" in s or "bottle" in s:
        return "ขวดน้ำพลาสติก"
    if "กระดาษ" in s or "paper" in s:
        return "ขยะกระดาษ"
    if "plastic" in s or "พลาสติก" in s:
        return "ขยะพลาสติก"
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
    def _number_from_ocr(text):
    """แปลงตัวเลข OCR เป็นจำนวนกิโลกรัม"""
    value = (text or "").strip().replace(",", ".").replace(" ", "")
    value = re.sub(r"[^0-9.]", "", value)
    if not value:
        return np.nan
    if value.count(".") == 1:
        try:
            number = float(value)
            # OCR มักอ่านเลข 5 เป็น 9 ในแบบอักษรของตารางนี้
            if number >= 8.5 and value.startswith("9"):
                number = float("5" + value[1:])
            return number
        except ValueError:
            return np.nan
    digits = value.replace(".", "")
    if len(digits) == 4 and digits[0] == digits[1]:
        digits = digits[1:]
    if len(digits) >= 3:
        digits = digits[:1] + "." + digits[1:3]
    elif len(digits) == 2:
        digits = digits[0] + "." + digits[1]
    try:
        number = float(digits)
        if number >= 8.5 and digits.startswith("9"):
            number = float("5" + digits[1:])
        return number
    except ValueError:
        return np.nan


def parse_image(file):
    """อ่านภาพตารางแบบ 20 ครั้ง x 3 ประเภทขยะ x 3 จุดทิ้ง"""
    if not OCR_OK:
        raise ValueError("ระบบอ่านภาพยังไม่พร้อม กรุณาติดตั้ง pytesseract และ Tesseract OCR")

    image = Image.open(file).convert("L")
    width, height = image.size

    # เส้นแบ่ง 10 คอลัมน์ของตารางมาตรฐาน (ปรับตามขนาดภาพได้)
    x_marks = [0.000, 0.106, 0.215, 0.315, 0.410, 0.505,
               0.602, 0.695, 0.788, 0.882, 0.978]
    top = 101 / 1131
    bottom = 1109 / 1131
    config = "--psm 6 -c tessedit_char_whitelist=0123456789."

    # อ่านทีละคอลัมน์เพื่อให้ OCR เห็นตัวเลขเรียงเป็น 20 แถว
    columns = []
    ocr_log = []
    for col in range(1, 10):
        x1 = int(width * x_marks[col])
        x2 = int(width * x_marks[col + 1])
        y1 = int(height * top)
        y2 = int(height * bottom)
        strip = image.crop((x1 + max(3, int(width * 0.002)), y1,
                            x2 - max(3, int(width * 0.002)), y2))
        strip = strip.resize((strip.width * 2, strip.height * 2))
        text = pytesseract.image_to_string(strip, lang="eng", config=config)
        lines = [line.strip() for line in text.splitlines()]

        # ถ้า OCR อ่านจำนวนแถวไม่ครบ ให้กลับไปอ่านทีละช่องเฉพาะคอลัมน์นั้น
        if len(lines) != 20 or any(not line for line in lines):
            lines = []
            for row in range(20):
                cell_y1 = int(height * (top + (bottom - top) * row / 20))
                cell_y2 = int(height * (top + (bottom - top) * (row + 1) / 20))
                cell = image.crop((x1 + 8, cell_y1 + 5, x2 - 8, cell_y2 - 5))
                cell = cell.resize((cell.width * 4, cell.height * 4))
                cell_text = pytesseract.image_to_string(
                    cell, lang="eng", config="--psm 8 -c tessedit_char_whitelist=0123456789."
                ).strip()
                lines.append(cell_text)

        columns.append(lines[:20])
        ocr_log.append(f"คอลัมน์ {col + 1}: " + " | ".join(lines[:20]))

    rows = []
    for row_index in range(20):
        for col_index in range(9):
            quantity = _number_from_ocr(columns[col_index][row_index])
            if pd.isna(quantity):
                # อ่านซ้ำเฉพาะช่องที่ OCR รอบแรกอ่านไม่ออก
                x1 = int(width * x_marks[col_index + 1])
                x2 = int(width * x_marks[col_index + 2])
                y1 = int(height * (top + (bottom - top) * row_index / 20))
                y2 = int(height * (top + (bottom - top) * (row_index + 1) / 20))
                cell = image.crop((x1 + 8, y1 + 5, x2 - 8, y2 - 5))
                cell = cell.resize((cell.width * 4, cell.height * 4))
                retry_text = pytesseract.image_to_string(
                    cell, lang="eng", config="--psm 8 -c tessedit_char_whitelist=0123456789."
                ).strip()
                quantity = _number_from_ocr(retry_text)
            if pd.isna(quantity):
                continue
            waste_index = col_index // 3
            location_index = col_index % 3
            rows.append({
                "ครั้งที่": row_index + 1,
                "วันที่": pd.NaT,
                "จุดทิ้ง": LOCATIONS[location_index],
                "ประเภทขยะ": WASTES[waste_index],
                "ปริมาณ (kg)": quantity
            })

    data = clean_data(pd.DataFrame(rows))
    if len(data) < 150:
        raise ValueError(
            f"ระบบอ่านได้ {len(data)} จาก 180 ช่อง กรุณาใช้ภาพที่ชัดและเห็นตารางครบทุกแถว "
            "หรือใช้ไฟล์ Excel เพื่อความแม่นยำสูงกว่า"
        )
    return data, "\n".join(ocr_log)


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

st.markdown("""
<div class="hero">
  <h1>♻️ Waste Predictive Model</h1>
  <p>SMART WASTE ANALYTICS · ระบบจัดการ วิเคราะห์ และพยากรณ์ปริมาณขยะในโรงเรียน</p>
</div>
""", unsafe_allow_html=True)

if "waste_data" not in st.session_state:
    st.session_state.waste_data = pd.DataFrame()

st.sidebar.markdown("## ♻️ ECO SMART")
st.sidebar.caption("WASTE MANAGEMENT SYSTEM")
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

    
