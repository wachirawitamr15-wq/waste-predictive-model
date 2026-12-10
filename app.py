import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import io
import re

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide"
)

# =========================
# ECO GREEN DESIGN
# =========================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
}
h1, h2, h3 {
    color: #1b5e20;
}
div.stButton > button {
    background-color: #2e7d32;
    color: white;
    border-radius: 10px;
    border: none;
}
div.stButton > button:hover {
    background-color: #1b5e20;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("♻️ Waste Predictive Model")
st.caption("ระบบบันทึก วิเคราะห์ และพยากรณ์ปริมาณขยะ")

# =========================
# SETTINGS
# =========================

POINTS = [
    "โรงอาหาร",
    "หน้าอาคารเรียนคลองเขม้า",
    "ร้านค้าสวัสดิการ"
]

COLUMNS = [
    "ครั้งที่", "วันที่", "จุดทิ้งขยะ",
    "plastic", "bottle", "paper", "other"
]

ALIASES = {
    "ครั้งที่": [
        "ครั้งที่", "ลำดับ", "รอบที่", "ครั้ง",
        "no", "number", "id"
    ],
    "วันที่": [
        "วันที่", "date", "วัน/เดือน/ปี",
        "วันเดือนปี", "วันที่เก็บข้อมูล",
        "วันที่บันทึก", "วันเก็บข้อมูล",
        "วัน", "วันเดือนปีที่เก็บ"
    ],
    "จุดทิ้งขยะ": [
        "จุดทิ้งขยะ", "จุดเก็บข้อมูล",
        "สถานที่", "จุดเก็บ", "จุดทิ้ง",
        "บริเวณ", "สถานที่เก็บข้อมูล",
        "จุดรวบรวมขยะ", "สถานที่ทิ้ง",
        "location", "place", "area"
    ],
    "plastic": [
        "plastic", "ขยะพลาสติก",
        "ปริมาณพลาสติก", "พลาสติก"
    ],
    "bottle": [
        "bottle", "ขวดน้ำพลาสติก",
        "ปริมาณขวดน้ำ", "ขวดพลาสติก"
    ],
    "paper": [
        "paper", "ขยะกระดาษ",
        "ปริมาณกระดาษ", "กระดาษ"
    ],
    "other": [
        "other", "อื่นๆ", "อื่น ๆ",
        "ขยะอื่น", "ปริมาณขยะอื่น"
    ],
    "ประเภทขยะ": [
        "ประเภทขยะ", "ชนิดขยะ",
        "ประเภท", "ชนิด", "waste type",
        "waste category"
    ],
    "ปริมาณ": [
        "ปริมาณ", "น้ำหนัก", "ปริมาณขยะ",
        "น้ำหนักขยะ", "จำนวนขยะ",
        "weight", "quantity", "amount",
        "kg", "น้ำหนัก (kg)", "ปริมาณ (kg)"
    ]
}

# =========================
# SESSION DATA
# =========================

if "records" not in st.session_state:
    st.session_state.records = pd.DataFrame(columns=COLUMNS)

# =========================
# HEADER CLEANING
# =========================

def clean_header(value):
    value = str(value).strip().lower()
    value = re.sub(r"[\s_\-()（）\[\]]+", "", value)
    return value


def standardize_columns(df):
    df = df.copy()
    rename = {}

    normalized = {
        key: [clean_header(x) for x in values]
        for key, values in ALIASES.items()
    }

    for col in df.columns:
        cleaned = clean_header(col)

        for standard, aliases in normalized.items():
            if cleaned in aliases:
                rename[col] = standard
                break

    return df.rename(columns=rename)


def identify_waste_type(value):
    name = clean_header(value)

    # ตรวจขวดน้ำก่อนพลาสติก เพราะคำว่า "ขวดน้ำพลาสติก"
    # มีคำว่า "พลาสติก" อยู่ด้วย
    if any(x in name for x in ["bottle", "ขวดน้ำพลาสติก", "ขวดพลาสติก"]):
        return "bottle"
    if any(x in name for x in ["paper", "ขยะกระดาษ", "กระดาษ"]):
        return "paper"
    if any(x in name for x in ["plastic", "ขยะพลาสติก", "พลาสติก"]):
        return "plastic"
    if any(x in name for x in ["other", "ขยะอื่น", "อื่นๆ", "อื่นๆ"]):
        return "other"

    return None


def identify_location(value):
    name = clean_header(value)

    if "โรงอาหาร" in name:
        return "โรงอาหาร"
    if "คลองเขม้า" in name or ("อาคาร" in name and "เรียน" in name):
        return "หน้าอาคารเรียนคลองเขม้า"
    if "สวัสดิการ" in name:
        return "ร้านค้าสวัสดิการ"

    # รองรับชื่อจุดเก็บข้อมูลที่ผู้ใช้กำหนดเอง
    text = str(value).strip()
    if text and text.lower() != "nan":
        return text

    return None


# =========================
# READ GROUPED / TWO-ROW EXCEL TABLE
# =========================

def read_grouped_excel_table(raw):
    """
    รองรับ Excel ที่มีหัวตาราง 2 ชั้น เช่น
    แถวบน: ครั้งที่ | ขยะพลาสติก | ขวดน้ำพลาสติก | ขยะกระดาษ
    แถวล่าง:          โรงอาหาร / หน้าอาคาร / ร้านสวัสดิการ
    """
    if raw is None or raw.empty or len(raw.index) < 3:
        return None

    raw = raw.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if raw.empty or raw.shape[1] < 4:
        return None

    header_row = None
    for r in range(min(10, len(raw.index) - 1)):
        found_types = set()
        for value in raw.iloc[r].tolist():
            waste_type = identify_waste_type(value)
            if waste_type:
                found_types.add(waste_type)

        if len(found_types) >= 2:
            header_row = r
            break

    if header_row is None or header_row + 1 >= len(raw.index):
        return None

    # เติมชื่อประเภทขยะที่ Excel รวมเซลล์ไว้ทางซ้าย
    group_names = []
    current_group = None
    for value in raw.iloc[header_row].tolist():
        detected = identify_waste_type(value)
        if detected:
            current_group = detected
        group_names.append(current_group)

    location_row = raw.iloc[header_row + 1].tolist()
    column_map = []

    for col_index in range(1, raw.shape[1]):
        waste_type = group_names[col_index]
        location = identify_location(location_row[col_index])

        if waste_type and location:
            column_map.append((col_index, waste_type, location))

    # ต้องพบคอลัมน์ข้อมูลอย่างน้อย 4 ช่อง จึงถือว่าเป็นตารางแบบนี้
    if len(column_map) < 4:
        return None

    result = []

    for row_index in range(header_row + 2, len(raw.index)):
        round_value = pd.to_numeric(
            pd.Series([raw.iloc[row_index, 0]]),
            errors="coerce"
        ).iloc[0]

        if pd.isna(round_value):
            continue

        by_location = {}

        for col_index, waste_type, location in column_map:
            value = pd.to_numeric(
                pd.Series([raw.iloc[row_index, col_index]]),
                errors="coerce"
            ).iloc[0]

            if pd.isna(value):
                continue

            if location not in by_location:
                by_location[location] = {
                    "ครั้งที่": int(round_value),
                    "วันที่": pd.NaT,
                    "จุดทิ้งขยะ": location,
                    "plastic": 0.0,
                    "bottle": 0.0,
                    "paper": 0.0,
                    "other": 0.0
                }

            by_location[location][waste_type] = float(value)

        result.extend(by_location.values())

    if not result:
        raise ValueError(
            "พบหัวตารางแล้ว แต่ไม่พบข้อมูลตัวเลขใต้หัวตาราง "
            "กรุณาตรวจสอบแถวข้อมูลใน Excel"
        )

    return pd.DataFrame(result, columns=COLUMNS)


# =========================
# DATA PREPARATION
# =========================

def prepare_data(raw):
    df = standardize_columns(raw)

    df = df.dropna(axis=1, how="all")
    df = df.dropna(axis=0, how="all")

    if df.empty:
        raise ValueError("ไม่พบข้อมูลในไฟล์")

    # ค้นหาคอลัมน์วันที่ หากไม่มีจะอนุญาตให้ใช้เลขครั้งแทน
    if "วันที่" not in df.columns:
        for col in df.columns:
            if "date" in clean_header(col) or "วัน" in str(col):
                df = df.rename(columns={col: "วันที่"})
                break

    # ค้นหาคอลัมน์สถานที่
    if "จุดทิ้งขยะ" not in df.columns:
        for col in df.columns:
            name = clean_header(col)
            if any(x in name for x in [
                "สถานที่", "จุดทิ้ง", "จุดเก็บ",
                "location", "place", "บริเวณ"
            ]):
                df = df.rename(columns={col: "จุดทิ้งขยะ"})
                break

    # ค้นหาคอลัมน์ปริมาณแบบทั่วไป
    if "ปริมาณ" not in df.columns:
        for col in df.columns:
            name = clean_header(col)
            if any(x in name for x in [
                "น้ำหนัก", "ปริมาณ", "quantity",
                "weight", "amount"
            ]):
                df = df.rename(columns={col: "ปริมาณ"})
                break

    # Long format: ครั้งที่/วันที่, สถานที่, ประเภทขยะ, ปริมาณ
    if "ประเภทขยะ" in df.columns and "ปริมาณ" in df.columns:
        if "จุดทิ้งขยะ" not in df.columns:
            raise ValueError("ไม่พบคอลัมน์จุดทิ้งขยะ")

        type_map = {
            "plastic": "plastic",
            "ขยะพลาสติก": "plastic",
            "พลาสติก": "plastic",
            "bottle": "bottle",
            "ขวดน้ำพลาสติก": "bottle",
            "ขวดพลาสติก": "bottle",
            "paper": "paper",
            "ขยะกระดาษ": "paper",
            "กระดาษ": "paper",
            "other": "other",
            "อื่นๆ": "other",
            "อื่น ๆ": "other"
        }

        df["ประเภทขยะ"] = (
            df["ประเภทขยะ"].astype(str).str.strip().str.lower()
        )
        df["ประเภทขยะ"] = df["ประเภทขยะ"].map(
            lambda x: type_map.get(x, "other")
        )

        df["ปริมาณ"] = pd.to_numeric(
            df["ปริมาณ"].astype(str).str.replace(",", ""),
            errors="coerce"
        )

        if "ครั้งที่" not in df.columns:
            df["ครั้งที่"] = range(1, len(df) + 1)

        if "วันที่" in df.columns:
            date_values = df["วันที่"].replace("", pd.NA)
            parsed_dates = pd.to_datetime(
                date_values, errors="coerce", dayfirst=True
            )
            # ถ้ามีวันที่กรอกไว้แต่แปลงไม่ได้ ให้แจ้งเตือน
            invalid_date = date_values.notna() & parsed_dates.isna()
            if invalid_date.any():
                raise ValueError("พบวันที่ที่ไม่ถูกต้อง")
            df["วันที่"] = parsed_dates
        else:
            df["วันที่"] = pd.NaT

        df["จุดทิ้งขยะ"] = df["จุดทิ้งขยะ"].astype(str).str.strip()

        if df[["จุดทิ้งขยะ", "ปริมาณ"]].isna().any().any():
            raise ValueError("พบข้อมูลสถานที่หรือปริมาณที่ไม่ถูกต้อง")

        if (df["ปริมาณ"] < 0).any():
            raise ValueError("ปริมาณขยะต้องไม่ติดลบ")

        # ถ้าไม่มีวันที่จริง ให้ใช้เลขครั้งและสถานที่เป็น index
        # เพื่อไม่ให้ pivot_table ตัดแถวที่วันที่เป็นค่าว่างทิ้ง
        if df["วันที่"].notna().any():
            index_columns = ["ครั้งที่", "วันที่", "จุดทิ้งขยะ"]
        else:
            index_columns = ["ครั้งที่", "จุดทิ้งขยะ"]

        df = df.pivot_table(
            index=index_columns,
            columns="ประเภทขยะ",
            values="ปริมาณ",
            aggfunc="sum",
            fill_value=0
        ).reset_index()
        df.columns.name = None

        if "วันที่" not in df.columns:
            df["วันที่"] = pd.NaT

    # Wide format: หนึ่งแถวต่อหนึ่งจุดเก็บข้อมูล
    else:
        if "จุดทิ้งขยะ" not in df.columns:
            raise ValueError("ไม่พบคอลัมน์จุดทิ้งขยะ")

        for col in ["plastic", "bottle", "paper", "other"]:
            if col not in df.columns:
                df[col] = 0

        if "ปริมาณ" in df.columns and not any(
            col in df.columns for col in ["plastic", "bottle", "paper"]
        ):
            df["other"] = pd.to_numeric(
                df["ปริมาณ"].astype(str).str.replace(",", ""),
                errors="coerce"
            )

        if "ครั้งที่" not in df.columns:
            df["ครั้งที่"] = range(1, len(df) + 1)

        if "วันที่" not in df.columns:
            df["วันที่"] = pd.NaT

    # ตรวจสอบและจัดรูปแบบข้อมูลร่วมกัน
    df["ครั้งที่"] = pd.to_numeric(df["ครั้งที่"], errors="coerce")
    if df["ครั้งที่"].isna().any():
        raise ValueError("พบเลขครั้งที่ไม่ถูกต้อง")

    df["ครั้งที่"] = df["ครั้งที่"].astype(int)

    date_values = df["วันที่"].replace("", pd.NA)
    parsed_dates = pd.to_datetime(
        date_values, errors="coerce", dayfirst=True
    )
    invalid_date = date_values.notna() & parsed_dates.isna()
    if invalid_date.any():
        raise ValueError("พบวันที่ที่ไม่ถูกต้อง")
    df["วันที่"] = parsed_dates

    df["จุดทิ้งขยะ"] = df["จุดทิ้งขยะ"].astype(str).str.strip()

    for col in ["plastic", "bottle", "paper", "other"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ""),
            errors="coerce"
        ).fillna(0)

    if (
        df["จุดทิ้งขยะ"].isna().any()
        or df["จุดทิ้งขยะ"].eq("").any()
        or df["จุดทิ้งขยะ"].eq("nan").any()
    ):
        raise ValueError("พบข้อมูลจุดทิ้งขยะที่ไม่ถูกต้อง")

    if (df[["plastic", "bottle", "paper", "other"]] < 0).any().any():
        raise ValueError("ปริมาณขยะต้องไม่ติดลบ")

    return df[COLUMNS].copy()


# =========================
# READ EXCEL
# =========================

def read_excel_file(file):
    excel = pd.ExcelFile(file, engine="openpyxl")
    errors = []

    for sheet in excel.sheet_names:
        try:
            # อ่านแบบไม่มีหัวตารางก่อน เพื่อค้นหาหัวตาราง 2 ชั้น
            raw_no_header = pd.read_excel(
                excel,
                sheet_name=sheet,
                header=None
            )

            grouped = read_grouped_excel_table(raw_no_header)
            if grouped is not None:
                return prepare_data(grouped)

            # หากไม่ใช่ตาราง 2 ชั้น ให้อ่านรูปแบบตารางปกติ
            regular = pd.read_excel(
                excel,
                sheet_name=sheet,
                header=0
            )
            try:
                return prepare_data(regular)
            except Exception as e:
                errors.append(f"{sheet}: {e}")
                continue

        except Exception as e:
            errors.append(f"{sheet}: {e}")

    raise ValueError(
        "ไม่สามารถอ่านไฟล์ Excel ได้\n" +
        "\n".join(errors)
    )


# =========================
# READ CSV
# =========================

def read_csv_file(file):
    try:
        raw = pd.read_csv(file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        raw = pd.read_csv(file, encoding="cp874")

    return prepare_data(raw)


# =========================
# READ PDF TABLE
# =========================

def read_pdf_file(file):
    """อ่าน PDF ที่มีตารางข้อมูล โดยรองรับหัวตาราง 2 ชั้นแบบไฟล์ Excel"""
    try:
        import pdfplumber
    except ImportError:
        raise ValueError("ยังไม่ได้ติดตั้ง pdfplumber กรุณาเพิ่ม pdfplumber ใน requirements.txt")

    errors = []
    file.seek(0)
    try:
        with pdfplumber.open(file) as pdf:
            for page_no, page in enumerate(pdf.pages, start=1):
                tables = page.extract_tables() or []
                for table_no, table in enumerate(tables, start=1):
                    try:
                        if not table:
                            continue
                        raw = pd.DataFrame(table)
                        raw = raw.replace(r"^\s*$", pd.NA, regex=True)
                        grouped = read_grouped_excel_table(raw)
                        if grouped is not None:
                            return prepare_data(grouped)

                        # PDF บางไฟล์มีหัวตารางอยู่แถวแรกเพียงแถวเดียว
                        regular = raw.copy()
                        regular.columns = [str(x).strip() for x in regular.iloc[0].tolist()]
                        regular = regular.iloc[1:].reset_index(drop=True)
                        return prepare_data(regular)
                    except Exception as e:
                        errors.append(f"หน้า {page_no} ตาราง {table_no}: {e}")
    except Exception as e:
        raise ValueError(f"ไม่สามารถเปิดไฟล์ PDF ได้: {e}")

    detail = "\n".join(errors[-5:])
    raise ValueError(
        "ไม่พบตารางข้อมูลที่อ่านได้ใน PDF กรุณาใช้ PDF ที่มีข้อความ/ตารางจริง "
        "ไม่ใช่ภาพสแกน\n" + detail
    )


# =========================
# SIDEBAR
# =========================

page = st.sidebar.radio(
    "เมนูหลัก",
    [
        "Dashboard",
        "บันทึกข้อมูล",
        "นำเข้าไฟล์",
        "วิเคราะห์และพยากรณ์",
        "คำแนะนำ"
    ]
)

# =========================
# DASHBOARD
# =========================

if page == "Dashboard":
    st.header("📊 Dashboard")

    df = st.session_state.records.copy()

    if df.empty:
        st.info("ยังไม่มีข้อมูล กรุณาบันทึกหรือนำเข้าข้อมูลก่อน")
    else:
        df["รวม"] = df[
            ["plastic", "bottle", "paper", "other"]
        ].sum(axis=1)

        c1, c2, c3 = st.columns(3)
        c1.metric("จำนวนรายการข้อมูล", len(df))
        c2.metric("ปริมาณขยะรวม", f"{df['รวม'].sum():,.2f} kg")
        c3.metric("จุดเก็บข้อมูล", df["จุดทิ้งขยะ"].nunique())

        st.subheader("ปริมาณขยะแต่ละประเภท")

        total = pd.DataFrame({
            "ประเภทขยะ": [
                "ขยะพลาสติก",
                "ขวดน้ำพลาสติก",
                "ขยะกระดาษ",
                "ขยะอื่น ๆ"
            ],
            "ปริมาณ (kg)": [
                df["plastic"].sum(),
                df["bottle"].sum(),
                df["paper"].sum(),
                df["other"].sum()
            ]
        })

        fig = px.bar(
            total,
            x="ประเภทขยะ",
            y="ปริมาณ (kg)",
            color="ประเภทขยะ",
            text_auto=True
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("ปริมาณขยะแยกตามจุดทิ้ง")
        location_totals = df.groupby("จุดทิ้งขยะ")[["plastic", "bottle", "paper", "other"]].sum().reset_index()
        location_totals = location_totals.melt(
            id_vars="จุดทิ้งขยะ",
            var_name="ประเภทขยะ",
            value_name="ปริมาณ (kg)"
        )
        location_totals["ประเภทขยะ"] = location_totals["ประเภทขยะ"].map({
            "plastic": "ขยะพลาสติก",
            "bottle": "ขวดน้ำพลาสติก",
            "paper": "ขยะกระดาษ",
            "other": "ขยะอื่น ๆ"
        })
        fig_location = px.bar(
            location_totals,
            x="จุดทิ้งขยะ",
            y="ปริมาณ (kg)",
            color="ประเภทขยะ",
            barmode="group",
            text_auto=".2f"
        )
        st.plotly_chart(fig_location, use_container_width=True)

        st.subheader("ข้อมูลทั้งหมด")
        display_df = df.rename(columns={
            "ครั้งที่": "ครั้งที่เก็บข้อมูล",
            "วันที่": "วันที่",
            "จุดทิ้งขยะ": "จุดทิ้งขยะ",
            "plastic": "ขยะพลาสติก (kg)",
            "bottle": "ขวดน้ำพลาสติก (kg)",
            "paper": "ขยะกระดาษ (kg)",
            "other": "ขยะอื่น ๆ (kg)"
        })
        st.dataframe(display_df, use_container_width=True)


# =========================
# MANUAL ENTRY
# =========================

elif page == "บันทึกข้อมูล":
    st.header("📝 บันทึกข้อมูลขยะ")

    with st.form("entry_form"):
        number = st.number_input("ครั้งที่", min_value=1, step=1)
        date = st.date_input("วันที่")

        point = st.selectbox("จุดทิ้งขยะ", POINTS)

        plastic = st.number_input("ขยะพลาสติก (kg)", min_value=0.0)
        bottle = st.number_input("ขวดน้ำพลาสติก (kg)", min_value=0.0)
        paper = st.number_input("ขยะกระดาษ (kg)", min_value=0.0)
        other = st.number_input("ขยะอื่น ๆ (kg)", min_value=0.0)

        submit = st.form_submit_button("บันทึกข้อมูล")

        if submit:
            new = pd.DataFrame([{
                "ครั้งที่": number,
                "วันที่": pd.to_datetime(date),
                "จุดทิ้งขยะ": point,
                "plastic": plastic,
                "bottle": bottle,
                "paper": paper,
                "other": other
            }])

            st.session_state.records = pd.concat(
                [st.session_state.records, new],
                ignore_index=True
            )
            st.success("บันทึกข้อมูลเรียบร้อยแล้ว")


# =========================
# IMPORT FILE
# =========================

elif page == "นำเข้าไฟล์":
    st.header("📂 นำเข้าข้อมูล")

    st.write("รองรับไฟล์ Excel (.xlsx), CSV (.csv) และ PDF (.pdf) ที่มีตารางข้อมูล")
    st.info(
        "รองรับทั้งตารางทั่วไป และ Excel ที่มีหัวตาราง 2 ชั้น "
        "เช่น ตารางแยกประเภทขยะและจุดเก็บข้อมูล"
    )

    uploaded = st.file_uploader(
        "เลือกไฟล์ข้อมูล",
        type=["xlsx", "csv", "pdf"]
    )

    if uploaded:
        try:
            lower_name = uploaded.name.lower()
            if lower_name.endswith(".xlsx"):
                imported = read_excel_file(uploaded)
            elif lower_name.endswith(".pdf"):
                imported = read_pdf_file(uploaded)
            else:
                imported = read_csv_file(uploaded)

            st.success("อ่านไฟล์สำเร็จ")
            st.subheader("ตัวอย่างข้อมูล")
            st.dataframe(imported, use_container_width=True)

            st.caption(
                "หน่วยปริมาณขยะเป็น kg "
                "หากไม่มีวันที่ ระบบจะใช้เลขครั้งในการเรียงลำดับข้อมูล"
            )

            if st.button("ยืนยันนำเข้าข้อมูล"):
                st.session_state.records = pd.concat(
                    [st.session_state.records, imported],
                    ignore_index=True
                )
                st.success(
                    f"นำเข้าข้อมูลสำเร็จ {len(imported)} รายการ"
                )

        except Exception as e:
            st.error(f"ไม่สามารถอ่านไฟล์ได้: {e}")


# =========================
# ANALYSIS & PREDICTION
# =========================

elif page == "วิเคราะห์และพยากรณ์":
    st.header("📈 วิเคราะห์และพยากรณ์ปริมาณขยะ")

    df = st.session_state.records.copy()

    if len(df) < 2:
        st.warning("ต้องมีข้อมูลอย่างน้อย 2 รายการจึงจะวิเคราะห์ได้")
    else:
        df["รวม"] = df[
            ["plastic", "bottle", "paper", "other"]
        ].sum(axis=1)

        # ใช้เลขครั้งเป็นหลัก หากไม่มีวันที่จริง
        df = df.sort_values(
            ["ครั้งที่", "จุดทิ้งขยะ"]
        ).reset_index(drop=True)

        df["ลำดับ"] = range(1, len(df) + 1)

        fig = px.scatter(
            df,
            x="ลำดับ",
            y="รวม",
            color="จุดทิ้งขยะ",
            labels={
                "ลำดับ": "ลำดับข้อมูล",
                "รวม": "ปริมาณขยะ (kg)"
            },
            title="ปริมาณขยะจากข้อมูลที่บันทึก"
        )

        X = df[["ลำดับ"]]
        y = df["รวม"]

        model = LinearRegression()
        model.fit(X, y)
        predicted = model.predict(X)

        fig.add_trace(
            go.Scatter(
                x=df["ลำดับ"],
                y=predicted,
                mode="lines",
                name="เส้นแนวโน้ม"
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        r2 = r2_score(y, predicted)
        mae = mean_absolute_error(y, predicted)

        c1, c2 = st.columns(2)
        c1.metric("R²", f"{r2:.3f}")
        c2.metric("MAE", f"{mae:.2f} kg")

        next_number = len(df) + 1
        next_prediction = model.predict(
            pd.DataFrame({"ลำดับ": [next_number]})
        )[0]

        st.subheader("🔮 ผลการพยากรณ์")
        st.metric(
            "ปริมาณขยะที่คาดการณ์ในครั้งถัดไป",
            f"{max(0, next_prediction):.2f} kg"
        )

        st.caption(
            "ผลพยากรณ์เป็นค่าประมาณจากแนวโน้มข้อมูลเดิม "
            "ไม่ใช่ค่าที่รับประกันว่าจะเกิดขึ้นจริง"
        )


# =========================
# RECOMMENDATIONS
# =========================

elif page == "คำแนะนำ":
    st.header("🌱 คำแนะนำในการจัดการขยะ")

    df = st.session_state.records

    if df.empty:
        st.info("กรุณาเพิ่มข้อมูลก่อน")
    else:
        totals = {
            "ขยะพลาสติก": df["plastic"].sum(),
            "ขวดน้ำพลาสติก": df["bottle"].sum(),
            "ขยะกระดาษ": df["paper"].sum(),
            "ขยะอื่น ๆ": df["other"].sum()
        }

        largest = max(totals, key=totals.get)

        st.write(
            f"ประเภทขยะที่มีปริมาณมากที่สุดคือ **{largest}** "
            f"รวม {totals[largest]:,.2f} kg"
        )

        if largest == "ขยะพลาสติก":
            st.write(
                "ควรลดการใช้พลาสติกแบบใช้ครั้งเดียว "
                "และส่งเสริมการใช้ภาชนะที่นำกลับมาใช้ซ้ำ"
            )
        elif largest == "ขวดน้ำพลาสติก":
            st.write(
                "ควรจัดจุดรวบรวมขวดน้ำพลาสติก "
                "เพื่อส่งเข้าสู่กระบวนการรีไซเคิล"
            )
        elif largest == "ขยะกระดาษ":
            st.write(
                "ควรส่งเสริมการใช้กระดาษอย่างประหยัด "
                "และแยกกระดาษที่สามารถนำกลับมาใช้ใหม่ได้"
            )
        else:
            st.write(
                "ควรตรวจสอบประเภทขยะอื่น ๆ "
                "และจัดแยกตามประเภทเพื่อให้จัดการได้เหมาะสม"
            )
# =========================
# PDF REPORT
# =========================

def create_pdf_report(data):
    """สร้างรายงาน PDF แบบตาราง ใช้หัวข้อภาษาอังกฤษเพื่อรองรับฟอนต์มาตรฐาน"""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
    except ImportError:
        raise ValueError("กรุณาเพิ่ม reportlab ใน requirements.txt")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=landscape(A4),
        rightMargin=12*mm, leftMargin=12*mm,
        topMargin=12*mm, bottomMargin=12*mm
    )
    styles = getSampleStyleSheet()
    story = [Paragraph("Waste Data Report", styles["Title"]), Spacer(1, 8)]
    story.append(Paragraph(f"Total records: {len(data)} | Total quantity: {data[["plastic", "bottle", "paper", "other"]].sum().sum():,.2f} kg", styles["Normal"]))
    story.append(Spacer(1, 8))

    location_en = {
        "โรงอาหาร": "Cafeteria",
        "หน้าอาคารเรียนคลองเขม้า": "Khlong Khema Building",
        "ร้านค้าสวัสดิการ": "Welfare Shop"
    }
    rows = [["Round", "Disposal point", "Plastic (kg)", "Plastic bottles (kg)", "Paper (kg)", "Other (kg)"]]
    for _, row in data.iterrows():
        rows.append([
            str(int(row["ครั้งที่"])),
            location_en.get(str(row["จุดทิ้งขยะ"]), str(row["จุดทิ้งขยะ"])),
            f"{row['plastic']:.2f}", f"{row['bottle']:.2f}",
            f"{row['paper']:.2f}", f"{row['other']:.2f}"
        ])
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2e7d32")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf7ed")]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5)
    ]))
    story.append(table)
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

if not st.session_state.records.empty:
    try:
        pdf_bytes = create_pdf_report(st.session_state.records.copy())
        st.sidebar.download_button(
            "ดาวน์โหลดรายงาน PDF",
            data=pdf_bytes,
            file_name="waste_report.pdf",
            mime="application/pdf"
        )
    except Exception as pdf_error:
        st.sidebar.warning(f"สร้าง PDF ไม่สำเร็จ: {pdf_error}")


# =========================
# DOWNLOAD BACKUP
# =========================

st.sidebar.divider()
st.sidebar.subheader("💾 สำรองข้อมูล")

backup = st.session_state.records.copy()

if not backup.empty:
    csv_data = backup.to_csv(
        index=False,
        encoding="utf-8-sig"
    )

    st.sidebar.download_button(
        "ดาวน์โหลด CSV",
        data=csv_data,
        file_name="waste_data.csv",
        mime="text/csv"
    )

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:
        backup.to_excel(
            writer,
            index=False,
            sheet_name="Waste Data"
        )

    st.sidebar.download_button(
        "ดาวน์โหลด Excel",
        data=excel_buffer.getvalue(),
        file_name="waste_data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
else:
    st.sidebar.caption("ยังไม่มีข้อมูลสำหรับสำรอง")
    
