
import streamlit as st
import pandas as pd
import plotly.express as px
import io
import re
import pdfplumber

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


# =========================================
# 1. PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f0fdf4, #ecfeff);
}
h1, h2, h3 {
    color: #166534;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #dcfce7;
}
</style>
""", unsafe_allow_html=True)


# =========================================
# 2. CONSTANTS
# =========================================

WASTE_COLS = ["พลาสติก", "ขวด", "กระดาษ", "อื่นๆ"]

ALIASES = {
    "วันที่": [
        "วันที่", "วัน", "date", "วันเดือนปี",
        "วันที่บันทึก", "วันที่เก็บ"
    ],
    "จุดทิ้งขยะ": [
        "จุดทิ้งขยะ", "สถานที่", "จุดเก็บขยะ",
        "จุดรวบรวมขยะ", "บริเวณ", "location",
        "place", "site", "จุด", "ระบุสถานที่"
    ],
    "ครั้งที่": [
        "ครั้งที่", "ครั้ง", "รอบ", "ลำดับ", "no", "ครั้งที่เก็บ"
    ],
    "พลาสติก": [
        "พลาสติก", "plastic", "plastic waste"
    ],
    "ขวด": [
        "ขวด", "ขวดพลาสติก", "bottle", "bottles"
    ],
    "กระดาษ": [
        "กระดาษ", "paper", "paper waste"
    ],
    "อื่นๆ": [
        "อื่นๆ", "อื่น ๆ", "อื่น", "other", "others"
    ],
    "ประเภทขยะ": [
        "ประเภทขยะ", "ชนิดขยะ", "ประเภท", "waste type", "category"
    ],
    "ปริมาณ": [
        "ปริมาณ", "น้ำหนัก", "จำนวน", "weight",
        "quantity", "amount", "kg", "กิโลกรัม"
    ]
}

OUTPUT_COLUMNS = [
    "วันที่", "จุดทิ้งขยะ"
] + WASTE_COLS + ["รวม", "ครั้งที่"]


if "waste_data" not in st.session_state:
    st.session_state.waste_data = pd.DataFrame(
        columns=OUTPUT_COLUMNS
    )


# =========================================
# 3. HEADER CLEANING
# =========================================

def clean_text(value):
    if pd.isna(value):
        return ""

    text = str(value).strip().lower()
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def match_column(value):
    text = clean_text(value)

    for standard, aliases in ALIASES.items():
        for alias in aliases:
            alias = clean_text(alias)

            if text == alias:
                return standard

    # รองรับหัวตารางที่มีคำเพิ่มเติม
    for standard, aliases in ALIASES.items():
        for alias in aliases:
            alias = clean_text(alias)

            if len(alias) >= 4 and alias in text:
                return standard

    return str(value).strip()


def clean_number(value):
    if pd.isna(value):
        return 0.0

    text = str(value).strip()

    if text in ["", "-", "nan", "None"]:
        return 0.0

    text = text.replace(",", "")
    text = re.sub(r"(?i)kg|กิโลกรัม", "", text)
    text = re.sub(r"[^0-9.\-]", "", text)

    try:
        return float(text)
    except ValueError:
        return 0.0


def clean_dataframe_headers(df):
    df = df.copy()

    new_columns = []
    for col in df.columns:
        new_columns.append(match_column(col))

    df.columns = new_columns

    return df


# =========================================
# 4. MULTI-ROW EXCEL HEADER
# =========================================

def read_excel_sheet(uploaded_file, sheet_name):
    raw = pd.read_excel(
        uploaded_file,
        sheet_name=sheet_name,
        header=None
    )

    if raw.empty:
        return None

    # ทดลองหาหัวตารางใน 5 แถวแรก
    for header_row in range(min(5, len(raw))):

        headers = []

        for col_index in range(raw.shape[1]):
            parts = []

            for row_index in range(header_row + 1):
                value = raw.iat[row_index, col_index]

                if pd.notna(value):
                    value = str(value).strip()
                    if value and value not in parts:
                        parts.append(value)

            headers.append(" ".join(parts))

        mapped = [match_column(x) for x in headers]

        has_date = "วันที่" in mapped
        has_location = "จุดทิ้งขยะ" in mapped
        has_waste = any(x in WASTE_COLS for x in mapped)

        if (has_date or "ครั้งที่" in mapped) and (
            has_location or has_waste
        ):
            data = raw.iloc[header_row + 1:].copy()
            data.columns = headers
            data = clean_dataframe_headers(data)
            return data

    # ถ้าหาหัวตารางหลายแถวไม่เจอ ให้ลองหัวตารางแถวแรก
    data = pd.read_excel(
        uploaded_file,
        sheet_name=sheet_name
    )

    return clean_dataframe_headers(data)


# =========================================
# 5. DATA PREPARATION
# =========================================

def prepare_data(df):
    if df is None or df.empty:
        return None

    df = clean_dataframe_headers(df)

    # ตัดคอลัมน์ชื่อซ้ำ
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Long format
    if "ประเภทขยะ" in df.columns and "ปริมาณ" in df.columns:

        df["ปริมาณ"] = df["ปริมาณ"].apply(clean_number)

        if "วันที่" not in df.columns:
            return None

        if "จุดทิ้งขยะ" not in df.columns:
            return None

        df["ประเภทขยะ"] = df["ประเภทขยะ"].astype(str).str.strip()

        category_map = {
            "plastic": "พลาสติก",
            "พลาสติก": "พลาสติก",
            "bottle": "ขวด",
            "bottles": "ขวด",
            "ขวด": "ขวด",
            "paper": "กระดาษ",
            "กระดาษ": "กระดาษ",
            "other": "อื่นๆ",
            "others": "อื่นๆ",
            "อื่นๆ": "อื่นๆ",
            "อื่น ๆ": "อื่นๆ"
        }

        df["ประเภทขยะ"] = df["ประเภทขยะ"].apply(
            lambda x: category_map.get(clean_text(x), x)
        )

        df = df[df["ประเภทขยะ"].isin(WASTE_COLS)]

        df = df.pivot_table(
            index=["วันที่", "จุดทิ้งขยะ"],
            columns="ประเภทขยะ",
            values="ปริมาณ",
            aggfunc="sum",
            fill_value=0
        ).reset_index()

        df.columns.name = None

    # ตรวจสอบวันที่
    if "วันที่" not in df.columns:
        return None

    # ตรวจสอบสถานที่
    if "จุดทิ้งขยะ" not in df.columns:
        return None

    # ตรวจสอบคอลัมน์ขยะ
    if not any(col in df.columns for col in WASTE_COLS):
        return None

    for col in WASTE_COLS:
        if col not in df.columns:
            df[col] = 0

        df[col] = df[col].apply(clean_number)

    df["วันที่"] = pd.to_datetime(
        df["วันที่"],
        errors="coerce",
        dayfirst=True
    )

    df = df.dropna(subset=["วันที่"])

    if df.empty:
        return None

    df["จุดทิ้งขยะ"] = (
        df["จุดทิ้งขยะ"]
        .astype(str)
        .str.strip()
    )

    df = df[
        df["จุดทิ้งขยะ"].notna()
        & (df["จุดทิ้งขยะ"] != "")
        & (df["จุดทิ้งขยะ"].str.lower() != "nan")
    ]

    if df.empty:
        return None

    df["รวม"] = df[WASTE_COLS].sum(axis=1)

    if "ครั้งที่" not in df.columns:
        df = df.sort_values("วันที่")
        unique_dates = sorted(df["วันที่"].unique())

        date_number = {
            date: i + 1
            for i, date in enumerate(unique_dates)
        }

        df["ครั้งที่"] = df["วันที่"].map(date_number)

    else:
        df["ครั้งที่"] = pd.to_numeric(
            df["ครั้งที่"],
            errors="coerce"
        )

        if df["ครั้งที่"].isna().all():
            df = df.sort_values("วันที่")
            unique_dates = sorted(df["วันที่"].unique())

            date_number = {
                date: i + 1
                for i, date in enumerate(unique_dates)
            }

            df["ครั้งที่"] = df["วันที่"].map(date_number)
        else:
            df["ครั้งที่"] = df["ครั้งที่"].fillna(0)

    return df[OUTPUT_COLUMNS].sort_values(
        ["วันที่", "จุดทิ้งขยะ"]
    ).reset_index(drop=True)


# =========================================
# 6. EXCEL IMPORT
# =========================================

def read_excel_file(file):
    try:
        file.seek(0)

        sheets = pd.ExcelFile(file)
        errors = []

        for sheet_name in sheets.sheet_names:
            try:
                file.seek(0)
                raw = read_excel_sheet(file, sheet_name)
                result = prepare_data(raw)

                if result is not None and not result.empty:
                    return result

            except Exception as error:
                errors.append(f"{sheet_name}: {error}")

        return None

    except Exception as error:
        st.error(f"อ่าน Excel ไม่สำเร็จ: {error}")
        return None


# =========================================
# 7. CSV IMPORT
# =========================================

def read_csv_file(file):
    try:
        file.seek(0)

        try:
            df = pd.read_csv(file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            file.seek(0)
            df = pd.read_csv(file, encoding="cp874")

        return prepare_data(df)

    except Exception as error:
        st.error(f"อ่าน CSV ไม่สำเร็จ: {error}")
        return None


# =========================================
# 8. PDF IMPORT
# =========================================

def read_pdf_file(file):
    try:
        all_tables = []

        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()

                for table in tables:
                    if not table or len(table) < 2:
                        continue

                    # ใช้แถวแรกเป็นหัวตาราง
                    headers = table[0]

                    df = pd.DataFrame(
                        table[1:],
                        columns=headers
                    )

                    all_tables.append(df)

        for df in all_tables:
            result = prepare_data(df)

            if result is not None and not result.empty:
                return result

        return None

    except Exception as error:
        st.error(f"อ่าน PDF ไม่สำเร็จ: {error}")
        return None


# =========================================
# 9. ADD DATA
# =========================================

def add_data(new_data):
    if new_data is None or new_data.empty:
        return

    current = st.session_state.waste_data

    combined = pd.concat(
        [current, new_data],
        ignore_index=True
    )

    combined = combined.drop_duplicates()

    combined = combined.sort_values(
        ["วันที่", "จุดทิ้งขยะ"]
    ).reset_index(drop=True)

    st.session_state.waste_data = combined


# =========================================
# 10. TREND ANALYSIS
# =========================================

def analyze_trend(df):
    trend = (
        df.groupby("ครั้งที่", as_index=False)["รวม"]
        .sum()
        .sort_values("ครั้งที่")
    )

    if len(trend) < 2:
        return trend, "ข้อมูลยังไม่เพียงพอสำหรับวิเคราะห์แนวโน้ม"

    model = LinearRegression()

    model.fit(
        trend[["ครั้งที่"]],
        trend["รวม"]
    )

    slope = model.coef_[0]

    if slope > 0.01:
        message = "ปริมาณขยะมีแนวโน้มเพิ่มขึ้น"
    elif slope < -0.01:
        message = "ปริมาณขยะมีแนวโน้มลดลง"
    else:
        message = "ปริมาณขยะมีแนวโน้มคงที่"

    return trend, message


# =========================================
# 11. PDF REPORT
# =========================================

def create_pdf_report(df, trend_message):
    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()
    content = []

    content.append(
        Paragraph("Waste Predictive Model Report", styles["Title"])
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            f"Report date: {pd.Timestamp.today().strftime('%d/%m/%Y')}",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    summary = [
        ["Item", "Value"],
        ["Total waste (kg)", f"{df['รวม'].sum():,.2f}"],
        ["Average waste (kg)", f"{df['รวม'].mean():,.2f}"],
        ["Number of locations", str(df["จุดทิ้งขยะ"].nunique())],
        ["Number of records", str(len(df))]
    ]

    table = Table(summary, colWidths=[240, 220])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    content.append(table)
    content.append(Spacer(1, 20))

    content.append(
        Paragraph("Trend Analysis", styles["Heading2"])
    )

    content.append(
        Paragraph(trend_message, styles["Normal"])
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph("Waste Details (First 30 records)", styles["Heading2"])
    )

    details = [[
        "Date", "Location", "Plastic", "Bottle",
        "Paper", "Other", "Total"
    ]]

    for _, row in df.head(30).iterrows():
        details.append([
            row["วันที่"].strftime("%d/%m/%Y"),
            str(row["จุดทิ้งขยะ"])[:18],
            f'{row["พลาสติก"]:.2f}',
            f'{row["ขวด"]:.2f}',
            f'{row["กระดาษ"]:.2f}',
            f'{row["อื่นๆ"]:.2f}',
            f'{row["รวม"]:.2f}'
        ])

    detail_table = Table(
        details,
        repeatRows=1,
        colWidths=[65, 100, 48, 48, 48, 48, 55]
    )

    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("PADDING", (0, 0), (-1, -1), 5)
    ]))

    content.append(detail_table)

    document.build(content)

    buffer.seek(0)
    return buffer


# =========================================
# 12. SIDEBAR
# =========================================

st.title("♻️ Waste Predictive Model")

st.caption(
    "ระบบบันทึก วิเคราะห์ และพยากรณ์ปริมาณขยะ"
)

menu = st.sidebar.radio(
    "เมนูหลัก",
    [
        "Dashboard",
        "บันทึกข้อมูล",
        "นำเข้าไฟล์",
        "วิเคราะห์และพยากรณ์",
        "คำแนะนำ"
    ]
)


# =========================================
# 13. DASHBOARD
# =========================================

if menu == "Dashboard":

    st.header("Dashboard")

    df = st.session_state.waste_data

    if df.empty:
        st.info("ยังไม่มีข้อมูล กรุณาบันทึกหรือนำเข้าไฟล์ก่อน")

    else:
        c1, c2, c3 = st.columns(3)

        c1.metric(
            "ปริมาณขยะทั้งหมด",
            f"{df['รวม'].sum():,.2f} kg"
        )

        c2.metric(
            "ค่าเฉลี่ยต่อรายการ",
            f"{df['รวม'].mean():,.2f} kg"
        )

        c3.metric(
            "จำนวนจุดทิ้งขยะ",
            df["จุดทิ้งขยะ"].nunique()
        )

        location_data = (
            df.groupby("จุดทิ้งขยะ", as_index=False)["รวม"]
            .sum()
        )

        st.subheader("เปรียบเทียบปริมาณขยะแต่ละจุด")

        fig = px.bar(
            location_data,
            x="จุดทิ้งขยะ",
            y="รวม",
            text="รวม",
            title="ปริมาณขยะตามจุดทิ้งขยะ",
            color_discrete_sequence=["#16a34a"]
        )

        fig.update_traces(
            texttemplate="%{text:.2f} kg",
            textposition="outside"
        )

        fig.update_layout(
            yaxis_title="ปริมาณขยะ (kg)",
            xaxis_title="จุดทิ้งขยะ",
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("ข้อมูลทั้งหมด")
        st.dataframe(df, use_container_width=True)


# =========================================
# 14. MANUAL ENTRY
# =========================================

elif menu == "บันทึกข้อมูล":

    st.header("บันทึกข้อมูลขยะ")

    with st.form("waste_form"):

        date = st.date_input("วันที่")

        location = st.selectbox(
            "จุดทิ้งขยะ",
            [
                "โรงอาหาร",
                "หน้าอาคารเรียนคลองเขม้า",
                "ร้านค้าสวัสดิการ",
                "อื่นๆ"
            ]
        )

        if location == "อื่นๆ":
            location = st.text_input("ระบุสถานที่")

        st.subheader("ปริมาณขยะ (kg)")

        plastic = st.number_input("พลาสติก", min_value=0.0, step=0.1)
        bottle = st.number_input("ขวด", min_value=0.0, step=0.1)
        paper = st.number_input("กระดาษ", min_value=0.0, step=0.1)
        other = st.number_input("อื่นๆ", min_value=0.0, step=0.1)

        submitted = st.form_submit_button("บันทึกข้อมูล")

        if submitted:

            if not str(location).strip():
                st.error("กรุณาระบุสถานที่")

            else:
                old = st.session_state.waste_data

                next_number = (
                    int(old["ครั้งที่"].max()) + 1
                    if not old.empty else 1
                )

                new_row = pd.DataFrame([{
                    "วันที่": pd.to_datetime(date),
                    "จุดทิ้งขยะ": location,
                    "พลาสติก": plastic,
                    "ขวด": bottle,
                    "กระดาษ": paper,
                    "อื่นๆ": other,
                    "รวม": plastic + bottle + paper + other,
                    "ครั้งที่": next_number
                }])

                add_data(new_row)
                st.success("บันทึกข้อมูลสำเร็จ")


# =========================================
# 15. IMPORT FILES
# =========================================

elif menu == "นำเข้าไฟล์":

    st.header("นำเข้าข้อมูลจากไฟล์")

    st.write(
        "รองรับไฟล์ Excel, CSV และ PDF"
    )

    uploaded_file = st.file_uploader(
        "เลือกไฟล์ข้อมูล",
        type=["xlsx", "xls", "csv", "pdf"]
    )

    if uploaded_file is not None:

        name = uploaded_file.name.lower()

        if name.endswith((".xlsx", ".xls")):
            imported = read_excel_file(uploaded_file)

        elif name.endswith(".csv"):
            imported = read_csv_file(uploaded_file)

        elif name.endswith(".pdf"):
            imported = read_pdf_file(uploaded_file)

        else:
            imported = None

        if imported is not None and not imported.empty:

            st.success("อ่านข้อมูลจากไฟล์สำเร็จ")

            st.subheader("ตรวจสอบข้อมูลก่อนนำเข้า")
            st.dataframe(imported, use_container_width=True)

            if st.button("ยืนยันนำเข้าข้อมูล"):
                add_data(imported)
                st.success("นำเข้าข้อมูลเรียบร้อยแล้ว")

        else:
            st.error(
                "ระบบยังอ่านข้อมูลจากไฟล์นี้ไม่ได้ "
                "กรุณาตรวจสอบชื่อคอลัมน์ วันที่ สถานที่ "
                "และตัวเลขปริมาณขยะ"
            )

            if name.endswith(".pdf"):
                st.warning(
                    "PDF ที่เป็นภาพสแกนหรือภาพถ่าย "
                    "ยังไม่รองรับการอ่านข้อความด้วย OCR"
                )


# =========================================
# 16. ANALYSIS AND PREDICTION
# =========================================

elif menu == "วิเคราะห์และพยากรณ์":

    st.header("วิเคราะห์และพยากรณ์ปริมาณขยะ")

    df = st.session_state.waste_data

    if df.empty:
        st.info("กรุณานำเข้าหรือบันทึกข้อมูลก่อน")

    else:

        trend, trend_message = analyze_trend(df)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("ขยะรวม", f"{df['รวม'].sum():,.2f} kg")
        c2.metric("ค่าเฉลี่ย", f"{df['รวม'].mean():,.2f} kg")
        c3.metric("จำนวนจุด", df["จุดทิ้งขยะ"].nunique())
        c4.metric("จำนวนรายการ", len(df))

        st.subheader("1. กราฟแท่งเปรียบเทียบปริมาณขยะ")

        location_data = (
            df.groupby("จุดทิ้งขยะ", as_index=False)["รวม"]
            .sum()
        )

        fig_bar = px.bar(
            location_data,
            x="จุดทิ้งขยะ",
            y="รวม",
            text="รวม",
            color_discrete_sequence=["#16a34a"]
        )

        fig_bar.update_traces(
            texttemplate="%{text:.2f} kg",
            textposition="outside"
        )

        fig_bar.update_layout(
            yaxis_title="ปริมาณขยะ (kg)",
            xaxis_title="จุดทิ้งขยะ",
            plot_bgcolor="white",
            paper_bgcolor="white"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("2. กราฟแนวโน้มปริมาณขยะ")

        fig_line = px.line(
            trend,
            x="ครั้งที่",
            y="รวม",
            markers=True,
            title="แนวโน้มปริมาณขยะ"
        )

        if len(trend) >= 2:

            trend_model = LinearRegression()

            trend_model.fit(
                trend[["ครั้งที่"]],
                trend["รวม"]
            )

            trend["แนวโน้ม"] = trend_model.predict(
                trend[["ครั้งที่"]]
            )
            fig_line.add_scatter(
                x=trend["ครั้งที่"],
                y=trend["แนวโน้ม"],
                mode="lines",
                name="เส้นแนวโน้ม"
            )

        fig_line.update_layout(
            xaxis_title="ครั้งที่",
            yaxis_title="ปริมาณขยะ (kg)",
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(fig_line, use_container_width=True)
        st.plotly_chart(fig_line, use_container_width=True)

        st.info(f"สรุปแนวโน้ม: {trend_message}")

        st.subheader("3. Linear Regression")

        if len(trend) >= 2:

            x = trend[["ครั้งที่"]]
            y = trend["รวม"]

            model = LinearRegression()
            model.fit(x, y)

            predicted = model.predict(x)

            r2 = r2_score(y, predicted)
            mae = mean_absolute_error(y, predicted)

            a, b = st.columns(2)

            a.metric("R² Score", f"{r2:.4f}")
            b.metric("MAE", f"{mae:.2f} kg")
            next_number = int(trend["ครั้งที่"].max()) + 1

            next_prediction = model.predict(
                pd.DataFrame({"ครั้งที่": [next_number]})
            )[0]

            st.subheader("4. ผลการพยากรณ์")

            st.metric(
                f"คาดการณ์ปริมาณขยะครั้งที่ {next_number}",
                f"{max(0, next_prediction):,.2f} kg"
            )

            st.caption(
                "ค่าพยากรณ์เป็นค่าประมาณจากแนวโน้มข้อมูลเดิม"
            )
            else:
            st.warning(
                "ต้องมีข้อมูลอย่างน้อย 2 ครั้ง "
                "เพื่อคำนวณ Linear Regression"
            )

        st.subheader("5. ตารางข้อมูล")
        st.dataframe(df, use_container_width=True)

        st.divider()

        st.subheader("ดาวน์โหลดรายงาน PDF")

        pdf_data = create_pdf_report(df, trend_message)

        st.download_button(
            "ดาวน์โหลดรายงาน PDF",
            data=pdf_data,
    file_name="waste_report.pdf",
            mime="application/pdf"
        )


# =========================================
# 17. RECOMMENDATIONS
# =========================================

elif menu == "คำแนะนำ":

    st.header("คำแนะนำในการจัดการขยะ")

    df = st.session_state.waste_data

    if df.empty:
        st.info("ยังไม่มีข้อมูล")
        elif menu == "คำแนะนำ":

    st.header("คำแนะนำในการจัดการขยะ")

    df = st.session_state.waste_data

    if df.empty:
        st.info("ยังไม่มีข้อมูล")

    else:

        waste_summary = df[WASTE_COLS].sum()
        highest = waste_summary.idxmax()

        st.metric(
            "ประเภทขยะที่มีปริมาณมากที่สุด",
            highest,
            f"{waste_summary[highest]:,.2f} kg"
        )
recommendations = {
            "พลาสติก": "ควรลดการใช้พลาสติกแบบใช้ครั้งเดียว และส่งเสริมการใช้ซ้ำ",
            "ขวด": "ควรจัดจุดแยกขวดเพื่อส่งเสริมการรีไซเคิล",
            "กระดาษ": "ควรใช้กระดาษอย่างคุ้มค่าและนำกลับมารีไซเคิล",
            "อื่นๆ": "ควรสำรวจประเภทขยะเพิ่มเติมและจัดถังแยกให้เหมาะสม"
        }

        st.success(recommendations[highest])

        summary_df = waste_summary.reset_index()
        summary_df.columns = ["ประเภทขยะ", "ปริมาณ"]

        fig = px.bar(
            summary_df,
            x="ประเภทขยะ",
            y="ปริมาณ",
            text="ปริมาณ",
            color_discrete_sequence=["#16a34a"]
        )

        fig.update_traces(
            texttemplate="%{text:.2f} kg",
            textposition="outside"
        )

        fig.update_layout(
            yaxis_title="ปริมาณขยะ (kg)",
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)
# =========================================
# 18. FOOTER
# =========================================

st.sidebar.divider()
st.sidebar.caption("♻️ Waste Predictive Model")
st.sidebar.caption("ระบบวิเคราะห์และพยากรณ์ปริมาณขยะ")

        
