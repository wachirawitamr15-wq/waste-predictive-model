
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pdfplumber
import io
import re
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm


# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide"
)


# =====================================
# DESIGN
# =====================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f0fdf4, #ecfeff);
}
h1, h2, h3 {
    color: #166534;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #dcfce7;
}
.stButton button {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# CONSTANTS
# =====================================

WASTE_COLS = ["พลาสติก", "ขวด", "กระดาษ", "อื่นๆ"]

DEFAULT_LOCATIONS = [
    "โรงอาหาร",
    "หน้าอาคารเรียนคลองเขม้า",
    "ร้านค้าสวัสดิการ"
]

COLUMN_ALIASES = {
    "วันที่": ["วันที่", "date", "วัน", "วัน/เดือน/ปี"],
    "จุดทิ้งขยะ": [
        "จุดทิ้งขยะ", "สถานที่", "จุดเก็บขยะ",
        "location", "place", "จุด"
    ],
    "ครั้งที่": ["ครั้งที่", "ครั้ง", "รอบ", "ลำดับ", "no"],
    "พลาสติก": ["พลาสติก", "plastic", "plastic waste"],
    "ขวด": ["ขวด", "ขวดพลาสติก", "bottle", "bottles"],
    "กระดาษ": ["กระดาษ", "paper"],
    "อื่นๆ": ["อื่นๆ", "อื่น ๆ", "อื่น", "other", "others"],
    "ประเภทขยะ": ["ประเภทขยะ", "ชนิดขยะ", "waste type", "category"],
    "ปริมาณ": ["ปริมาณ", "น้ำหนัก", "quantity", "weight", "kg"]
}


# =====================================
# SESSION STATE
# =====================================

if "waste_data" not in st.session_state:
    st.session_state.waste_data = pd.DataFrame(
        columns=["วันที่", "จุดทิ้งขยะ"] + WASTE_COLS + ["รวม", "ครั้งที่"]
    )


# =====================================
# DATA CLEANING
# =====================================

def clean_column_name(name):
    name = str(name).strip().lower()
    name = name.replace("\n", " ")
    name = re.sub(r"\s+", " ", name)
    return name


def standardize_columns(df):
    df = df.copy()
    rename = {}

    for col in df.columns:
        cleaned = clean_column_name(col)

        for standard, aliases in COLUMN_ALIASES.items():
            alias_list = [clean_column_name(x) for x in aliases]

            if cleaned in alias_list:
                rename[col] = standard
                break

    df = df.rename(columns=rename)
    return df


def convert_number(series):
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("kg", "", case=False, regex=False)
        .str.strip(),
        errors="coerce"
    ).fillna(0)


def prepare_data(df):
    if df is None or df.empty:
        return None

    df = df.copy()
    df = standardize_columns(df)

    # Long format: date, location, category, quantity
    if "ประเภทขยะ" in df.columns and "ปริมาณ" in df.columns:

        df["ปริมาณ"] = convert_number(df["ปริมาณ"])

        if "วันที่" not in df.columns:
            df["วันที่"] = pd.Timestamp.today().normalize()

        if "จุดทิ้งขยะ" not in df.columns:
            df["จุดทิ้งขยะ"] = "ไม่ระบุ"

        pivot = df.pivot_table(
            index=["วันที่", "จุดทิ้งขยะ"],
            columns="ประเภทขยะ",
            values="ปริมาณ",
            aggfunc="sum",
            fill_value=0
        ).reset_index()

        pivot.columns.name = None
        df = pivot

    # Date fallback
    if "วันที่" not in df.columns:
        if "ครั้งที่" in df.columns:
            df["วันที่"] = pd.Timestamp.today().normalize()
        else:
            return None

    # Location fallback
    if "จุดทิ้งขยะ" not in df.columns:
        df["จุดทิ้งขยะ"] = "ไม่ระบุ"

    # Waste columns
    for col in WASTE_COLS:
        if col not in df.columns:
            df[col] = 0

        df[col] = convert_number(df[col])

    df["วันที่"] = pd.to_datetime(
        df["วันที่"], errors="coerce", dayfirst=True
    )

    df = df.dropna(subset=["วันที่"])

    if df.empty:
        return None

    df["จุดทิ้งขยะ"] = df["จุดทิ้งขยะ"].astype(str).str.strip()

    df["รวม"] = df[WASTE_COLS].sum(axis=1)

    if "ครั้งที่" not in df.columns:
        df = df.sort_values("วันที่")
        df["ครั้งที่"] = range(1, len(df) + 1)
    else:
        df["ครั้งที่"] = pd.to_numeric(
            df["ครั้งที่"], errors="coerce"
        )

        if df["ครั้งที่"].isna().all():
            df = df.sort_values("วันที่")
            df["ครั้งที่"] = range(1, len(df) + 1)
        else:
            df["ครั้งที่"] = df["ครั้งที่"].fillna(0)

    return df[
        ["วันที่", "จุดทิ้งขยะ"] + WASTE_COLS + ["รวม", "ครั้งที่"]
    ].sort_values(["วันที่", "จุดทิ้งขยะ"])


# =====================================
# EXCEL READER
# =====================================

def read_excel_file(uploaded_file):
    try:
        sheets = pd.read_excel(
            uploaded_file,
            sheet_name=None
        )

        for sheet_name, df in sheets.items():
            result = prepare_data(df)

            if result is not None and not result.empty:
                return result

        return None

    except Exception as e:
        st.error(f"ไม่สามารถอ่าน Excel ได้: {e}")
        return None


# =====================================
# CSV READER
# =====================================

def read_csv_file(uploaded_file):
    try:
        uploaded_file.seek(0)

        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="cp874")

        return prepare_data(df)

    except Exception as e:
        st.error(f"ไม่สามารถอ่าน CSV ได้: {e}")
        return None


# =====================================
# PDF READER
# =====================================

def read_pdf_file(uploaded_file):
    try:
        all_tables = []

        with pdfplumber.open(uploaded_file) as pdf:

            for page in pdf.pages:
                tables = page.extract_tables()

                for table in tables:
                    if table and len(table) > 1:
                        df = pd.DataFrame(
                            table[1:],
                            columns=table[0]
                        )
                        all_tables.append(df)

        if not all_tables:
            return None

        for table_df in all_tables:
            result = prepare_data(table_df)

            if result is not None and not result.empty:
                return result

        return None

    except Exception as e:
        st.error(f"ไม่สามารถอ่าน PDF ได้: {e}")
        return None


# =====================================
# ADD DATA
# =====================================

def add_data(data):
    if data is None or data.empty:
        return

    if st.session_state.waste_data.empty:
        st.session_state.waste_data = data.copy()
    else:
        st.session_state.waste_data = pd.concat(
            [st.session_state.waste_data, data],
            ignore_index=True
        )

    st.session_state.waste_data = (
        st.session_state.waste_data
        .drop_duplicates()
        .sort_values("วันที่")
        .reset_index(drop=True)
    )


# =====================================
# CHART FUNCTIONS
# =====================================

def make_bar_chart(df, x, y, title):
    fig = px.bar(
        df,
        x=x,
        y=y,
        text=y,
        title=title,
        color_discrete_sequence=["#16a34a"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f} kg",
        textposition="outside"
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis_title="ปริมาณขยะ (kg)",
        xaxis_title="",
        title_x=0.02
    )

    return fig


# =====================================
# TREND ANALYSIS
# =====================================

def analyze_trend(df):
    trend_data = (
        df.groupby("ครั้งที่")["รวม"]
        .sum()
        .reset_index()
        .sort_values("ครั้งที่")
    )

    if len(trend_data) < 2:
        return trend_data, "มีข้อมูลไม่เพียงพอสำหรับวิเคราะห์แนวโน้ม"

    x = trend_data[["ครั้งที่"]]
    y = trend_data["รวม"]

    model = LinearRegression()
    model.fit(x, y)

    slope = model.coef_[0]

    if slope > 0.01:
        message = "ปริมาณขยะมีแนวโน้มเพิ่มขึ้น"
    elif slope < -0.01:
        message = "ปริมาณขยะมีแนวโน้มลดลง"
    else:
        message = "ปริมาณขยะมีแนวโน้มคงที่"

    return trend_data, message


# =====================================
# PDF REPORT
# =====================================

def create_pdf_report(df, trend_message):
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph("Waste Predictive Model Report", styles["Title"])
    )

    elements.append(Spacer(1, 15))

    total = df["รวม"].sum()
    average = df["รวม"].mean()
    locations = df["จุดทิ้งขยะ"].nunique()

    summary = [
        ["Summary", "Value"],
        ["Total waste (kg)", f"{total:.2f}"],
        ["Average waste (kg)", f"{average:.2f}"],
        ["Number of locations", str(locations)],
        ["Number of records", str(len(df))]
    ]

    table = Table(summary, colWidths=[8 * cm, 7 * cm])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("Trend Analysis", styles["Heading2"])
    )

    elements.append(
        Paragraph(trend_message, styles["BodyText"])
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("Waste Data", styles["Heading2"])
    )

    detail = [["Date", "Location", "Plastic", "Bottle",
               "Paper", "Other", "Total (kg)"]]

    for _, row in df.head(30).iterrows():
        detail.append([
            row["วันที่"].strftime("%d/%m/%Y"),
            str(row["จุดทิ้งขยะ"])[:20],
            f'{row["พลาสติก"]:.2f}',
            f'{row["ขวด"]:.2f}',
            f'{row["กระดาษ"]:.2f}',
            f'{row["อื่นๆ"]:.2f}',
            f'{row["รวม"]:.2f}'
        ])

    detail_table = Table(
        detail,
        repeatRows=1,
        colWidths=[2.2*cm, 3.2*cm, 1.6*cm, 1.6*cm,
                   1.6*cm, 1.6*cm, 2.2*cm]
    )

    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("PADDING", (0, 0), (-1, -1), 5)
    ]))

    elements.append(detail_table)

    doc.build(elements)

    buffer.seek(0)
    return buffer


# =====================================
# HEADER
# =====================================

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


# =====================================
# DASHBOARD
# =====================================

if menu == "Dashboard":

    st.header("Dashboard")

    df = st.session_state.waste_data

    if df.empty:
        st.info("ยังไม่มีข้อมูล กรุณาบันทึกหรือนำเข้าไฟล์ก่อน")
    else:
        c1, c2, c3 = st.columns(3)

        c1.metric("ปริมาณขยะทั้งหมด", f"{df['รวม'].sum():,.2f} kg")
        c2.metric("ค่าเฉลี่ยต่อรายการ", f"{df['รวม'].mean():,.2f} kg")
        c3.metric("จำนวนจุดทิ้งขยะ", df["จุดทิ้งขยะ"].nunique())

        st.subheader("ปริมาณขยะตามจุดทิ้งขยะ")

        location_data = (
            df.groupby("จุดทิ้งขยะ")["รวม"]
            .sum()
            .reset_index()
        )

        st.plotly_chart(
            make_bar_chart(
                location_data,
                "จุดทิ้งขยะ",
                "รวม",
                "เปรียบเทียบปริมาณขยะ"
            ),
            use_container_width=True
        )

        st.subheader("ข้อมูลล่าสุด")
        st.dataframe(df, use_container_width=True)


# =====================================
# MANUAL DATA ENTRY
# =====================================

elif menu == "บันทึกข้อมูล":

    st.header("บันทึกข้อมูลขยะ")

    with st.form("waste_form"):

        date = st.date_input("วันที่")
        location = st.selectbox(
            "จุดทิ้งขยะ",
            DEFAULT_LOCATIONS + ["อื่นๆ"]
        )

        if location == "อื่นๆ":
            location = st.text_input("ระบุจุดทิ้งขยะ")

        st.subheader("ปริมาณขยะ (kg)")

        plastic = st.number_input("พลาสติก", min_value=0.0, step=0.1)
        bottle = st.number_input("ขวด", min_value=0.0, step=0.1)
        paper = st.number_input("กระดาษ", min_value=0.0, step=0.1)
        other = st.number_input("อื่นๆ", min_value=0.0, step=0.1)

        submitted = st.form_submit_button("บันทึกข้อมูล")

        if submitted:
            if not str(location).strip():
                st.error("กรุณาระบุจุดทิ้งขยะ")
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
                st.success("บันทึกข้อมูลเรียบร้อยแล้ว")


# =====================================
# FILE IMPORT
# =====================================

elif menu == "นำเข้าไฟล์":

    st.header("นำเข้าข้อมูลจากไฟล์")

    st.write(
        "รองรับไฟล์ Excel (.xlsx), CSV (.csv) และ PDF (.pdf)"
    )

    uploaded_file = st.file_uploader(
        "เลือกไฟล์ที่ต้องการนำเข้า",
        type=["xlsx", "xls", "csv", "pdf"]
    )

    if uploaded_file is not None:

        file_name = uploaded_file.name.lower()

        if file_name.endswith((".xlsx", ".xls")):
            imported_data = read_excel_file(uploaded_file)

        elif file_name.endswith(".csv"):
            imported_data = read_csv_file(uploaded_file)

        elif file_name.endswith(".pdf"):
            imported_data = read_pdf_file(uploaded_file)

        else:
            imported_data = None

        if imported_data is not None and not imported_data.empty:

            st.success("อ่านข้อมูลจากไฟล์สำเร็จ")

            st.subheader("ตัวอย่างข้อมูลที่อ่านได้")
            st.dataframe(imported_data, use_container_width=True)

            if st.button("นำข้อมูลเข้าสู่ระบบ"):
                add_data(imported_data)
                st.success("นำเข้าข้อมูลเรียบร้อยแล้ว")

        elif file_name.endswith(".pdf"):
            st.warning(
                "ยังไม่สามารถอ่านตารางจาก PDF นี้ได้ "
                "กรุณาตรวจสอบว่า PDF มีตารางและข้อความที่เลือกได้ "
                "ไม่ใช่ภาพสแกน"
            )

        else:
            st.error(
                "ไม่พบข้อมูลที่ระบบรองรับ "
                "กรุณาตรวจสอบหัวตารางและรูปแบบข้อมูล"
            )


# =====================================
# ANALYSIS AND PREDICTION
# =====================================

elif menu == "วิเคราะห์และพยากรณ์":

    st.header("วิเคราะห์และพยากรณ์ปริมาณขยะ")

    df = st.session_state.waste_data

    if df.empty:
        st.info("กรุณาเพิ่มข้อมูลก่อนเริ่มวิเคราะห์")
    else:

        total = df["รวม"].sum()
        average = df["รวม"].mean()

        trend_data, trend_message = analyze_trend(df)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("ขยะรวม", f"{total:,.2f} kg")
        c2.metric("ค่าเฉลี่ย", f"{average:,.2f} kg")
        c3.metric("จำนวนจุด", df["จุดทิ้งขยะ"].nunique())
        c4.metric("จำนวนข้อมูล", len(df))

        st.subheader("1. เปรียบเทียบปริมาณขยะ")

        location_data = (
            df.groupby("จุดทิ้งขยะ")["รวม"]
            .sum()
            .reset_index()
        )

        st.plotly_chart(
            make_bar_chart(
                location_data,
                "จุดทิ้งขยะ",
                "รวม",
                "ปริมาณขยะแต่ละจุด"
            ),
            use_container_width=True
        )

        st.subheader("2. แนวโน้มปริมาณขยะ")

        if not trend_data.empty:

            fig = px.line(
                trend_data,
                x="ครั้งที่",
                y="รวม",
                markers=True,
                title="แนวโน้มปริมาณขยะในแต่ละครั้ง"
            )

            if len(trend_data) >= 2:

                model = LinearRegression()
                model.fit(
                    trend_data[["ครั้งที่"]],
                    trend_data["รวม"]
                )

                trend_data = trend_data.copy()
                trend_data["แนวโน้ม"] = model.predict(
                    trend_data[["ครั้งที่"]]
                )

                fig.add_scatter(
                    x=trend_data["ครั้งที่"],
                    y=trend_data["แนวโน้ม"],
                    mode="lines",
                    name="เส้นแนวโน้ม"
                )

            fig.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                xaxis_title="ครั้งที่",
                yaxis_title="ปริมาณขยะ (kg)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.info(f"ผลการวิเคราะห์: {trend_message}")

        st.subheader("3. วิเคราะห์ด้วย Linear Regression")

        if len(trend_data) >= 2:

            x = trend_data[["ครั้งที่"]]
            y = trend_data["รวม"]

            model = LinearRegression()
            model.fit(x, y)

            predicted = model.predict(x)

            r2 = r2_score(y, predicted)
            mae = mean_absolute_error(y, predicted)

            m1, m2 = st.columns(2)

            m1.metric("R² Score", f"{r2:.4f}")
            m2.metric("MAE", f"{mae:.2f} kg")

            next_number = int(trend_data["ครั้งที่"].max()) + 1

            next_prediction = model.predict(
                pd.DataFrame({"ครั้งที่": [next_number]})
            )[0]

            st.subheader("4. ผลการพยากรณ์")

            st.metric(
                f"ปริมาณขยะที่คาดการณ์ ครั้งที่ {next_number}",
                f"{max(0, next_prediction):,.2f} kg"
            )

            st.caption(
                "ค่าพยากรณ์เป็นการประมาณจากแนวโน้มข้อมูลเดิม "
                "ไม่ใช่ค่าที่รับประกันว่าจะเกิดขึ้นจริง"
            )

        else:
            st.warning(
                "ต้องมีข้อมูลอย่างน้อย 2 ครั้ง "
                "จึงจะวิเคราะห์ Linear Regression ได้"
            )

        st.subheader("5. ตารางข้อมูล")
        st.dataframe(df, use_container_width=True)

        st.divider()

        st.subheader("ดาวน์โหลดรายงาน PDF")

        pdf_file = create_pdf_report(df, trend_message)

        st.download_button(
            label="ดาวน์โหลดรายงาน PDF",
            data=pdf_file,
            file_name="waste_report.pdf",
            mime="application/pdf"
        )


# =====================================
# RECOMMENDATIONS
# =====================================

elif menu == "คำแนะนำ":

    st.header("คำแนะนำในการจัดการขยะ")

    df = st.session_state.waste_data

    if df.empty:
        st.info("ยังไม่มีข้อมูลสำหรับสร้างคำแนะนำ")
    else:

        waste_summary = df[WASTE_COLS].sum()
        highest = waste_summary.idxmax()

        st.subheader("ประเภทขยะที่มีปริมาณมากที่สุด")

        st.metric(
            highest,
            f"{waste_summary[highest]:,.2f} kg"
        )

        recommendations = {
            "พลาสติก": "ควรลดการใช้พลาสติกแบบใช้ครั้งเดียว และส่งเสริมการใช้ภาชนะที่นำกลับมาใช้ซ้ำ",
            "ขวด": "ควรจัดจุดแยกขวดและส่งเสริมการนำขวดกลับเข้าสู่กระบวนการรีไซเคิล",
            "กระดาษ": "ควรใช้กระดาษอย่างคุ้มค่าและรวบรวมกระดาษที่ใช้แล้วเพื่อนำไปรีไซเคิล",
            "อื่นๆ": "ควรสำรวจประเภทขยะอื่น ๆ เพิ่มเติมและจัดถังแยกขยะให้เหมาะสม"
        }

        st.success(recommendations[highest])

        st.subheader("ปริมาณขยะแต่ละประเภท")

        summary_df = waste_summary.reset_index()
        summary_df.columns = ["ประเภทขยะ", "ปริมาณ"]

        st.plotly_chart(
            make_bar_chart(
                summary_df,
                "ประเภทขยะ",
                "ปริมาณ",
                "ปริมาณขยะแต่ละประเภท"
            ),
            use_container_width=True
        )


# =====================================
# FOOTER
# =====================================

st.sidebar.divider()
st.sidebar.caption("♻️ Waste Predictive Model")
st.sidebar.caption("ระบบวิเคราะห์และพยากรณ์ปริมาณขยะ")
