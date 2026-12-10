import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import io
import re
import pdfplumber

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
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
# APPLICATION DESIGN
# =====================================

st.markdown("""
<style>
.stApp {
    background-color: #f3f8f3;
}

h1, h2, h3 {
    color: #245c3a;
}

.stButton > button {
    background-color: #287a48;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton > button:hover {
    background-color: #1d6038;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# TITLE
# =====================================

st.title("♻️ Waste Predictive Model")

st.markdown(
    "ระบบบันทึก วิเคราะห์ และพยากรณ์ปริมาณขยะ"
)

st.caption("หน่วยปริมาณขยะ: กิโลกรัม (kg)")


# =====================================
# SESSION STATE
# =====================================

if "waste_data" not in st.session_state:
    st.session_state.waste_data = pd.DataFrame(
        columns=[
            "วันที่",
            "จุดทิ้งขยะ",
            "ประเภทขยะ",
            "ปริมาณ"
        ]
    )


# =====================================
# HELPER FUNCTIONS
# =====================================

def clean_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def clean_number(value):
    if pd.isna(value):
        return 0.0

    text_value = str(value).replace(",", "")
    text_value = re.sub(r"[^0-9.\\-]", "", text_value)

    try:
        return float(text_value)
    except ValueError:
        return 0.0


def normalize_date(value):
    try:
        return pd.to_datetime(
            value,
            errors="coerce",
            dayfirst=True
        )
    except Exception:
        return pd.NaT
# =====================================
# COLUMN DETECTION
# =====================================

def match_column(columns, keywords):
    for col in columns:
        name = clean_text(col).lower()

        for keyword in keywords:
            if keyword.lower() in name:
                return col

    return None


def clean_dataframe_headers(df):
    df.columns = [
        clean_text(col)
        for col in df.columns
    ]

    return df


# =====================================
# PREPARE DATA
# =====================================

def prepare_data(df):
    df = clean_dataframe_headers(df.copy())

    date_col = match_column(
        df.columns,
        ["วันที่", "date", "วัน"]
    )

    location_col = match_column(
        df.columns,
        ["จุดทิ้งขยะ", "สถานที่", "จุดเก็บ", "location"]
    )

    type_col = match_column(
        df.columns,
        ["ประเภทขยะ", "ชนิดขยะ", "ประเภท", "waste type"]
    )

    amount_col = match_column(
        df.columns,
        ["ปริมาณ", "น้ำหนัก", "จำนวน", "kg", "amount"]
    )

    if date_col is None:
        raise ValueError("ไม่พบคอลัมน์วันที่")

    if location_col is None:
        raise ValueError("ไม่พบคอลัมน์จุดทิ้งขยะหรือสถานที่")

    result = pd.DataFrame()

    result["วันที่"] = df[date_col].apply(normalize_date)
    result["จุดทิ้งขยะ"] = df[location_col].apply(clean_text)

    if type_col is not None and amount_col is not None:
        result["ประเภทขยะ"] = df[type_col].apply(clean_text)
        result["ปริมาณ"] = df[amount_col].apply(clean_number)

    else:
        waste_columns = [
            col for col in df.columns
            if any(
                word in clean_text(col).lower()
                for word in [
                    "พลาสติก", "กระดาษ", "ขวด",
                    "เศษอาหาร", "ทั่วไป", "โลหะ",
                    "plastic", "paper", "food"
                ]
            )
        ]

        if not waste_columns:
            raise ValueError("ไม่พบคอลัมน์ประเภทหรือปริมาณขยะ")

        result = result.loc[result.index.repeat(len(waste_columns))].copy()

        result["ประเภทขยะ"] = [
            col
            for _ in range(len(df))
            for col in waste_columns
        ]

        result["ปริมาณ"] = [
            clean_number(df.iloc[i][col])
            for i in range(len(df))
            for col in waste_columns
        ]

    result = result.dropna(subset=["วันที่"])

    result = result[
        result["จุดทิ้งขยะ"] != ""
    ]

    result = result[
        result["ประเภทขยะ"] != ""
    ]

    result = result[
        result["ปริมาณ"] >= 0
    ]

    return result.reset_index(drop=True)


# =====================================
# READ EXCEL
# =====================================

def read_excel_file(file):
    sheets = pd.read_excel(
        file,
        sheet_name=None
    )

    results = []

    for sheet_name, sheet_df in sheets.items():
        try:
            prepared = prepare_data(sheet_df)

            if not prepared.empty:
                results.append(prepared)

        except Exception:
            continue

    if not results:
        raise ValueError(
            "ไม่พบข้อมูลที่มีคอลัมน์วันที่ สถานที่ และปริมาณขยะ"
        )

    return pd.concat(
        results,
        ignore_index=True
    )


# =====================================
# READ CSV
# =====================================

def read_csv_file(file):
    try:
        df = pd.read_csv(file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        df = pd.read_csv(file, encoding="cp874")

    return prepare_data(df)


# =====================================
# READ PDF
# =====================================

def read_pdf_file(file):
    tables = []

    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_tables = page.extract_tables()

            for table in page_tables:
                if table and len(table) > 1:
                    df = pd.DataFrame(
                        table[1:],
                        columns=table[0]
                    )

                    tables.append(df)

    if not tables:
        raise ValueError(
            "ไม่พบตารางใน PDF หรือไฟล์อาจเป็นภาพสแกน"
        )

    results = []

    for df in tables:
        try:
            results.append(prepare_data(df))
        except Exception:
            continue

    if not results:
        raise ValueError(
            "ไม่สามารถอ่านตาราง PDF ได้ กรุณาตรวจสอบหัวตาราง"
        )

    return pd.concat(
        results,
        ignore_index=True
    )
# =====================================
# SIDEBAR MENU
# =====================================

st.sidebar.title("♻️ เมนูหลัก")

menu = st.sidebar.radio(
    "เลือกหน้าที่ต้องการ",
    [
        "Dashboard",
        "บันทึกข้อมูล",
        "นำเข้าข้อมูล",
        "วิเคราะห์และพยากรณ์"
    ]
)


# =====================================
# MANUAL DATA ENTRY
# =====================================

if menu == "บันทึกข้อมูล":

    st.header("📝 บันทึกข้อมูลขยะ")

    with st.form("waste_form"):

        date = st.date_input("วันที่")

        location = st.text_input(
            "จุดทิ้งขยะ"
        )

        waste_type = st.selectbox(
            "ประเภทขยะ",
            [
                "พลาสติก",
                "กระดาษ",
                "ขวด",
                "เศษอาหาร",
                "ขยะทั่วไป",
                "โลหะ",
                "อื่นๆ"
            ]
        )

        amount = st.number_input(
            "ปริมาณขยะ (kg)",
            min_value=0.0,
            step=0.5
        )

        submitted = st.form_submit_button(
            "บันทึกข้อมูล"
        )

    if submitted:

        if not location.strip():
            st.error("กรุณากรอกจุดทิ้งขยะ")

        elif amount <= 0:
            st.error("กรุณากรอกปริมาณขยะให้มากกว่า 0")

        else:

            new_data = pd.DataFrame([
                {
                    "วันที่": pd.to_datetime(date),
                    "จุดทิ้งขยะ": location.strip(),
                    "ประเภทขยะ": waste_type,
                    "ปริมาณ": amount
                }
            ])

            st.session_state.waste_data = pd.concat(
                [
                    st.session_state.waste_data,
                    new_data
                ],
                ignore_index=True
            )

            st.success("บันทึกข้อมูลเรียบร้อยแล้ว")


# =====================================
# IMPORT DATA
# =====================================

elif menu == "นำเข้าข้อมูล":

    st.header("📂 นำเข้าข้อมูล")

    uploaded_file = st.file_uploader(
        "เลือกไฟล์ Excel, CSV หรือ PDF",
        type=["xlsx", "xls", "csv", "pdf"]
    )

    if uploaded_file is not None:

        if st.button("เริ่มนำเข้าข้อมูล"):

            try:

                filename = uploaded_file.name.lower()

                if filename.endswith((".xlsx", ".xls")):

                    imported_data = read_excel_file(
                        uploaded_file
                    )

                elif filename.endswith(".csv"):

                    imported_data = read_csv_file(
                        uploaded_file
                    )

                elif filename.endswith(".pdf"):

                    imported_data = read_pdf_file(
                        uploaded_file
                    )

                else:

                    raise ValueError("ไม่รองรับไฟล์ชนิดนี้")

                if imported_data.empty:

                    st.warning("ไม่พบข้อมูลในไฟล์")

                else:

                    st.session_state.waste_data = pd.concat(
                        [
                            st.session_state.waste_data,
                            imported_data
                        ],
                        ignore_index=True
                    )

                    st.success(
                        f"นำเข้าสำเร็จ {len(imported_data)} รายการ"
                    )

                    st.dataframe(
                        imported_data,
                        use_container_width=True
                    )

            except Exception as e:

                st.error(
                    f"ไม่สามารถอ่านไฟล์ได้: {e}"
                )


# =====================================
# GET CURRENT DATA
# =====================================

data = st.session_state.waste_data.copy()

if not data.empty:

    data["วันที่"] = pd.to_datetime(
        data["วันที่"],
        errors="coerce"
    )

    data["ปริมาณ"] = pd.to_numeric(
        data["ปริมาณ"],
        errors="coerce"
    ).fillna(0)
# =====================================
# DASHBOARD
# =====================================

if menu == "Dashboard":

    st.header("📊 Dashboard")

    if data.empty:

        st.info("ยังไม่มีข้อมูล กรุณาบันทึกหรือนำเข้าข้อมูลก่อน")

    else:

        total_waste = data["ปริมาณ"].sum()
        total_records = len(data)
        total_locations = data["จุดทิ้งขยะ"].nunique()
        average_waste = data["ปริมาณ"].mean()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "ปริมาณขยะรวม",
            f"{total_waste:,.2f} kg"
        )

        col2.metric(
            "จำนวนรายการ",
            f"{total_records:,}"
        )

        col3.metric(
            "จุดทิ้งขยะ",
            f"{total_locations:,}"
        )

        col4.metric(
            "ปริมาณเฉลี่ย",
            f"{average_waste:,.2f} kg"
        )

        st.divider()

        st.subheader("📊 ปริมาณขยะแต่ละประเภท")

        type_summary = (
            data.groupby("ประเภทขยะ")["ปริมาณ"]
            .sum()
            .reset_index()
        )

        fig_bar = px.bar(
            type_summary,
            x="ประเภทขยะ",
            y="ปริมาณ",
            color="ประเภทขยะ",
            text_auto=".2f",
            title="เปรียบเทียบปริมาณขยะ (kg)"
        )

        fig_bar.update_layout(
            yaxis_title="ปริมาณขยะ (kg)",
            xaxis_title="ประเภทขยะ",
            showlegend=False
        )

        st.plotly_chart(
            fig_bar,
            use_container_width=True
        )

        st.subheader("📍 ปริมาณขยะตามจุดทิ้ง")

        location_summary = (
            data.groupby("จุดทิ้งขยะ")["ปริมาณ"]
            .sum()
            .reset_index()
            .sort_values("ปริมาณ", ascending=False)
        )

        fig_location = px.bar(
            location_summary,
            x="จุดทิ้งขยะ",
            y="ปริมาณ",
            color="จุดทิ้งขยะ",
            text_auto=".2f",
            title="ปริมาณขยะของแต่ละจุดทิ้ง"
        )

        fig_location.update_layout(
            yaxis_title="ปริมาณขยะ (kg)",
            xaxis_title="จุดทิ้งขยะ",
            showlegend=False
        )

        st.plotly_chart(
            fig_location,
            use_container_width=True
        )

        st.subheader("📋 ตารางข้อมูลทั้งหมด")

        st.dataframe(
            data,
            use_container_width=True
        )


# =====================================
# ANALYSIS AND PREDICTION
# =====================================

elif menu == "วิเคราะห์และพยากรณ์":

    st.header("🔍 วิเคราะห์และพยากรณ์ปริมาณขยะ")

    if data.empty:

        st.warning("กรุณาเพิ่มข้อมูลก่อนเริ่มวิเคราะห์")

    else:

        st.subheader("📈 แนวโน้มปริมาณขยะ")

        daily_data = (
            data.groupby("วันที่")["ปริมาณ"]
            .sum()
            .reset_index()
            .sort_values("วันที่")
        )

        fig_trend = px.line(
            daily_data,
            x="วันที่",
            y="ปริมาณ",
            markers=True,
            title="แนวโน้มปริมาณขยะตามวันที่"
        )

        fig_trend.update_layout(
            xaxis_title="วันที่",
            yaxis_title="ปริมาณขยะ (kg)"
        )

        st.plotly_chart(
            fig_trend,
            use_container_width=True
        )

        if len(daily_data) >= 2:

            first_value = daily_data["ปริมาณ"].iloc[0]
            last_value = daily_data["ปริมาณ"].iloc[-1]

            if last_value > first_value:

                st.warning(
                    "แนวโน้มปริมาณขยะเพิ่มขึ้น"
                )

            elif last_value < first_value:

                st.success(
                    "แนวโน้มปริมาณขยะลดลง"
                )

            else:

                st.info(
                    "ปริมาณขยะคงที่"
                )

        else:

            st.info(
                "ต้องมีข้อมูลอย่างน้อย 2 วันเพื่อเปรียบเทียบแนวโน้ม"
        )
        # =====================================
        # LINEAR REGRESSION MODEL
        # =====================================

        st.divider()
        st.subheader("🤖 Linear Regression")

        if len(daily_data) >= 2:

            model_data = daily_data.copy()

            model_data["วัน"] = (
                model_data["วันที่"] -
                model_data["วันที่"].min()
            ).dt.days

            X = model_data[["วัน"]]
            y = model_data["ปริมาณ"]

            model = LinearRegression()
            model.fit(X, y)

            predictions = model.predict(X)

            r2 = r2_score(y, predictions)
            mae = mean_absolute_error(y, predictions)

            col1, col2 = st.columns(2)

            col1.metric(
                "R² Score",
                f"{r2:.4f}"
            )

            col2.metric(
                "MAE",
                f"{mae:.2f} kg"
            )

            st.caption(
                "R² แสดงความสามารถในการอธิบายข้อมูลของโมเดล "
                "ส่วน MAE แสดงค่าความคลาดเคลื่อนเฉลี่ย"
            )

            # =====================================
            # ACTUAL VS PREDICTED
            # =====================================

            model_data["ค่าพยากรณ์"] = predictions

            fig_model = go.Figure()

            fig_model.add_trace(
                go.Bar(
                    x=model_data["วันที่"],
                    y=model_data["ปริมาณ"],
                    name="ปริมาณจริง"
                )
            )

            fig_model.add_trace(
                go.Scatter(
                    x=model_data["วันที่"],
                    y=model_data["ค่าพยากรณ์"],
                    mode="lines+markers",
                    name="ค่าพยากรณ์"
                )
            )

            fig_model.update_layout(
                title="เปรียบเทียบปริมาณจริงและค่าพยากรณ์",
                xaxis_title="วันที่",
                yaxis_title="ปริมาณขยะ (kg)"
            )

            st.plotly_chart(
                fig_model,
                use_container_width=True
            )

            # =====================================
            # FUTURE PREDICTION
            # =====================================

            st.subheader("🔮 พยากรณ์ปริมาณขยะในอนาคต")

            forecast_days = st.number_input(
                "ต้องการพยากรณ์ล่วงหน้ากี่วัน",
                min_value=1,
                max_value=365,
                value=7,
                step=1
            )

            last_day = model_data["วัน"].max()
            last_date = model_data["วันที่"].max()

            future_days = list(
                range(
                    int(last_day) + 1,
                    int(last_day) + int(forecast_days) + 1
                )
            )

            future_values = model.predict(
                pd.DataFrame({"วัน": future_days})
            )

            future_values = [
                max(0, float(value))
                for value in future_values
            ]

            forecast_data = pd.DataFrame({
                "วันที่": [
                    last_date + pd.Timedelta(days=i)
                    for i in range(1, int(forecast_days) + 1)
                ],
                "ปริมาณขยะที่พยากรณ์ (kg)": future_values
            })

            st.dataframe(
                forecast_data,
                use_container_width=True
            )

            fig_forecast = px.bar(
                forecast_data,
                x="วันที่",
                y="ปริมาณขยะที่พยากรณ์ (kg)",
                title="ปริมาณขยะที่คาดการณ์ในอนาคต",
                text_auto=".2f"
            )

            st.plotly_chart(
                fig_forecast,
                use_container_width=True
            )

            # =====================================
            # PDF REPORT
            # =====================================

            st.divider()
            st.subheader("📄 ดาวน์โหลดรายงาน PDF")

            def create_pdf_report():
                buffer = io.BytesIO()

                document = SimpleDocTemplate(
                    buffer,
                    pagesize=A4
                )

                styles = getSampleStyleSheet()

                elements = []

                elements.append(
                    Paragraph(
                        "WASTE PREDICTIVE MODEL",
                        styles["Title"]
                    )
                )

                elements.append(
                    Spacer(1, 0.5 * cm)
                )

                elements.append(
                    Paragraph(
                        "Waste Analysis and Prediction Report",
                        styles["Heading2"]
                    )
                )

                elements.append(
                    Spacer(1, 0.5 * cm)
                )

                report_data = [
                    ["Report Item", "Value"],
                    ["Total Waste (kg)", f"{total_waste:.2f}"],
                    ["Total Records", str(total_records)],
                    ["Total Locations", str(total_locations)],
                    ["Average Waste (kg)", f"{average_waste:.2f}"],
                    ["R2 Score", f"{r2:.4f}"],
                    ["MAE (kg)", f"{mae:.2f}"],
                    ["Forecast Days", str(forecast_days)]
                ]

                table = Table(
                    report_data,
                    colWidths=[8 * cm, 8 * cm]
                )

                table.setStyle(
                    TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("PADDING", (0, 0), (-1, -1), 8),
                        ("ALIGN", (0, 0), (-1, -1), "LEFT")
                    ])
                )

                elements.append(table)

                elements.append(
                    Spacer(1, 0.5 * cm)
                )

                elements.append(
                    Paragraph(
                        "Future Waste Forecast",
                        styles["Heading2"]
                    )
                )

                pdf_forecast = [
                    ["Date", "Predicted Waste (kg)"]
                ]

                for _, row in forecast_data.iterrows():
                    pdf_forecast.append([
                        row["วันที่"].strftime("%Y-%m-%d"),
                        f"{row['ปริมาณขยะที่พยากรณ์ (kg)']:.2f}"
                    ])

                forecast_table = Table(
                    pdf_forecast,
                    colWidths=[8 * cm, 8 * cm]
                )

                forecast_table.setStyle(
                    TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("PADDING", (0, 0), (-1, -1), 8)
                    ])
                )

                elements.append(forecast_table)

                document.build(elements)

                buffer.seek(0)

                return buffer.getvalue()

            pdf_file = create_pdf_report()

            st.download_button(
                label="📥 ดาวน์โหลดรายงาน PDF",
                data=pdf_file,
                file_name="Waste_Predictive_Report.pdf",
                mime="application/pdf"
            )

        else:

            st.warning(
                "ต้องมีข้อมูลอย่างน้อย 2 วัน "
                "จึงจะสามารถสร้างโมเดลพยากรณ์ได้"
    )

