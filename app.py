
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
import re
import pdfplumber

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide"
)

# =====================================
# ECO GREEN DESIGN
# =====================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#f0fff4,#e8f5e9);
}
h1,h2,h3 {
    color: #176b45;
}
[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border-left: 5px solid #2e8b57;
}
.stButton button {
    background-color: #218c5b;
    color: white;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# TITLE
# =====================================

st.title("♻️ Waste Predictive Model")
st.caption(
    "ระบบวิเคราะห์และพยากรณ์ปริมาณขยะ "
    "ด้วยเทคนิค Linear Regression"
)

# =====================================
# CONSTANTS
# =====================================

WASTE_TYPES = [
    "ขยะพลาสติก",
    "ขวดน้ำพลาสติก",
    "ขยะกระดาษ"
]

LOCATIONS = [
    "โรงอาหาร",
    "หน้าอาคารคลองเขม้า",
    "ร้านสวัสดิการ"
]

# =====================================
# CLEAN NUMBER
# =====================================

def clean_number(value):

    if pd.isna(value):
        return np.nan

    text = str(value).strip()

    text = text.replace(",", "")
    text = text.replace("kg", "")
    text = text.replace("KG", "")
    text = text.replace("กก.", "")
    text = text.replace("กิโลกรัม", "")

    match = re.search(r"-?\d+(?:\.\d+)?", text)

    if match:
        return float(match.group())

    return np.nan


# =====================================
# NORMALIZE TEXT
# =====================================

def normalize_text(value):

    return str(value).strip().lower().replace(" ", "")


# =====================================
# FIND COLUMN
# =====================================

def find_column(columns, keywords):

    for col in columns:

        name = normalize_text(col)

        for keyword in keywords:

            if normalize_text(keyword) in name:
                return col

    return None


# =====================================
# STANDARDIZE DATA
# =====================================

def standardize_data(df):

    df = df.copy()

    date_col = find_column(
        df.columns,
        ["วันที่", "date", "day"]
    )

    location_col = find_column(
        df.columns,
        ["จุดทิ้ง", "สถานที่", "location", "place"]
    )

    round_col = find_column(
        df.columns,
        ["ครั้งที่", "รอบ", "ครั้ง", "ลำดับ", "round"]
    )

    plastic_col = find_column(
        df.columns,
        ["plastic", "ขยะพลาสติก"]
    )

    bottle_col = find_column(
        df.columns,
        ["ขวดน้ำพลาสติก", "ขวด", "bottle"]
    )

    paper_col = find_column(
        df.columns,
        ["กระดาษ", "paper"]
    )

    result = pd.DataFrame()

    result["วันที่"] = (
        df[date_col] if date_col else pd.NaT
    )

    result["จุดทิ้ง"] = (
        df[location_col] if location_col else None
    )

    result["ครั้งที่"] = (
        df[round_col] if round_col else np.nan
    )

    result["ขยะพลาสติก"] = (
        df[plastic_col].apply(clean_number)
        if plastic_col else np.nan
    )

    result["ขวดน้ำพลาสติก"] = (
        df[bottle_col].apply(clean_number)
        if bottle_col else np.nan
    )

    result["ขยะกระดาษ"] = (
        df[paper_col].apply(clean_number)
        if paper_col else np.nan
    )

    return result
    
# =====================================
# READ EXCEL SHEET 1
# =====================================

def read_sheet1(file):

    raw = pd.read_excel(
        file,
        sheet_name="Sheet1",
        header=None
    )

    records = []

    for i in range(2, len(raw)):

        row = raw.iloc[i]

        round_value = clean_number(row.iloc[0])

        if pd.isna(round_value):
            continue

        for location_index, location in enumerate(LOCATIONS):

            records.append({
                "ครั้งที่": round_value,
                "วันที่": pd.NaT,
                "จุดทิ้ง": location,
                "ขยะพลาสติก": clean_number(
                    row.iloc[1 + location_index]
                ),
                "ขวดน้ำพลาสติก": clean_number(
                    row.iloc[4 + location_index]
                ),
                "ขยะกระดาษ": clean_number(
                    row.iloc[7 + location_index]
                )
            })

    return pd.DataFrame(records)


# =====================================
# READ EXCEL SHEET 2
# =====================================

def read_sheet2(file):

    df = pd.read_excel(
        file,
        sheet_name="Sheet2"
    )

    df = standardize_data(df)

    # เติมข้อมูลวันที่และครั้งที่จากแถวก่อนหน้า
    df["วันที่"] = pd.to_datetime(
        df["วันที่"],
        errors="coerce"
    ).ffill()

    df["ครั้งที่"] = pd.to_numeric(
        df["ครั้งที่"],
        errors="coerce"
    ).ffill()

    df["จุดทิ้ง"] = df["จุดทิ้ง"].ffill()

    return df


# =====================================
# READ EXCEL
# =====================================

def read_excel_file(file):

    excel = pd.ExcelFile(file)

    sheet_names = excel.sheet_names

    # ใช้ Sheet2 ก่อน เพราะมีวันที่และจุดทิ้ง
    if "Sheet2" in sheet_names:

        try:

            df = read_sheet2(file)

            required = [
                "จุดทิ้ง",
                "ขยะพลาสติก",
                "ขวดน้ำพลาสติก",
                "ขยะกระดาษ"
            ]

            if all(col in df.columns for col in required):

                if df["จุดทิ้ง"].notna().any():

                    return df

        except Exception:
            pass

    # หาก Sheet2 ใช้ไม่ได้ ให้ลอง Sheet1
    if "Sheet1" in sheet_names:

        return read_sheet1(file)

    raise ValueError(
        "ไม่พบ Sheet1 หรือ Sheet2 ที่รองรับ"
    )


# =====================================
# READ CSV
# =====================================

def read_csv_file(file):

    try:

        df = pd.read_csv(
            file,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:

        file.seek(0)

        df = pd.read_csv(
            file,
            encoding="cp874"
        )

    result = standardize_data(df)

    result["วันที่"] = pd.to_datetime(
        result["วันที่"],
        errors="coerce"
    ).ffill()

    result["ครั้งที่"] = pd.to_numeric(
        result["ครั้งที่"],
        errors="coerce"
    ).ffill()

    result["จุดทิ้ง"] = result["จุดทิ้ง"].ffill()

    return result


# =====================================
# READ PDF
# =====================================

def read_pdf_file(file):

    records = []

    with pdfplumber.open(file) as pdf:

        for page in pdf.pages:

            tables = page.extract_tables()

            for table in tables:

                if not table:
                    continue

                df = pd.DataFrame(table)

                df = df.dropna(how="all")

                if len(df) > 1:

                    records.append(df)

    if not records:

        raise ValueError(
            "ไม่พบตารางข้อมูลใน PDF "
            "กรุณาใช้ PDF ที่มีตารางข้อความ"
        )

    combined = pd.concat(
        records,
        ignore_index=True
    )

    header = combined.iloc[0].tolist()

    combined = combined.iloc[1:].copy()

    combined.columns = header

    result = standardize_data(combined)

    result["วันที่"] = pd.to_datetime(
        result["วันที่"],
        errors="coerce"
    ).ffill()

    result["ครั้งที่"] = pd.to_numeric(
        result["ครั้งที่"],
        errors="coerce"
    ).ffill()

    result["จุดทิ้ง"] = result["จุดทิ้ง"].ffill()

    return result


# =====================================
# CLEAN DATA
# =====================================

def clean_data(df):

    df = df.copy()

    df["จุดทิ้ง"] = df["จุดทิ้ง"].astype(
        "string"
    ).str.strip()

    for col in WASTE_TYPES:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["ครั้งที่"] = pd.to_numeric(
        df["ครั้งที่"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["จุดทิ้ง"]
    )

    df = df[
        df["จุดทิ้ง"] != ""
    ]

    df = df[
        df[WASTE_TYPES].notna().any(axis=1)
    ]

    df["รวมขยะ"] = df[
        WASTE_TYPES
    ].sum(axis=1, min_count=1)

    return df.reset_index(drop=True)


# =====================================
# FILE UPLOAD
# =====================================

st.divider()

st.header("📂 อัปโหลดข้อมูลขยะ")

uploaded_file = st.file_uploader(
    "เลือกไฟล์ข้อมูลของคุณ",
    type=["xlsx", "xls", "csv", "pdf"]
)

if uploaded_file is not None:

    try:

        filename = uploaded_file.name.lower()

        if filename.endswith((".xlsx", ".xls")):

            raw_data = read_excel_file(
                uploaded_file
            )

        elif filename.endswith(".csv"):

            raw_data = read_csv_file(
                uploaded_file
            )

        elif filename.endswith(".pdf"):

            raw_data = read_pdf_file(
                uploaded_file
            )

        else:

            raise ValueError(
                "ไม่รองรับไฟล์ประเภทนี้"
            )

        data = clean_data(raw_data)

        if data.empty:

            st.error(
                "ไม่พบข้อมูลปริมาณขยะที่สามารถนำมาวิเคราะห์ได้"
            )

        else:

            st.session_state["waste_data"] = data

            st.success(
                f"อ่านไฟล์สำเร็จ! พบข้อมูล {len(data)} แถว"
            )

    except Exception as e:

        st.error(
            f"ไม่สามารถอ่านไฟล์ได้: {str(e)}"
    )
          
# =====================================
# DASHBOARD
# =====================================

if "waste_data" in st.session_state:

    data = st.session_state["waste_data"].copy()

    st.divider()

    st.header("📊 Waste Dashboard")

    # ---------------------------------
    # SUMMARY
    # ---------------------------------

    total_waste = data["รวมขยะ"].sum()

    total_plastic = data["ขยะพลาสติก"].sum()

    total_bottle = data["ขวดน้ำพลาสติก"].sum()

    total_paper = data["ขยะกระดาษ"].sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "♻️ ขยะทั้งหมด",
        f"{total_waste:.2f} kg"
    )

    col2.metric(
        "🧴 พลาสติก",
        f"{total_plastic:.2f} kg"
    )

    col3.metric(
        "🍾 ขวดน้ำ",
        f"{total_bottle:.2f} kg"
    )

    col4.metric(
        "📄 กระดาษ",
        f"{total_paper:.2f} kg"
    )

    # ---------------------------------
    # LOCATION SUMMARY
    # ---------------------------------

    st.subheader("📍 ปริมาณขยะแต่ละจุดทิ้ง")

    location_summary = (
        data.groupby("จุดทิ้ง")[WASTE_TYPES]
        .sum()
        .reset_index()
    )

    location_summary["รวมขยะ"] = (
        location_summary[WASTE_TYPES].sum(axis=1)
    )

    st.dataframe(
        location_summary.style.format({
            "ขยะพลาสติก": "{:.2f}",
            "ขวดน้ำพลาสติก": "{:.2f}",
            "ขยะกระดาษ": "{:.2f}",
            "รวมขยะ": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # ---------------------------------
    # BAR CHART LOCATION
    # ---------------------------------

    st.subheader("📊 กราฟแท่งเปรียบเทียบปริมาณขยะ")

    chart_location = location_summary.melt(
        id_vars="จุดทิ้ง",
        value_vars=WASTE_TYPES,
        var_name="ประเภทขยะ",
        value_name="ปริมาณ (kg)"
    )

    fig_location = px.bar(
        chart_location,
        x="จุดทิ้ง",
        y="ปริมาณ (kg)",
        color="ประเภทขยะ",
        barmode="group",
        text_auto=".2f",
        title="ปริมาณขยะแต่ละประเภทในแต่ละจุดทิ้ง"
    )

    fig_location.update_layout(
        template="plotly_white",
        xaxis_title="จุดทิ้งขยะ",
        yaxis_title="ปริมาณขยะ (kg)",
        legend_title="ประเภทขยะ"
    )

    st.plotly_chart(
        fig_location,
        use_container_width=True
    )

    # ---------------------------------
    # WASTE TYPE CHART
    # ---------------------------------

    st.subheader("♻️ สัดส่วนปริมาณขยะแต่ละประเภท")

    type_summary = pd.DataFrame({
        "ประเภทขยะ": WASTE_TYPES,
        "ปริมาณ (kg)": [
            total_plastic,
            total_bottle,
            total_paper
        ]
    })

    fig_type = px.bar(
        type_summary,
        x="ประเภทขยะ",
        y="ปริมาณ (kg)",
        color="ประเภทขยะ",
        text_auto=".2f",
        title="ปริมาณขยะแยกตามประเภท"
    )

    fig_type.update_layout(
        template="plotly_white",
        showlegend=False,
        yaxis_title="ปริมาณขยะ (kg)"
    )

    st.plotly_chart(
        fig_type,
        use_container_width=True
    )

    # ---------------------------------
    # DAILY WASTE CHART
    # ---------------------------------

    st.subheader("📅 ปริมาณขยะตามครั้งที่เก็บข้อมูล")

    daily_data = data.dropna(
        subset=["ครั้งที่"]
    )

    if not daily_data.empty:

        daily_summary = (
            daily_data.groupby("ครั้งที่")["รวมขยะ"]
            .sum()
            .reset_index()
            .sort_values("ครั้งที่")
        )

        fig_daily = px.bar(
            daily_summary,
            x="ครั้งที่",
            y="รวมขยะ",
            text_auto=".2f",
            title="ปริมาณขยะรวมในแต่ละครั้ง"
        )

        fig_daily.update_layout(
            template="plotly_white",
            xaxis_title="ครั้งที่เก็บข้อมูล",
            yaxis_title="ปริมาณขยะ (kg)"
        )

        st.plotly_chart(
            fig_daily,
            use_container_width=True
        )

    # ---------------------------------
    # DATA TABLE
    # ---------------------------------

    st.subheader("📋 ตารางข้อมูลที่นำมาวิเคราะห์")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "กรุณาอัปโหลดไฟล์ข้อมูลเพื่อเริ่มวิเคราะห์"
            )
            
# =====================================
# WASTE PREDICTION
# =====================================

if "waste_data" in st.session_state:

    data = st.session_state["waste_data"].copy()

    st.divider()

    st.header("🔮 Waste Prediction")

    st.write(
        "ระบบพยากรณ์ปริมาณขยะด้วย Linear Regression"
    )

    # ---------------------------------
    # SELECT WASTE TYPE
    # ---------------------------------

    selected_waste = st.selectbox(
        "เลือกประเภทขยะที่ต้องการพยากรณ์",
        WASTE_TYPES
    )

    # ---------------------------------
    # SELECT LOCATION
    # ---------------------------------

    selected_location = st.selectbox(
        "เลือกจุดทิ้งขยะ",
        ["ทุกจุด"] + LOCATIONS
    )

    # ---------------------------------
    # SELECT PREDICTION RANGE
    # ---------------------------------

    prediction_days = st.slider(
        "จำนวนครั้งที่ต้องการพยากรณ์",
        min_value=1,
        max_value=30,
        value=7
    )

    # ---------------------------------
    # PREPARE DATA
    # ---------------------------------

    prediction_data = data.copy()

    if selected_location != "ทุกจุด":

        prediction_data = prediction_data[
            prediction_data["จุดทิ้ง"] == selected_location
        ]

    prediction_data = prediction_data.dropna(
        subset=["ครั้งที่", selected_waste]
    )

    prediction_data = (
        prediction_data.groupby("ครั้งที่")[selected_waste]
        .sum()
        .reset_index()
        .sort_values("ครั้งที่")
    )

    # ---------------------------------
    # TRAIN MODEL
    # ---------------------------------

    if len(prediction_data) >= 2:

        X = prediction_data[
            ["ครั้งที่"]
        ].values

        y = prediction_data[
            selected_waste
        ].values

        model = LinearRegression()

        model.fit(X, y)

        predicted_train = model.predict(X)

        mae = mean_absolute_error(
            y,
            predicted_train
        )

        r2 = r2_score(
            y,
            predicted_train
        )

        # ---------------------------------
        # FUTURE DATA
        # ---------------------------------

        last_round = prediction_data[
            "ครั้งที่"
        ].max()

        future_rounds = np.arange(
            last_round + 1,
            last_round + prediction_days + 1
        )

        future_X = future_rounds.reshape(-1, 1)

        future_predictions = model.predict(
            future_X
        )

        future_predictions = np.maximum(
            future_predictions,
            0
        )

        prediction_result = pd.DataFrame({
            "ครั้งที่": future_rounds,
            "ปริมาณขยะพยากรณ์ (kg)": future_predictions
        })

        # ---------------------------------
        # MODEL METRICS
        # ---------------------------------

        st.subheader("📈 ประสิทธิภาพโมเดล")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAE",
            f"{mae:.3f} kg"
        )

        c2.metric(
            "R²",
            f"{r2:.3f}"
        )

        c3.metric(
            "จำนวนข้อมูล",
            f"{len(prediction_data)} ครั้ง"
        )

        # ---------------------------------
        # PREDICTION CHART
        # ---------------------------------

        st.subheader("📊 กราฟข้อมูลจริงและค่าพยากรณ์")

        actual_chart = prediction_data.copy()

        actual_chart["ประเภทข้อมูล"] = "ข้อมูลจริง"

        actual_chart = actual_chart.rename(
            columns={
                selected_waste: "ปริมาณ (kg)"
            }
        )

        future_chart = prediction_result.copy()

        future_chart["ประเภทข้อมูล"] = "ค่าพยากรณ์"

        future_chart = future_chart.rename(
            columns={
                "ปริมาณขยะพยากรณ์ (kg)": "ปริมาณ (kg)"
            }
        )

        combined_chart = pd.concat(
            [
                actual_chart[
                    ["ครั้งที่", "ปริมาณ (kg)", "ประเภทข้อมูล"]
                ],
                future_chart[
                    ["ครั้งที่", "ปริมาณ (kg)", "ประเภทข้อมูล"]
                ]
            ],
            ignore_index=True
        )

        fig_prediction = px.bar(
            combined_chart,
            x="ครั้งที่",
            y="ปริมาณ (kg)",
            color="ประเภทข้อมูล",
            barmode="group",
            text_auto=".2f",
            title=f"การพยากรณ์{selected_waste}"
        )

        fig_prediction.update_layout(
            template="plotly_white",
            xaxis_title="ครั้งที่",
            yaxis_title="ปริมาณขยะ (kg)"
        )

        st.plotly_chart(
            fig_prediction,
            use_container_width=True
        )

        # ---------------------------------
        # PREDICTION TABLE
        # ---------------------------------

        st.subheader("🔮 ตารางค่าพยากรณ์")

        st.dataframe(
            prediction_result.style.format({
                "ปริมาณขยะพยากรณ์ (kg)": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # ---------------------------------
        # SAVE PREDICTION
        # ---------------------------------

        st.session_state[
            "prediction_result"
        ] = prediction_result

        st.session_state[
            "prediction_waste_name"
        ] = selected_waste

        st.session_state[
            "prediction_location"
        ] = selected_location

    else:

        st.warning(
            "ข้อมูลไม่เพียงพอสำหรับการพยากรณ์ "
            "ต้องมีข้อมูลอย่างน้อย 2 ครั้ง"
        )

# =====================================
# PDF REPORT
# =====================================

if "waste_data" in st.session_state:

    data = st.session_state["waste_data"].copy()

    st.divider()

    st.header("📄 รายงานผลการวิเคราะห์")

    st.write(
        "สร้างรายงานสรุปปริมาณขยะในรูปแบบ PDF"
    )

    def create_pdf_report(data):

        buffer = io.BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=landscape(A4),
            rightMargin=30,
            leftMargin=30,
            topMargin=30,
            bottomMargin=30
        )

        styles = getSampleStyleSheet()

        elements = []

        elements.append(
            Paragraph(
                "Waste Predictive Model",
                styles["Title"]
            )
        )

        elements.append(
            Spacer(1, 15)
        )

        elements.append(
            Paragraph(
                "Waste Analysis Report",
                styles["Heading2"]
            )
        )

        elements.append(
            Spacer(1, 15)
        )

        total = data["รวมขยะ"].sum()

        elements.append(
            Paragraph(
                f"Total Waste: {total:.2f} kg",
                styles["Normal"]
            )
        )

        elements.append(
            Spacer(1, 15)
        )

        # LOCATION SUMMARY

        summary = (
            data.groupby("จุดทิ้ง")[WASTE_TYPES]
            .sum()
            .reset_index()
        )

        summary["รวมขยะ"] = summary[
            WASTE_TYPES
        ].sum(axis=1)

        table_data = [[
            "Location",
            "Plastic (kg)",
            "Bottle (kg)",
            "Paper (kg)",
            "Total (kg)"
        ]]

        for _, row in summary.iterrows():

            table_data.append([
                str(row["จุดทิ้ง"]),
                f'{row["ขยะพลาสติก"]:.2f}',
                f'{row["ขวดน้ำพลาสติก"]:.2f}',
                f'{row["ขยะกระดาษ"]:.2f}',
                f'{row["รวมขยะ"]:.2f}'
            ])

        report_table = Table(
            table_data,
            repeatRows=1
        )

        report_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#218c5b")),
                ("TEXTCOLOR", (0, 0), (-1, 0),
                 colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5,
                 colors.grey),
                ("ALIGN", (1, 1), (-1, -1),
                 "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 8),
                ("BACKGROUND", (0, 1), (-1, -1),
                 colors.HexColor("#e8f5e9"))
            ])
        )

        elements.append(report_table)

        elements.append(
            Spacer(1, 20)
        )

        # PREDICTION REPORT

        if "prediction_result" in st.session_state:

            elements.append(
                Paragraph(
                    "Prediction Results",
                    styles["Heading2"]
                )
            )

            prediction = st.session_state[
                "prediction_result"
            ]

            prediction_table = [[
                "Round",
                "Predicted Waste (kg)"
            ]]

            for _, row in prediction.iterrows():

                prediction_table.append([
                    str(int(row["ครั้งที่"])),
                    f'{row["ปริมาณขยะพยากรณ์ (kg)"]:.2f}'
                ])

            pred_table = Table(
                prediction_table,
                repeatRows=1
            )

            pred_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0),
                     colors.HexColor("#218c5b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0),
                     colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5,
                     colors.grey),
                    ("ALIGN", (0, 0), (-1, -1),
                     "CENTER"),
                    ("PADDING", (0, 0), (-1, -1), 8)
                ])
            )

            elements.append(pred_table)

        doc.build(elements)

        buffer.seek(0)

        return buffer.getvalue()

    # DOWNLOAD BUTTON

    if st.button(
        "📄 สร้างรายงาน PDF",
        use_container_width=True
    ):

        try:

            pdf_data = create_pdf_report(data)

            st.session_state[
                "pdf_report"
            ] = pdf_data

            st.success(
                "สร้างรายงาน PDF สำเร็จ"
            )

        except Exception as e:

            st.error(
                f"ไม่สามารถสร้าง PDF ได้: {str(e)}"
            )

    if "pdf_report" in st.session_state:

        st.download_button(
            label="⬇️ ดาวน์โหลดรายงาน PDF",
            data=st.session_state["pdf_report"],
            file_name="Waste_Analysis_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# =====================================
# FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#218c5b;">
        <h4>♻️ Waste Predictive Model</h4>
        <p>Smart Waste Analysis and Prediction System</p>
        <p>Eco Green Technology</p>
    </div>
    """,
    unsafe_allow_html=True
)

