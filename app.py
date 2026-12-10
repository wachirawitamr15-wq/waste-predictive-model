
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pdfplumber
import io
import re
import unicodedata

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error


# =====================================================
# 1. PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #edf7ed, #f8fff8);
}
h1, h2, h3 {
    color: #176b3a;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #d8eadb;
    padding: 15px;
    border-radius: 12px;
}
.stButton button {
    background-color: #198754;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("♻️ Waste Predictive Model")
st.caption("ระบบวิเคราะห์และพยากรณ์ปริมาณขยะ")


# =====================================================
# 2. COLUMN ALIASES
# =====================================================

ALIASES = {
    "ครั้งที่": [
        "ครั้งที่", "ลำดับ", "no", "number", "id", "ครั้ง"
    ],
    "วันที่": [
        "วันที่", "วันเดือนปี", "วัน/เดือน/ปี",
        "date", "datetime", "วันเวลา", "วันที่เก็บข้อมูล"
    ],
    "จุดทิ้งขยะ": [
        "จุดทิ้งขยะ", "สถานที่", "จุดเก็บขยะ",
        "สถานที่เก็บขยะ", "บริเวณ", "จุดทิ้ง",
        "location", "place", "point", "area"
    ],
    "plastic": [
        "plastic", "ขยะพลาสติก", "พลาสติก",
        "ปริมาณพลาสติก", "ขยะประเภทพลาสติก"
    ],
    "bottle": [
        "bottle", "ขวด", "ขวดน้ำ",
        "ขวดน้ำพลาสติก", "ปริมาณขวด"
    ],
    "paper": [
        "paper", "กระดาษ", "ขยะกระดาษ",
        "ปริมาณกระดาษ"
    ],
    "other": [
        "other", "others", "ขยะอื่น", "ขยะอื่นๆ",
        "ขยะทั่วไป", "เศษขยะ"
    ],
    "category": [
        "ประเภทขยะ", "ชนิดขยะ", "ประเภท",
        "category", "waste type", "waste"
    ],
    "quantity": [
        "ปริมาณ", "จำนวน", "น้ำหนัก",
        "ปริมาณขยะ", "น้ำหนักขยะ",
        "quantity", "weight", "kg"
    ]
}


def normalize_name(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"[\s_\-./]+", "", value)
    value = re.sub(r"[()（）\[\]]", "", value)

    return value


ALIAS_LOOKUP = {}

for standard, names in ALIASES.items():
    for name in names:
        ALIAS_LOOKUP[normalize_name(name)] = standard


def rename_columns(df):
    df = df.copy()

    new_columns = []

    for col in df.columns:
        normalized = normalize_name(col)
        new_columns.append(
            ALIAS_LOOKUP.get(normalized, str(col).strip())
        )

    df.columns = new_columns
    return df


# =====================================================
# 3. DATA CONVERSION
# =====================================================

def clean_number(value):

    if pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()

    if not text or text.lower() in ["nan", "none", "-", "ไม่ระบุ"]:
        return None

    thai_digits = "๐๑๒๓๔๕๖๗๘๙"
    arabic_digits = "0123456789"

    text = text.translate(str.maketrans(thai_digits, arabic_digits))

    text = text.replace(",", "")
    text = re.sub(r"(?i)\s*kg\.?\s*", "", text)
    text = re.sub(r"(?i)\s*กิโลกรัม\s*", "", text)
    text = re.sub(r"[^0-9.\-]", "", text)

    try:
        return float(text)
    except ValueError:
        return None


def clean_date(value):

    if pd.isna(value):
        return pd.NaT

    try:
        if isinstance(value, (int, float)):
            # Excel serial date
            if 1 <= value <= 100000:
                return pd.to_datetime(
                    value,
                    unit="D",
                    origin="1899-12-30",
                    errors="coerce"
                )

        text = str(value).strip()

        thai_digits = "๐๑๒๓๔๕๖๗๘๙"
        text = text.translate(
            str.maketrans(thai_digits, "0123456789")
        )

        # Buddhist year to Gregorian year
        match = re.match(
            r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$",
            text
        )

        if match:
            day, month, year = map(int, match.groups())

            if year >= 2400:
                year -= 543

            return pd.to_datetime(
                f"{year}-{month:02d}-{day:02d}",
                errors="coerce"
            )

        result = pd.to_datetime(
            text,
            dayfirst=True,
            errors="coerce"
        )

        if pd.notna(result) and result.year >= 2400:
            result = result.replace(year=result.year - 543)

        return result

    except Exception:
        return pd.NaT


# =====================================================
# 4. EXCEL AND CSV READER
# =====================================================

def find_header_row(raw):

    required_aliases = set(ALIAS_LOOKUP.keys())

    best_row = None
    best_score = 0

    for index in range(min(len(raw), 15)):

        values = [
            normalize_name(v)
            for v in raw.iloc[index].tolist()
        ]

        score = sum(
            1 for value in values
            if value in required_aliases
        )

        if score > best_score:
            best_score = score
            best_row = index

    if best_score < 2:
        return None

    return best_row


def read_excel_file(file):

    sheets = pd.read_excel(
        file,
        sheet_name=None,
        header=None
    )

    valid_frames = []
    errors = []

    for sheet_name, raw in sheets.items():

        if raw.empty:
            continue

        header_row = find_header_row(raw)

        if header_row is None:
            errors.append(
                f"{sheet_name}: ไม่พบหัวตารางที่รู้จัก"
            )
            continue

        headers = raw.iloc[header_row].tolist()

        df = raw.iloc[header_row + 1:].copy()
        df.columns = headers
        df = df.dropna(how="all")

        df = rename_columns(df)

        valid_frames.append(df)

    if not valid_frames:
        raise ValueError(
            "ไม่พบชีตที่มีหัวตารางที่ระบบรองรับ\n"
            + "\n".join(errors)
        )

    return pd.concat(valid_frames, ignore_index=True)


def read_csv_file(file):

    raw = pd.read_csv(
        file,
        header=None,
        encoding="utf-8-sig"
    )

    header_row = find_header_row(raw)

    if header_row is None:
        raise ValueError("ไม่พบหัวตารางในไฟล์ CSV")

    df = raw.iloc[header_row + 1:].copy()
    df.columns = raw.iloc[header_row].tolist()

    return rename_columns(df.dropna(how="all"))


# =====================================================
# 5. PDF READER
# =====================================================

def read_pdf_file(file):

    frames = []

    with pdfplumber.open(file) as pdf:

        for page_number, page in enumerate(pdf.pages, 1):

            tables = page.extract_tables()

            for table in tables:

                if not table or len(table) < 2:
                    continue

                raw = pd.DataFrame(table)

                header_row = find_header_row(raw)

                if header_row is None:
                    continue

                headers = raw.iloc[header_row].tolist()

                df = raw.iloc[header_row + 1:].copy()
                df.columns = headers

                df = df.dropna(how="all")
                df = rename_columns(df)

                frames.append(df)

    if not frames:
        raise ValueError(
            "ไม่พบตารางข้อมูลใน PDF "
            "กรุณาตรวจสอบว่า PDF มีข้อความที่เลือกอ่านได้ "
            "ไม่ใช่ภาพสแกน"
        )

    return pd.concat(frames, ignore_index=True)


# =====================================================
# 6. DATA VALIDATION AND STANDARDIZATION
# =====================================================

def standardize_data(df):

    df = rename_columns(df)
    df = df.copy()

    if "วันที่" not in df.columns:
        raise ValueError(
            "ไม่พบคอลัมน์วันที่ กรุณาตรวจสอบหัวตาราง"
        )

    if "จุดทิ้งขยะ" not in df.columns:
        raise ValueError(
            "ไม่พบคอลัมน์จุดทิ้งขยะ กรุณาตรวจสอบหัวตาราง"
        )

    df["วันที่"] = df["วันที่"].apply(clean_date)

    df["จุดทิ้งขยะ"] = (
        df["จุดทิ้งขยะ"]
        .astype("string")
        .str.strip()
    )

    df["จุดทิ้งขยะ"] = df["จุดทิ้งขยะ"].replace(
        ["", "nan", "None", "<NA>"],
        pd.NA
    )

    # Long format: category + quantity
    if "category" in df.columns and "quantity" in df.columns:

        category_map = {
            "plastic": "plastic",
            "พลาสติก": "plastic",
            "ขยะพลาสติก": "plastic",
            "bottle": "bottle",
            "ขวด": "bottle",
            "ขวดน้ำ": "bottle",
            "ขวดน้ำพลาสติก": "bottle",
            "paper": "paper",
            "กระดาษ": "paper",
            "ขยะกระดาษ": "paper",
            "other": "other",
            "ขยะอื่น": "other",
            "ขยะทั่วไป": "other"
        }

        df["category"] = df["category"].apply(
            lambda x: category_map.get(
                normalize_name(x),
                None
            )
        )

        df["quantity"] = df["quantity"].apply(clean_number)

        df = df[
            df["category"].notna()
        ]

        index_columns = [
            c for c in [
                "ครั้งที่", "วันที่", "จุดทิ้งขยะ"
            ] if c in df.columns
        ]

        if not index_columns:
            raise ValueError(
                "ไม่พบข้อมูลสำหรับจัดกลุ่มประเภทขยะ"
            )

        df = df.pivot_table(
            index=index_columns,
            columns="category",
            values="quantity",
            aggfunc="sum",
            dropna=False
        ).reset_index()

        df.columns.name = None

    # Required waste columns
    waste_columns = [
        "plastic", "bottle", "paper", "other"
    ]

    found_waste = [
        col for col in waste_columns
        if col in df.columns
    ]

    if not found_waste:
        raise ValueError(
            "ไม่พบคอลัมน์ปริมาณขยะ "
            "กรุณาตรวจสอบชื่อประเภทขยะในไฟล์"
        )

    # Missing categories are treated as zero only when
    # at least one waste column was successfully detected.
    for col in waste_columns:
        if col not in df.columns:
            df[col] = 0

    for col in waste_columns:

        converted = df[col].apply(clean_number)

        invalid_count = (
            df[col].notna() & converted.isna()
        ).sum()

        if invalid_count > 0:
            raise ValueError(
                f"คอลัมน์ {col} มีตัวเลขที่อ่านไม่ได้ "
                f"{invalid_count} รายการ"
            )

        df[col] = converted.fillna(0)

    # Remove rows with missing essential information
    df = df.dropna(
        subset=["วันที่", "จุดทิ้งขยะ"]
    )

    if df.empty:
        raise ValueError(
            "ไม่มีแถวข้อมูลที่มีวันที่และจุดทิ้งขยะครบถ้วน"
        )

    df["รวมขยะ (kg)"] = df[
        waste_columns
    ].sum(axis=1)

    df = df.sort_values("วันที่").reset_index(drop=True)

    return df


# =====================================================
# 7. SIDEBAR
# =====================================================

st.sidebar.title("♻️ เมนูหลัก")

menu = st.sidebar.radio(
    "เลือกหน้าการทำงาน",
    [
        "นำเข้าข้อมูล",
        "Dashboard",
        "วิเคราะห์ข้อมูล",
        "พยากรณ์ขยะ"
    ]
)

st.sidebar.caption(
    "Waste Predictive Model"
)


# =====================================================
# 8. FILE UPLOAD
# =====================================================

uploaded_file = st.sidebar.file_uploader(
    "อัปโหลดไฟล์ข้อมูล",
    type=["xlsx", "xls", "csv", "pdf"]
)

if "waste_data" not in st.session_state:
    st.session_state.waste_data = None


if uploaded_file is not None:

    try:

        file_name = uploaded_file.name.lower()

        if file_name.endswith((".xlsx", ".xls")):
            raw_df = read_excel_file(uploaded_file)

        elif file_name.endswith(".csv"):
            raw_df = read_csv_file(uploaded_file)

        elif file_name.endswith(".pdf"):
            raw_df = read_pdf_file(uploaded_file)

        else:
            raise ValueError("ไม่รองรับไฟล์ประเภทนี้")

        data = standardize_data(raw_df)

        st.session_state.waste_data = data

        st.sidebar.success("อ่านข้อมูลสำเร็จ")

    except Exception as error:

        st.sidebar.error("ไม่สามารถอ่านข้อมูลได้")

        st.error(str(error))

        st.warning(
            "ระบบไม่ได้เปลี่ยนข้อมูลที่อ่านไม่สำเร็จ "
            "ให้กลายเป็นข้อมูลศูนย์โดยอัตโนมัติ"
        )


# =====================================================
# 9. DATA CHECK
# =====================================================

data = st.session_state.waste_data

if data is None:

    st.info(
        "กรุณาอัปโหลดไฟล์ Excel, CSV หรือ PDF "
        "จากเมนูด้านซ้าย"
    )

    st.markdown("""
    ### รูปแบบข้อมูลที่รองรับ

    | คอลัมน์ | ตัวอย่าง |
    |---|---|
    | ครั้งที่ | 1 |
    | วันที่ | 10/12/2026 |
    | จุดทิ้งขยะ | โรงอาหาร |
    | plastic | 5 |
    | bottle | 3 |
    | paper | 2 |

    หน่วยปริมาณขยะ: kg
    """)

    st.stop()


# =====================================================
# 10. DATA OVERVIEW
# =====================================================

st.subheader("📋 ข้อมูลที่นำเข้า")

st.dataframe(
    data,
    use_container_width=True,
    hide_index=True
)

csv_data = data.to_csv(
    index=False,
    encoding="utf-8-sig"
)

st.download_button(
    "ดาวน์โหลดข้อมูล CSV",
    data=csv_data,
    file_name="waste_data.csv",
    mime="text/csv"
)

st.divider()


# =====================================================
# 11. DASHBOARD
# =====================================================

if menu == "Dashboard":

    st.header("📊 Waste Dashboard")

    total_waste = data["รวมขยะ (kg)"].sum()
    total_records = len(data)
    total_points = data["จุดทิ้งขยะ"].nunique()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "ปริมาณขยะรวม",
        f"{total_waste:,.2f} kg"
    )

    col2.metric(
        "จำนวนรายการ",
        f"{total_records:,}"
    )

    col3.metric(
        "จำนวนจุดทิ้งขยะ",
        f"{total_points:,}"
    )

    st.subheader("ปริมาณขยะตามประเภท")

    category_names = {
        "plastic": "ขยะพลาสติก",
        "bottle": "ขวดน้ำพลาสติก",
        "paper": "ขยะกระดาษ",
        "other": "ขยะอื่น"
    }

    category_data = pd.DataFrame({
        "ประเภทขยะ": [
            category_names[c]
            for c in category_names
        ],
        "ปริมาณ (kg)": [
            data[c].sum()
            for c in category_names
        ]
    })

    fig = px.bar(
        category_data,
        x="ประเภทขยะ",
        y="ปริมาณ (kg)",
        text_auto=".2f",
        title="ปริมาณขยะแต่ละประเภท",
        color="ประเภทขยะ"
    )

    fig.update_layout(
        xaxis_title="ประเภทขยะ",
        yaxis_title="ปริมาณ (kg)",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("ปริมาณขยะตามจุดทิ้ง")

    point_data = (
        data.groupby("จุดทิ้งขยะ")["รวมขยะ (kg)"]
        .sum()
        .reset_index()
    )

    fig2 = px.bar(
        point_data,
        x="จุดทิ้งขยะ",
        y="รวมขยะ (kg)",
        text_auto=".2f",
        title="ปริมาณขยะแต่ละจุดทิ้ง"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("แนวโน้มปริมาณขยะตามวัน")

    daily_data = (
        data.groupby("วันที่")["รวมขยะ (kg)"]
        .sum()
        .reset_index()
        .sort_values("วันที่")
    )

    fig3 = px.bar(
        daily_data,
        x="วันที่",
        y="รวมขยะ (kg)",
        title="ปริมาณขยะรายวัน"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


# =====================================================
# 12. DATA ANALYSIS
# =====================================================

elif menu == "วิเคราะห์ข้อมูล":

    st.header("🔎 วิเคราะห์ข้อมูลขยะ")

    total_waste = data["รวมขยะ (kg)"].sum()

    st.metric(
        "ปริมาณขยะทั้งหมด",
        f"{total_waste:,.2f} kg"
    )

    st.subheader("สรุปตามจุดทิ้งขยะ")

    summary = (
        data.groupby("จุดทิ้งขยะ")
        [["plastic", "bottle", "paper", "other", "รวมขยะ (kg)"]]
        .sum()
        .reset_index()
    )

    summary = summary.rename(columns={
        "plastic": "พลาสติก (kg)",
        "bottle": "ขวด (kg)",
        "paper": "กระดาษ (kg)",
        "other": "อื่น ๆ (kg)"
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("ประเภทขยะที่มีปริมาณมากที่สุด")

    totals = {
        "ขยะพลาสติก": data["plastic"].sum(),
        "ขวดน้ำพลาสติก": data["bottle"].sum(),
        "ขยะกระดาษ": data["paper"].sum(),
        "ขยะอื่น": data["other"].sum()
    }

    highest = max(totals, key=totals.get)

    st.success(
        f"ประเภทขยะที่มีปริมาณมากที่สุดคือ {highest} "
        f"จำนวน {totals[highest]:,.2f} kg"
    )

    st.subheader("สถิติปริมาณขยะ")

    st.write(
        f"ค่าเฉลี่ยต่อรายการ: "
        f"{data['รวมขยะ (kg)'].mean():,.2f} kg"
    )

    st.write(
        f"ปริมาณสูงสุดต่อรายการ: "
        f"{data['รวมขยะ (kg)'].max():,.2f} kg"
    )

    st.write(
        f"ปริมาณต่ำสุดต่อรายการ: "
        f"{data['รวมขยะ (kg)'].min():,.2f} kg"
    )


# =====================================================
# 13. WASTE FORECAST
# =====================================================

elif menu == "พยากรณ์ขยะ":

    st.header("🔮 Waste Prediction")

    st.write(
        "ใช้ Linear Regression วิเคราะห์แนวโน้ม "
        "และพยากรณ์ปริมาณขยะจากข้อมูลที่นำเข้า"
    )

    daily = (
        data.groupby("วันที่")["รวมขยะ (kg)"]
        .sum()
        .reset_index()
        .sort_values("วันที่")
    )

    if len(daily) < 2:

        st.warning(
            "ต้องมีข้อมูลอย่างน้อย 2 วัน "
            "จึงจะสามารถสร้างแบบจำลองพยากรณ์ได้"
        )

    else:

        daily["วันลำดับ"] = (
            daily["วันที่"] - daily["วันที่"].min()
        ).dt.days

        X = daily[["วันลำดับ"]]
        y = daily["รวมขยะ (kg)"]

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

        st.subheader("เลือกจำนวนวันที่ต้องการพยากรณ์")

        forecast_days = st.slider(
            "จำนวนวัน",
            min_value=1,
            max_value=30,
            value=7
        )

        last_day = int(daily["วันลำดับ"].max())

        future_days = pd.DataFrame({
            "วันลำดับ": range(
                last_day + 1,
                last_day + forecast_days + 1
            )
        })

        future_predictions = model.predict(
            future_days[["วันลำดับ"]]
        )

        future_predictions = [
            max(0, float(value))
            for value in future_predictions
        ]

        future_dates = [
            daily["วันที่"].max()
            + pd.Timedelta(days=i)
            for i in range(1, forecast_days + 1)
        ]

        forecast_df = pd.DataFrame({
            "วันที่พยากรณ์": future_dates,
            "ปริมาณขยะที่คาดการณ์ (kg)": future_predictions
        })

        st.subheader("ผลการพยากรณ์")

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        fig4 = go.Figure()

        fig4.add_trace(
            go.Scatter(
                x=daily["วันที่"],
                y=daily["รวมขยะ (kg)"],
                mode="lines"
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pdfplumber
import io
import re
import unicodedata

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error


# =====================================================
# 1. PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #edf7ed, #f8fff8);
}
h1, h2, h3 {
    color: #176b3a;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #d8eadb;
    padding: 15px;
    border-radius: 12px;
}
.stButton button {
    background-color: #198754;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("♻️ Waste Predictive Model")
st.caption("ระบบวิเคราะห์และพยากรณ์ปริมาณขยะ")


# =====================================================
# 2. COLUMN ALIASES
# =====================================================

ALIASES = {
    "ครั้งที่": [
        "ครั้งที่", "ลำดับ", "no", "number", "id", "ครั้ง"
    ],
    "วันที่": [
        "วันที่", "วันเดือนปี", "วัน/เดือน/ปี",
        "date", "datetime", "วันเวลา", "วันที่เก็บข้อมูล"
    ],
    "จุดทิ้งขยะ": [
        "จุดทิ้งขยะ", "สถานที่", "จุดเก็บขยะ",
        "สถานที่เก็บขยะ", "บริเวณ", "จุดทิ้ง",
        "location", "place", "point", "area"
    ],
    "plastic": [
        "plastic", "ขยะพลาสติก", "พลาสติก",
        "ปริมาณพลาสติก", "ขยะประเภทพลาสติก"
    ],
    "bottle": [
        "bottle", "ขวด", "ขวดน้ำ",
        "ขวดน้ำพลาสติก", "ปริมาณขวด"
    ],
    "paper": [
        "paper", "กระดาษ", "ขยะกระดาษ",
        "ปริมาณกระดาษ"
    ],
    "other": [
        "other", "others", "ขยะอื่น", "ขยะอื่นๆ",
        "ขยะทั่วไป", "เศษขยะ"
    ],
    "category": [
        "ประเภทขยะ", "ชนิดขยะ", "ประเภท",
        "category", "waste type", "waste"
    ],
    "quantity": [
        "ปริมาณ", "จำนวน", "น้ำหนัก",
        "ปริมาณขยะ", "น้ำหนักขยะ",
        "quantity", "weight", "kg"
    ]
}


def normalize_name(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"[\s_\-./]+", "", value)
    value = re.sub(r"[()（）\[\]]", "", value)

    return value


ALIAS_LOOKUP = {}

for standard, names in ALIASES.items():
    for name in names:
        ALIAS_LOOKUP[normalize_name(name)] = standard


def rename_columns(df):
    df = df.copy()

    new_columns = []

    for col in df.columns:
        normalized = normalize_name(col)
        new_columns.append(
            ALIAS_LOOKUP.get(normalized, str(col).strip())
        )

    df.columns = new_columns
    return df


# =====================================================
# 3. DATA CONVERSION
# =====================================================

def clean_number(value):

    if pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()

    if not text or text.lower() in ["nan", "none", "-", "ไม่ระบุ"]:
        return None

    thai_digits = "๐๑๒๓๔๕๖๗๘๙"
    arabic_digits = "0123456789"

    text = text.translate(str.maketrans(thai_digits, arabic_digits))

    text = text.replace(",", "")
    text = re.sub(r"(?i)\s*kg\.?\s*", "", text)
    text = re.sub(r"(?i)\s*กิโลกรัม\s*", "", text)
    text = re.sub(r"[^0-9.\-]", "", text)

    try:
        return float(text)
    except ValueError:
        return None


def clean_date(value):

    if pd.isna(value):
        return pd.NaT

    try:
        if isinstance(value, (int, float)):
            # Excel serial date
            if 1 <= value <= 100000:
                return pd.to_datetime(
                    value,
                    unit="D",
                    origin="1899-12-30",
                    errors="coerce"
                )

        text = str(value).strip()

        thai_digits = "๐๑๒๓๔๕๖๗๘๙"
        text = text.translate(
            str.maketrans(thai_digits, "0123456789")
        )

        # Buddhist year to Gregorian year
        match = re.match(
            r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$",
            text
        )

        if match:
            day, month, year = map(int, match.groups())

            if year >= 2400:
                year -= 543

            return pd.to_datetime(
                f"{year}-{month:02d}-{day:02d}",
                errors="coerce"
            )

        result = pd.to_datetime(
            text,
            dayfirst=True,
            errors="coerce"
        )

        if pd.notna(result) and result.year >= 2400:
            result = result.replace(year=result.year - 543)

        return result

    except Exception:
        return pd.NaT


# =====================================================
# 4. EXCEL AND CSV READER
# =====================================================

def find_header_row(raw):

    required_aliases = set(ALIAS_LOOKUP.keys())

    best_row = None
    best_score = 0

    for index in range(min(len(raw), 15)):

        values = [
            normalize_name(v)
            for v in raw.iloc[index].tolist()
        ]

        score = sum(
            1 for value in values
            if value in required_aliases
        )

        if score > best_score:
            best_score = score
            best_row = index

    if best_score < 2:
        return None

    return best_row


def read_excel_file(file):

    sheets = pd.read_excel(
        file,
        sheet_name=None,
        header=None
    )

    valid_frames = []
    errors = []

    for sheet_name, raw in sheets.items():

        if raw.empty:
            continue

        header_row = find_header_row(raw)

        if header_row is None:
            errors.append(
                f"{sheet_name}: ไม่พบหัวตารางที่รู้จัก"
            )
            continue

        headers = raw.iloc[header_row].tolist()

        df = raw.iloc[header_row + 1:].copy()
        df.columns = headers
        df = df.dropna(how="all")

        df = rename_columns(df)

        valid_frames.append(df)

    if not valid_frames:
        raise ValueError(
            "ไม่พบชีตที่มีหัวตารางที่ระบบรองรับ\n"
            + "\n".join(errors)
        )

    return pd.concat(valid_frames, ignore_index=True)


def read_csv_file(file):

    raw = pd.read_csv(
        file,
        header=None,
        encoding="utf-8-sig"
    )

    header_row = find_header_row(raw)

    if header_row is None:
        raise ValueError("ไม่พบหัวตารางในไฟล์ CSV")

    df = raw.iloc[header_row + 1:].copy()
    df.columns = raw.iloc[header_row].tolist()

    return rename_columns(df.dropna(how="all"))


# =====================================================
# 5. PDF READER
# =====================================================

def read_pdf_file(file):

    frames = []

    with pdfplumber.open(file) as pdf:

        for page_number, page in enumerate(pdf.pages, 1):

            tables = page.extract_tables()

            for table in tables:

                if not table or len(table) < 2:
                    continue

                raw = pd.DataFrame(table)

                header_row = find_header_row(raw)

                if header_row is None:
                    continue

                headers = raw.iloc[header_row].tolist()

                df = raw.iloc[header_row + 1:].copy()
                df.columns = headers

                df = df.dropna(how="all")
                df = rename_columns(df)

                frames.append(df)

    if not frames:
        raise ValueError(
            "ไม่พบตารางข้อมูลใน PDF "
            "กรุณาตรวจสอบว่า PDF มีข้อความที่เลือกอ่านได้ "
            "ไม่ใช่ภาพสแกน"
        )

    return pd.concat(frames, ignore_index=True)


# =====================================================
# 6. DATA VALIDATION AND STANDARDIZATION
# =====================================================

def standardize_data(df):

    df = rename_columns(df)
    df = df.copy()

    if "วันที่" not in df.columns:
        raise ValueError(
            "ไม่พบคอลัมน์วันที่ กรุณาตรวจสอบหัวตาราง"
        )

    if "จุดทิ้งขยะ" not in df.columns:
        raise ValueError(
            "ไม่พบคอลัมน์จุดทิ้งขยะ กรุณาตรวจสอบหัวตาราง"
        )

    df["วันที่"] = df["วันที่"].apply(clean_date)

    df["จุดทิ้งขยะ"] = (
        df["จุดทิ้งขยะ"]
        .astype("string")
        .str.strip()
    )

    df["จุดทิ้งขยะ"] = df["จุดทิ้งขยะ"].replace(
        ["", "nan", "None", "<NA>"],
        pd.NA
    )

    # Long format: category + quantity
    if "category" in df.columns and "quantity" in df.columns:

        category_map = {
            "plastic": "plastic",
            "พลาสติก": "plastic",
            "ขยะพลาสติก": "plastic",
            "bottle": "bottle",
            "ขวด": "bottle",
            "ขวดน้ำ": "bottle",
            "ขวดน้ำพลาสติก": "bottle",
            "paper": "paper",
            "กระดาษ": "paper",
            "ขยะกระดาษ": "paper",
            "other": "other",
            "ขยะอื่น": "other",
            "ขยะทั่วไป": "other"
        }

        df["category"] = df["category"].apply(
            lambda x: category_map.get(
                normalize_name(x),
                None
            )
        )

        df["quantity"] = df["quantity"].apply(clean_number)

        df = df[
            df["category"].notna()
        ]

        index_columns = [
            c for c in [
                "ครั้งที่", "วันที่", "จุดทิ้งขยะ"
            ] if c in df.columns
        ]

        if not index_columns:
            raise ValueError(
                "ไม่พบข้อมูลสำหรับจัดกลุ่มประเภทขยะ"
            )

        df = df.pivot_table(
            index=index_columns,
            columns="category",
            values="quantity",
            aggfunc="sum",
            dropna=False
        ).reset_index()

        df.columns.name = None

    # Required waste columns
    waste_columns = [
        "plastic", "bottle", "paper", "other"
    ]

    found_waste = [
        col for col in waste_columns
        if col in df.columns
    ]

    if not found_waste:
        raise ValueError(
            "ไม่พบคอลัมน์ปริมาณขยะ "
            "กรุณาตรวจสอบชื่อประเภทขยะในไฟล์"
        )

    # Missing categories are treated as zero only when
    # at least one waste column was successfully detected.
    for col in waste_columns:
        if col not in df.columns:
            df[col] = 0

    for col in waste_columns:

        converted = df[col].apply(clean_number)

        invalid_count = (
            df[col].notna() & converted.isna()
        ).sum()

        if invalid_count > 0:
            raise ValueError(
                f"คอลัมน์ {col} มีตัวเลขที่อ่านไม่ได้ "
                f"{invalid_count} รายการ"
            )

        df[col] = converted.fillna(0)

    # Remove rows with missing essential information
    df = df.dropna(
        subset=["วันที่", "จุดทิ้งขยะ"]
    )

    if df.empty:
        raise ValueError(
            "ไม่มีแถวข้อมูลที่มีวันที่และจุดทิ้งขยะครบถ้วน"
        )

    df["รวมขยะ (kg)"] = df[
        waste_columns
    ].sum(axis=1)

    df = df.sort_values("วันที่").reset_index(drop=True)

    return df


# =====================================================
# 7. SIDEBAR
# =====================================================

st.sidebar.title("♻️ เมนูหลัก")

menu = st.sidebar.radio(
    "เลือกหน้าการทำงาน",
    [
        "นำเข้าข้อมูล",
        "Dashboard",
        "วิเคราะห์ข้อมูล",
        "พยากรณ์ขยะ"
    ]
)

st.sidebar.caption(
    "Waste Predictive Model"
)


# =====================================================
# 8. FILE UPLOAD
# =====================================================

uploaded_file = st.sidebar.file_uploader(
    "อัปโหลดไฟล์ข้อมูล",
    type=["xlsx", "xls", "csv", "pdf"]
)

if "waste_data" not in st.session_state:
    st.session_state.waste_data = None


if uploaded_file is not None:

    try:

        file_name = uploaded_file.name.lower()

        if file_name.endswith((".xlsx", ".xls")):
            raw_df = read_excel_file(uploaded_file)

        elif file_name.endswith(".csv"):
            raw_df = read_csv_file(uploaded_file)

        elif file_name.endswith(".pdf"):
            raw_df = read_pdf_file(uploaded_file)

        else:
            raise ValueError("ไม่รองรับไฟล์ประเภทนี้")

        data = standardize_data(raw_df)

        st.session_state.waste_data = data

        st.sidebar.success("อ่านข้อมูลสำเร็จ")

    except Exception as error:

        st.sidebar.error("ไม่สามารถอ่านข้อมูลได้")

        st.error(str(error))

        st.warning(
            "ระบบไม่ได้เปลี่ยนข้อมูลที่อ่านไม่สำเร็จ "
            "ให้กลายเป็นข้อมูลศูนย์โดยอัตโนมัติ"
        )


# =====================================================
# 9. DATA CHECK
# =====================================================

data = st.session_state.waste_data

if data is None:

    st.info(
        "กรุณาอัปโหลดไฟล์ Excel, CSV หรือ PDF "
        "จากเมนูด้านซ้าย"
    )

    st.markdown("""
    ### รูปแบบข้อมูลที่รองรับ

    | คอลัมน์ | ตัวอย่าง |
    |---|---|
    | ครั้งที่ | 1 |
    | วันที่ | 10/12/2026 |
    | จุดทิ้งขยะ | โรงอาหาร |
    | plastic | 5 |
    | bottle | 3 |
    | paper | 2 |

    หน่วยปริมาณขยะ: kg
    """)

    st.stop()


# =====================================================
# 10. DATA OVERVIEW
# =====================================================

st.subheader("📋 ข้อมูลที่นำเข้า")

st.dataframe(
    data,
    use_container_width=True,
    hide_index=True
)

csv_data = data.to_csv(
    index=False,
    encoding="utf-8-sig"
)

st.download_button(
    "ดาวน์โหลดข้อมูล CSV",
    data=csv_data,
    file_name="waste_data.csv",
    mime="text/csv"
)

st.divider()


# =====================================================
# 11. DASHBOARD
# =====================================================

if menu == "Dashboard":

    st.header("📊 Waste Dashboard")

    total_waste = data["รวมขยะ (kg)"].sum()
    total_records = len(data)
    total_points = data["จุดทิ้งขยะ"].nunique()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "ปริมาณขยะรวม",
        f"{total_waste:,.2f} kg"
    )

    col2.metric(
        "จำนวนรายการ",
        f"{total_records:,}"
    )

    col3.metric(
        "จำนวนจุดทิ้งขยะ",
        f"{total_points:,}"
    )

    st.subheader("ปริมาณขยะตามประเภท")

    category_names = {
        "plastic": "ขยะพลาสติก",
        "bottle": "ขวดน้ำพลาสติก",
        "paper": "ขยะกระดาษ",
        "other": "ขยะอื่น"
    }

    category_data = pd.DataFrame({
        "ประเภทขยะ": [
            category_names[c]
            for c in category_names
        ],
        "ปริมาณ (kg)": [
            data[c].sum()
            for c in category_names
        ]
    })

    fig = px.bar(
        category_data,
        x="ประเภทขยะ",
        y="ปริมาณ (kg)",
        text_auto=".2f",
        title="ปริมาณขยะแต่ละประเภท",
        color="ประเภทขยะ"
    )

    fig.update_layout(
        xaxis_title="ประเภทขยะ",
        yaxis_title="ปริมาณ (kg)",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("ปริมาณขยะตามจุดทิ้ง")

    point_data = (
        data.groupby("จุดทิ้งขยะ")["รวมขยะ (kg)"]
        .sum()
        .reset_index()
    )

    fig2 = px.bar(
        point_data,
        x="จุดทิ้งขยะ",
        y="รวมขยะ (kg)",
        text_auto=".2f",
        title="ปริมาณขยะแต่ละจุดทิ้ง"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("แนวโน้มปริมาณขยะตามวัน")

    daily_data = (
        data.groupby("วันที่")["รวมขยะ (kg)"]
        .sum()
        .reset_index()
        .sort_values("วันที่")
    )

    fig3 = px.bar(
        daily_data,
        x="วันที่",
        y="รวมขยะ (kg)",
        title="ปริมาณขยะรายวัน"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


# =====================================================
# 12. DATA ANALYSIS
# =====================================================

elif menu == "วิเคราะห์ข้อมูล":

    st.header("🔎 วิเคราะห์ข้อมูลขยะ")

    total_waste = data["รวมขยะ (kg)"].sum()

    st.metric(
        "ปริมาณขยะทั้งหมด",
        f"{total_waste:,.2f} kg"
    )

    st.subheader("สรุปตามจุดทิ้งขยะ")

    summary = (
        data.groupby("จุดทิ้งขยะ")
        [["plastic", "bottle", "paper", "other", "รวมขยะ (kg)"]]
        .sum()
        .reset_index()
    )

    summary = summary.rename(columns={
        "plastic": "พลาสติก (kg)",
        "bottle": "ขวด (kg)",
        "paper": "กระดาษ (kg)",
        "other": "อื่น ๆ (kg)"
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("ประเภทขยะที่มีปริมาณมากที่สุด")

    totals = {
        "ขยะพลาสติก": data["plastic"].sum(),
        "ขวดน้ำพลาสติก": data["bottle"].sum(),
        "ขยะกระดาษ": data["paper"].sum(),
        "ขยะอื่น": data["other"].sum()
    }

    highest = max(totals, key=totals.get)

    st.success(
        f"ประเภทขยะที่มีปริมาณมากที่สุดคือ {highest} "
        f"จำนวน {totals[highest]:,.2f} kg"
    )

    st.subheader("สถิติปริมาณขยะ")

    st.write(
        f"ค่าเฉลี่ยต่อรายการ: "
        f"{data['รวมขยะ (kg)'].mean():,.2f} kg"
    )

    st.write(
        f"ปริมาณสูงสุดต่อรายการ: "
        f"{data['รวมขยะ (kg)'].max():,.2f} kg"
    )

    st.write(
        f"ปริมาณต่ำสุดต่อรายการ: "
        f"{data['รวมขยะ (kg)'].min():,.2f} kg"
    )


# =====================================================
# 13. WASTE FORECAST
# =====================================================

elif menu == "พยากรณ์ขยะ":

    st.header("🔮 Waste Prediction")

    st.write(
        "ใช้ Linear Regression วิเคราะห์แนวโน้ม "
        "และพยากรณ์ปริมาณขยะจากข้อมูลที่นำเข้า"
    )

    daily = (
        data.groupby("วันที่")["รวมขยะ (kg)"]
        .sum()
        .reset_index()
        .sort_values("วันที่")
    )

    if len(daily) < 2:

        st.warning(
            "ต้องมีข้อมูลอย่างน้อย 2 วัน "
            "จึงจะสามารถสร้างแบบจำลองพยากรณ์ได้"
        )

    else:

        daily["วันลำดับ"] = (
            daily["วันที่"] - daily["วันที่"].min()
        ).dt.days

        X = daily[["วันลำดับ"]]
        y = daily["รวมขยะ (kg)"]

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

        st.subheader("เลือกจำนวนวันที่ต้องการพยากรณ์")

        forecast_days = st.slider(
            "จำนวนวัน",
            min_value=1,
            max_value=30,
            value=7
        )

        last_day = int(daily["วันลำดับ"].max())

        future_days = pd.DataFrame({
            "วันลำดับ": range(
                last_day + 1,
                last_day + forecast_days + 1
            )
        })

        future_predictions = model.predict(
            future_days[["วันลำดับ"]]
        )

        future_predictions = [
            max(0, float(value))
            for value in future_predictions
        ]

        future_dates = [
            daily["วันที่"].max()
            + pd.Timedelta(days=i)
            for i in range(1, forecast_days + 1)
        ]

        forecast_df = pd.DataFrame({
            "วันที่พยากรณ์": future_dates,
            "ปริมาณขยะที่คาดการณ์ (kg)": future_predictions
        })

        st.subheader("ผลการพยากรณ์")

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        fig4 = go.Figure()

        fig4.add_trace(
            go.Scatter(
                x=daily["วันที่"],
                y=daily["รวมขยะ (kg)"],
                mode="l
