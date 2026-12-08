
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
    "ร้านค้าสวัสดิการ",
    "หน้าอาคารเรียนคลองเขม้า"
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

# =========================
# DATA PREPARATION
# =========================

def prepare_data(raw):

    df = standardize_columns(raw)

    # Remove completely empty columns and rows
    df = df.dropna(axis=1, how="all")
    df = df.dropna(axis=0, how="all")

    if df.empty:
        raise ValueError("ไม่พบข้อมูลในไฟล์")

    # Find date column automatically
    if "วันที่" not in df.columns:
        for col in df.columns:
            if "date" in clean_header(col) or "วัน" in str(col):
                df = df.rename(columns={col: "วันที่"})
                break

    # Find location column automatically
    if "จุดทิ้งขยะ" not in df.columns:
        for col in df.columns:
            name = clean_header(col)
            if any(x in name for x in [
                "สถานที่", "จุดทิ้ง", "จุดเก็บ",
                "location", "place", "บริเวณ"
            ]):
                df = df.rename(columns={col: "จุดทิ้งขยะ"})
                break

    # Date is essential
    if "วันที่" not in df.columns:
        raise ValueError(
            "ไม่พบคอลัมน์วันที่ กรุณาตรวจสอบข้อมูลในไฟล์"
        )

    # Location is essential
    if "จุดทิ้งขยะ" not in df.columns:
        raise ValueError(
            "ไม่พบคอลัมน์จุดทิ้งขยะ กรุณาตรวจสอบข้อมูลในไฟล์"
        )

    # Find generic quantity column
    if "ปริมาณ" not in df.columns:
        for col in df.columns:
            name = clean_header(col)
            if any(x in name for x in [
                "น้ำหนัก", "ปริมาณ", "quantity",
                "weight", "amount"
            ]):
                df = df.rename(columns={col: "ปริมาณ"})
                break

    # Long format: date, location, waste type, quantity
    if "ประเภทขยะ" in df.columns and "ปริมาณ" in df.columns:

        type_map = {
            "plastic": "plastic",
            "ขยะพลาสติก": "plastic",
            "พลาสติก": "plastic",
            "bottle": "bottle",
            "ขวดน้ำพลาสติก": "bottle",
            "ขวดพลาสติก": "bottle",
            "paper": "paper",
            "ขยะกระดาษ": "paper",
            "กระดาษ": "paper"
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

        df["วันที่"] = pd.to_datetime(
            df["วันที่"], errors="coerce", dayfirst=True
        )

        df["จุดทิ้งขยะ"] = (
            df["จุดทิ้งขยะ"].astype(str).str.strip()
        )

        if df[["วันที่", "จุดทิ้งขยะ", "ปริมาณ"]].isna().any().any():
            raise ValueError("พบข้อมูลวันที่ สถานที่ หรือปริมาณที่ไม่ถูกต้อง")

        if (df["ปริมาณ"] < 0).any():
            raise ValueError("ปริมาณขยะต้องไม่ติดลบ")

        df = df.pivot_table(
            index=["วันที่", "จุดทิ้งขยะ"],
            columns="ประเภทขยะ",
            values="ปริมาณ",
            aggfunc="sum",
            fill_value=0
        ).reset_index()

        df.columns.name = None

    # Wide format
    else:

        for col in ["plastic", "bottle", "paper", "other"]:
            if col not in df.columns:
                df[col] = 0

        # Generic quantity without waste type
        if "ปริมาณ" in df.columns and not any(
            col in raw.columns
            for col in ["plastic", "bottle", "paper", "other"]
        ):
            df["other"] = pd.to_numeric(
                df["ปริมาณ"].astype(str).str.replace(",", ""),
                errors="coerce"
            )

    # Add sequence if missing
    if "ครั้งที่" not in df.columns:
        df["ครั้งที่"] = range(1, len(df) + 1)

    # Convert date
    df["วันที่"] = pd.to_datetime(
        df["วันที่"],
        errors="coerce",
        dayfirst=True
    )

    # Clean location
    df["จุดทิ้งขยะ"] = (
        df["จุดทิ้งขยะ"].astype(str).str.strip()
    )

    # Convert quantities
    for col in ["plastic", "bottle", "paper", "other"]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ""),
            errors="coerce"
        ).fillna(0)

    if df["วันที่"].isna().any():
        raise ValueError("พบวันที่ที่ไม่ถูกต้อง")

    if (
        df["จุดทิ้งขยะ"].isna().any()
        or df["จุดทิ้งขยะ"].eq("").any()
        or df["จุดทิ้งขยะ"].eq("nan").any()
    ):
        raise ValueError("พบข้อมูลจุดทิ้งขยะที่ไม่ถูกต้อง")

    if (df[["plastic", "bottle", "paper", "other"]] < 0).any().any():
        raise ValueError("ปริมาณขยะต้องไม่ติดลบ")

    df = df[COLUMNS].copy()

    return df

# =========================
# READ EXCEL
# =========================

def read_excel_file(file):

    excel = pd.ExcelFile(file, engine="openpyxl")
    errors = []

    for sheet in excel.sheet_names:
        try:
            df = pd.read_excel(
                excel,
                sheet_name=sheet
            )

            return prepare_data(df)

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
        raw = pd.read_csv(
            file,
            encoding="utf-8-sig"
        )
    except UnicodeDecodeError:
        file.seek(0)
        raw = pd.read_csv(
            file,
            encoding="cp874"
        )

    return prepare_data(raw)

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

        c1.metric("จำนวนครั้งที่บันทึก", len(df))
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

        st.subheader("ข้อมูลทั้งหมด")
        st.dataframe(df, use_container_width=True)

# =========================
# MANUAL ENTRY
# =========================

elif page == "บันทึกข้อมูล":

    st.header("📝 บันทึกข้อมูลขยะ")

    with st.form("entry_form"):

        number = st.number_input(
            "ครั้งที่",
            min_value=1,
            step=1
        )

        date = st.date_input("วันที่")

        point = st.selectbox(
            "จุดทิ้งขยะ",
            POINTS
        )

        plastic = st.number_input(
            "ขยะพลาสติก (kg)",
            min_value=0.0
        )

        bottle = st.number_input(
            "ขวดน้ำพลาสติก (kg)",
            min_value=0.0
        )

        paper = st.number_input(
            "ขยะกระดาษ (kg)",
            min_value=0.0
        )

        other = st.number_input(
            "ขยะอื่น ๆ (kg)",
            min_value=0.0
        )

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

    st.write(
        "รองรับไฟล์ Excel (.xlsx) และ CSV (.csv)"
    )

    st.info(
        "ระบบจะตรวจจับชื่อคอลัมน์และจัดรูปแบบข้อมูลให้อัตโนมัติ"
    )

    uploaded = st.file_uploader(
        "เลือกไฟล์ข้อมูล",
        type=["xlsx", "csv"]
    )

    if uploaded:

        try:

            if uploaded.name.lower().endswith(".xlsx"):
                imported = read_excel_file(uploaded)

            else:
                imported = read_csv_file(uploaded)

            st.success("อ่านไฟล์สำเร็จ")

            st.subheader("ตัวอย่างข้อมูล")
            st.dataframe(imported, use_container_width=True)

            st.caption(
                "หน่วยปริมาณขยะเป็น kg "
                "กรุณาตรวจสอบข้อมูลก่อนยืนยันนำเข้า"
            )

            if st.button("ยืนยันนำเข้าข้อมูล"):

                st.session_state.records = pd.concat(
                    [
                        st.session_state.records,
                        imported
                    ],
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

        df = df.sort_values("วันที่").reset_index(drop=True)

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

        st.plotly_chart(
            fig,
            use_container_width=True
        )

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
   df = standardize_columns(df)

    missing = [col for col in COLUMNS if col not in df.columns]

    if missing:
        raise ValueError(
            "ไม่พบคอลัมน์ที่จำเป็น: " + ", ".join(missing)
        )

    df = df[COLUMNS].copy()

    df["วันที่"] = pd.to_datetime(
        df["วันที่"],
        errors="coerce",
        dayfirst=True
    )

    df["จุดทิ้งขยะ"] = df["จุดทิ้งขยะ"].astype(str).str.strip()

    for col in ["plastic", "bottle", "paper"]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ""),
            errors="coerce"
        )

    if df[["วันที่", "จุดทิ้งขยะ"]].isna().any().any():
        raise ValueError("พบข้อมูลวันที่หรือจุดทิ้งขยะที่ไม่ถูกต้อง")

    if df[["plastic", "bottle", "paper"]].isna().any().any():
        raise ValueError("พบปริมาณขยะที่ไม่ใช่ตัวเลขหรือไม่มีข้อมูล")

    if (df[["plastic", "bottle", "paper"]] < 0).any().any():
        raise ValueError("ปริมาณขยะต้องไม่ติดลบ")

    return df

# =========================
# READ EXCEL
# =========================

def read_excel_file(file):

    excel = pd.ExcelFile(file, engine="openpyxl")
    errors = []

    for sheet in excel.sheet_names:
        try:
            df = pd.read_excel(
                excel,
                sheet_name=sheet
            )

            df = prepare_data(df)
            return df

        except Exception as e:
            errors.append(f"{sheet}: {e}")

    raise ValueError(
        "ไม่สามารถอ่านตาราง Excel ได้\n" +
        "\n".join(errors)
    )

# =========================
# READ PDF
# =========================

def read_pdf_file(file):

    all_tables = []
    errors = []

    with pdfplumber.open(file) as pdf:

        for page_number, page in enumerate(pdf.pages, start=1):

            tables = page.extract_tables()

            for table in tables:

                if not table or len(table) < 2:
                    continue

                df = pd.DataFrame(
                    table[1:],
                    columns=table[0]
                )

                try:
                    df = prepare_data(df)
                    all_tables.append(df)

                except Exception as e:
                    errors.append(
                        f"หน้า {page_number}: {e}"
                    )

    if not all_tables:
        raise ValueError(
            "ไม่พบตาราง PDF ที่มีคอลัมน์ครบ "
            "ตรวจสอบหัวตารางและรูปแบบไฟล์อีกครั้ง\n" +
            "\n".join(errors)
        )

    return pd.concat(all_tables, ignore_index=True)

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

    df = st.session_state.records

    if df.empty:
        st.info("ยังไม่มีข้อมูล กรุณาบันทึกหรือนำเข้าข้อมูลก่อน")
    else:

        df["รวม"] = df[
            ["plastic", "bottle", "paper"]
        ].sum(axis=1)

        c1, c2, c3 = st.columns(3)

        c1.metric("จำนวนครั้งที่บันทึก", len(df))
        c2.metric("ปริมาณขยะรวม", f"{df['รวม'].sum():,.2f} kg")
        c3.metric("จุดเก็บข้อมูล", df["จุดทิ้งขยะ"].nunique())

        st.subheader("ปริมาณขยะแต่ละประเภท")

        total = pd.DataFrame({
            "ประเภทขยะ": [
                "ขยะพลาสติก",
                "ขวดน้ำพลาสติก",
                "ขยะกระดาษ"
            ],
            "ปริมาณ (kg)": [
                df["plastic"].sum(),
                df["bottle"].sum(),
                df["paper"].sum()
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

        st.subheader("ข้อมูลทั้งหมด")
        st.dataframe(df, use_container_width=True)

# =========================
# MANUAL ENTRY
# =========================

elif page == "บันทึกข้อมูล":

    st.header("📝 บันทึกข้อมูลขยะ")

    with st.form("entry_form"):

        number = st.number_input(
            "ครั้งที่",
            min_value=1,
            step=1
        )

        date = st.date_input("วันที่")

        point = st.selectbox(
            "จุดทิ้งขยะ",
            POINTS
        )

        plastic = st.number_input(
            "ขยะพลาสติก (kg)",
            min_value=0.0
        )

        bottle = st.number_input(
            "ขวดน้ำพลาสติก (kg)",
            min_value=0.0
        )

        paper = st.number_input(
            "ขยะกระดาษ (kg)",
            min_value=0.0
        )

        submit = st.form_submit_button("บันทึกข้อมูล")

        if submit:

            new = pd.DataFrame([{
                "ครั้งที่": number,
                "วันที่": pd.to_datetime(date),
                "จุดทิ้งขยะ": point,
                "plastic": plastic,
                "bottle": bottle,
                "paper": paper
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

    st.write(
        "รองรับไฟล์ Excel (.xlsx), CSV (.csv) และ PDF (.pdf)"
    )

    uploaded = st.file_uploader(
        "เลือกไฟล์ข้อมูล",
        type=["xlsx", "csv", "pdf"]
    )

    if uploaded:

        try:

            if uploaded.name.lower().endswith(".xlsx"):
                imported = read_excel_file(uploaded)

            elif uploaded.name.lower().endswith(".csv"):
                try:
                    raw = pd.read_csv(
                        uploaded,
                        encoding="utf-8-sig"
                    )
                except UnicodeDecodeError:
                    uploaded.seek(0)
                    raw = pd.read_csv(
                        uploaded,
                        encoding="cp874"
                    )

                imported = prepare_data(raw)

            elif uploaded.name.lower().endswith(".pdf"):
                imported = read_pdf_file(uploaded)

            st.success("อ่านไฟล์สำเร็จ")

            st.subheader("ตัวอย่างข้อมูล")
            st.dataframe(imported, use_container_width=True)

            st.caption(
                "ตรวจสอบว่าปริมาณขยะทุกประเภทมีหน่วยเป็น kg ก่อนนำเข้า"
            )

            if st.button("ยืนยันนำเข้าข้อมูล"):

                st.session_state.records = pd.concat(
                    [
                        st.session_state.records,
                        imported
                    ],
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
            ["plastic", "bottle", "paper"]
        ].sum(axis=1)

        df = df.sort_values("วันที่").reset_index(drop=True)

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

        st.plotly_chart(
            fig,
            use_container_width=True
        )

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
            "ขยะกระดาษ": df["paper"].sum()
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

        else:
            st.write(
                "ควรส่งเสริมการใช้กระดาษอย่างประหยัด "
                "และแยกกระดาษที่สามารถนำกลับมาใช้ใหม่ได้"
            )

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
