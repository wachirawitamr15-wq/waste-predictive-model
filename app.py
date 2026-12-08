
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pdfplumber
import io

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# ==============================
# PAGE SETTINGS
# ==============================

st.set_page_config(
    page_title="Waste Predictive Model",
    page_icon="♻️",
    layout="wide"
)

# ==============================
# ECO GREEN DESIGN
# ==============================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e8f5e9, #f1f8e9, #ffffff);
}
[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}
h1, h2, h3 {
    color: #216b45 !important;
    font-weight: 700 !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #d9f0df, #eff8ef);
    border-right: 1px solid #c5e3ce;
}
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #cce5d2;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 4px 12px rgba(40,100,60,0.07);
}
[data-testid="stMetricValue"] {
    color: #23834f;
}
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, #43a66b, #176b43);
    color: white !important;
    border: none;
    border-radius: 14px;
    padding: 10px 18px;
    font-weight: bold;
}
.stButton > button:hover {
    background: #145c38;
    color: white !important;
}
[data-testid="stDataFrame"] {
    border-radius: 15px;
    overflow: hidden;
}
div[data-baseweb="select"] > div {
    border-radius: 12px;
}
div[data-baseweb="input"] > div {
    border-radius: 12px;
}
hr {
    border-color: #cce5d2;
}
</style>
""", unsafe_allow_html=True)

st.title("♻️ Waste Predictive Model")
st.caption(
    "ระบบบันทึก วิเคราะห์ และพยากรณ์ปริมาณขยะภายในโรงเรียน"
)

st.info("หน่วยปริมาณขยะทั้งหมดในระบบคือ กิโลกรัม (kg)")

# ==============================
# BASIC SETTINGS
# ==============================

POINTS = [
    "โรงอาหาร",
    "ร้านค้าสวัสดิการ",
    "หน้าอาคารเรียนคลองเขม้า"
]

TYPES = {
    "ขยะพลาสติก": "plastic",
    "ขวดน้ำพลาสติก": "bottle",
    "ขยะกระดาษ": "paper"
}

REQUIRED = [
    "ครั้งที่",
    "วันที่",
    "จุดทิ้งขยะ",
    "plastic",
    "bottle",
    "paper"
]

ALIASES = {
    "ครั้งที่": ["ครั้งที่", "ลำดับ", "รอบที่"],
    "วันที่": ["วันที่", "date", "วัน/เดือน/ปี"],
    "จุดทิ้งขยะ": [
        "จุดทิ้งขยะ",
        "จุดเก็บข้อมูล",
        "สถานที่",
        "จุดเก็บ"
    ],
    "plastic": ["plastic", "ขยะพลาสติก"],
    "bottle": ["bottle", "ขวดน้ำพลาสติก"],
    "paper": ["paper", "ขยะกระดาษ"]
}


# ==============================
# DATA PROCESSING
# ==============================

def clean_header(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("\n", "")
    )


def standardize_columns(data):
    data = data.copy()
    rename = {}

    for column in data.columns:
        key = clean_header(column)

        for standard, aliases in ALIASES.items():
            alias_keys = [clean_header(x) for x in aliases]

            if key in alias_keys:
                rename[column] = standard
                break

    return data.rename(columns=rename)


def prepare_data(data):
    data = standardize_columns(data)

    missing = [
        column for column in REQUIRED
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            "คอลัมน์ไม่ครบ ได้แก่ " + ", ".join(missing)
        )

    data = data[REQUIRED].copy()

    data["ครั้งที่"] = pd.to_numeric(
        data["ครั้งที่"], errors="coerce"
    )

    for col in ["plastic", "bottle", "paper"]:
        data[col] = pd.to_numeric(
            data[col].astype(str).str.replace(
                ",", "", regex=False
            ),
            errors="coerce"
        )

    data["วันที่"] = data["วันที่"].astype(str).str.strip()
    data["จุดทิ้งขยะ"] = (
        data["จุดทิ้งขยะ"].astype(str).str.strip()
    )

    valid = (
        data["ครั้งที่"].notna()
        & data["ครั้งที่"].gt(0)
        & data[["plastic", "bottle", "paper"]].notna().all(axis=1)
        & data[["plastic", "bottle", "paper"]].ge(0).all(axis=1)
        & data["วันที่"].ne("")
        & data["วันที่"].str.lower().ne("nan")
        & data["จุดทิ้งขยะ"].ne("")
        & data["จุดทิ้งขยะ"].str.lower().ne("nan")
    )

    data = data.loc[valid].copy()
    data["ครั้งที่"] = data["ครั้งที่"].astype(int)

    return data


# ==============================
# READ PDF TABLES
# ==============================

def read_pdf(file):
    records = []

    with pdfplumber.open(file) as pdf:

        for page in pdf.pages:

            tables = page.extract_tables()

            for table in tables:

                if not table:
                    continue

                header_index = None
                header_map = {}

                for i, row in enumerate(table):

                    if not row:
                        continue

                    found = {}

                    for j, cell in enumerate(row):

                        key = clean_header(cell or "")

                        for standard, aliases in ALIASES.items():

                            alias_keys = [
                                clean_header(x) for x in aliases
                            ]

                            if key in alias_keys:
                                found[standard] = j
                                break

                    if all(col in found for col in REQUIRED):
                        header_index = i
                        header_map = found
                        break

                if header_index is None:
                    continue

                for row in table[header_index + 1:]:

                    if not row:
                        continue

                    try:
                        record = {
                            col: row[header_map[col]]
                            for col in REQUIRED
                        }

                        records.append(record)

                    except (IndexError, TypeError):
                        continue

    if not records:
        raise ValueError(
            "ไม่พบตาราง PDF ที่มีคอลัมน์ครบตามที่กำหนด"
        )

    return pd.DataFrame(records)


# ==============================
# SESSION STATE
# ==============================

if "records" not in st.session_state:
    st.session_state.records = pd.DataFrame(
        columns=REQUIRED
    )

df = st.session_state.records

page = st.sidebar.radio(
    "เมนูหลัก",
    [
        "ภาพรวม",
        "บันทึกข้อมูล",
        "นำเข้าข้อมูล",
        "วิเคราะห์และพยากรณ์",
        "คำแนะนำการจัดการ"
    ]
)


# ==============================
# OVERVIEW
# ==============================

if page == "ภาพรวม":

    st.subheader("📊 ภาพรวมข้อมูลขยะ")

    if df.empty:

        st.info(
            "ยังไม่มีข้อมูล เริ่มบันทึกได้ที่เมนูด้านซ้าย"
        )

    else:

        total = df[
            ["plastic", "bottle", "paper"]
        ].sum()

        a, b, c = st.columns(3)

        a.metric("รายการบันทึก", len(df))

        b.metric(
            "ปริมาณขยะรวม",
            f"{total.sum():,.2f} kg"
        )

        c.metric(
            "จุดเก็บข้อมูล",
            df["จุดทิ้งขยะ"].nunique()
        )

        chart = pd.DataFrame({
            "ประเภทขยะ": [
                "ขยะพลาสติก",
                "ขวดน้ำพลาสติก",
                "ขยะกระดาษ"
            ],
            "ปริมาณ (kg)": total.values
        })

        fig = px.bar(
            chart,
            x="ประเภทขยะ",
            y="ปริมาณ (kg)",
            title="ปริมาณขยะแต่ละประเภท (kg)",
            text_auto=".2f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("ตารางข้อมูลทั้งหมด")
        st.dataframe(df, use_container_width=True)


# ==============================
# MANUAL ENTRY
# ==============================

elif page == "บันทึกข้อมูล":

    st.subheader("📝 บันทึกปริมาณขยะ")

    with st.form("entry"):

        x, y = st.columns(2)

        round_no = x.number_input(
            "ครั้งที่",
            min_value=1,
            value=max(1, len(df) + 1),
            step=1
        )

        date = y.date_input("วันที่")

        point = st.selectbox(
            "จุดเก็บข้อมูล",
            POINTS
        )

        st.write("กรอกปริมาณขยะ (กิโลกรัม)")

        x, y, z = st.columns(3)

        plastic = x.number_input(
            "ขยะพลาสติก (kg)",
            min_value=0.0,
            step=0.1
        )

        bottle = y.number_input(
            "ขวดน้ำพลาสติก (kg)",
            min_value=0.0,
            step=0.1
        )

        paper = z.number_input(
            "ขยะกระดาษ (kg)",
            min_value=0.0,
            step=0.1
        )

        save = st.form_submit_button(
            "บันทึกข้อมูล",
            use_container_width=True
        )

    if save:

        row = pd.DataFrame([{
            "ครั้งที่": int(round_no),
            "วันที่": str(date),
            "จุดทิ้งขยะ": point,
            "plastic": plastic,
            "bottle": bottle,
            "paper": paper
        }])

        st.session_state.records = pd.concat(
            [df, row],
            ignore_index=True
        )

        st.success("บันทึกข้อมูลเรียบร้อยแล้ว")
        st.rerun()


# ==============================
# IMPORT DATA
# ==============================

elif page == "นำเข้าข้อมูล":

    st.subheader("📂 นำเข้าข้อมูลจากไฟล์")

    st.write(
        "เลือกไฟล์ข้อมูลจากโทรศัพท์หรือคอมพิวเตอร์"
    )

    st.info(
        "รองรับ CSV (.csv), Excel (.xlsx) และ PDF (.pdf)"
    )

    st.caption(
        "ข้อมูลปริมาณขยะในไฟล์ต้องใช้หน่วยกิโลกรัม (kg)"
    )

    st.write(
        "คอลัมน์ที่ต้องมี: ครั้งที่, วันที่, "
        "จุดทิ้งขยะ, plastic, bottle, paper"
    )

    uploaded_file = st.file_uploader(
        "เลือกไฟล์ข้อมูล",
        type=["csv", "xlsx", "pdf"],
        help="เลือกไฟล์ CSV, Excel หรือ PDF ที่มีตารางข้อมูล"
    )

    if uploaded_file is not None:

        try:

            filename = uploaded_file.name.lower()

            if filename.endswith(".csv"):

                try:
                    raw_data = pd.read_csv(
                        uploaded_file,
                        encoding="utf-8-sig"
                    )

                except UnicodeDecodeError:

                    uploaded_file.seek(0)

                    raw_data = pd.read_csv(
                        uploaded_file,
                        encoding="cp874"
                    )

            elif filename.endswith(".xlsx"):

                raw_data = pd.read_excel(
                    uploaded_file,
                    engine="openpyxl"
                )

            elif filename.endswith(".pdf"):

                raw_data = read_pdf(uploaded_file)

            imported = prepare_data(raw_data)

            if imported.empty:

                st.error(
                    "ไม่พบข้อมูลที่ถูกต้องในไฟล์"
                )

            else:

                st.success(
                    f"อ่านไฟล์สำเร็จ พบข้อมูล {len(imported)} รายการ"
                )

                st.subheader("ตัวอย่างข้อมูลก่อนนำเข้า")

                st.dataframe(
                    imported,
                    use_container_width=True
                )

                st.caption(
                    "โปรดตรวจสอบว่าปริมาณทั้งหมดเป็นหน่วย kg "
                    "ก่อนยืนยันนำเข้า"
                )

                if st.button(
                    "ยืนยันนำเข้าข้อมูล",
                    use_container_width=True
                ):

                    st.session_state.records = pd.concat(
                        [
                            st.session_state.records,
                            imported
                        ],
                        ignore_index=True
                    )

                    st.success(
                        f"นำเข้าข้อมูล {len(imported)} รายการสำเร็จ"
                    )

                    st.rerun()

        except Exception as e:

            st.error(f"ไม่สามารถอ่านไฟล์ได้: {e}")

            st.warning(
                "ตรวจสอบชื่อคอลัมน์และรูปแบบไฟล์อีกครั้ง "
                "PDF ต้องมีตารางข้อความที่ระบบสามารถอ่านได้"
            )

    st.divider()

    st.subheader("💾 ดาวน์โหลดข้อมูลสำรอง")

    if not st.session_state.records.empty:

        backup_csv = st.session_state.records.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "ดาวน์โหลดข้อมูลสำรอง CSV",
            backup_csv,
            "waste_data_backup.csv",
            "text/csv",
            use_container_width=True
        )

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            st.session_state.records.to_excel(
                writer,
                index=False
            )

        st.download_button(
            "ดาวน์โหลดข้อมูลสำรอง Excel",
            excel_buffer.getvalue(),
            "waste_data_backup.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

    else:

        st.info("ยังไม่มีข้อมูลสำหรับดาวน์โหลด")


# ==============================
# ANALYSIS & PREDICTION
# ==============================

elif page == "วิเคราะห์และพยากรณ์":

    st.subheader("📈 วิเคราะห์และพยากรณ์ปริมาณขยะ")

    if df.empty:

        st.info("ยังไม่มีข้อมูลสำหรับการวิเคราะห์")

    else:

        kind = st.selectbox(
            "เลือกประเภทขยะ",
            list(TYPES.keys())
        )

        col = TYPES[kind]

        grouped = (
            df.groupby("ครั้งที่", as_index=False)[col]
            .mean()
            .sort_values("ครั้งที่")
        )

        if len(grouped) < 2:

            st.info(
                "ต้องมีข้อมูลอย่างน้อย 2 ครั้งที่แตกต่างกัน "
                "จึงจะสามารถวิเคราะห์แนวโน้มได้"
            )

        else:

            # LINEAR REGRESSION

            model = LinearRegression()

            model.fit(
                grouped[["ครั้งที่"]],
                grouped[col]
            )

            fitted = model.predict(
                grouped[["ครั้งที่"]]
            )

            # CREATE TRENDLINE WITHOUT PLOTLY OLS

            x_line = pd.DataFrame({
                "ครั้งที่": [
                    grouped["ครั้งที่"].min(),
                    grouped["ครั้งที่"].max()
                ]
            })

            y_line = model.predict(x_line)

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=grouped["ครั้งที่"],
                    y=grouped[col],
                    mode="markers",
                    name="ข้อมูลจริง",
                    marker=dict(size=10)
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=x_line["ครั้งที่"],
                    y=y_line,
                    mode="lines",
                    name="เส้นแนวโน้ม"
                )
            )

            fig.update_layout(
                title=f"แนวโน้ม{kind}",
                xaxis_title="ครั้งที่",
                yaxis_title="ปริมาณขยะ (kg)",
                template="plotly_white",
                legend_title="ข้อมูล"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # PREDICTION

            next_round = int(
                grouped["ครั้งที่"].max()
            ) + 1

            pred = float(
                model.predict(
                    pd.DataFrame({
                        "ครั้งที่": [next_round]
                    })
                )[0]
            )

            pred = max(0, pred)

            # MODEL METRICS

            r2 = r2_score(
                grouped[col],
                fitted
            )

            mae = mean_absolute_error(
                grouped[col],
                fitted
            )

            a, b, c = st.columns(3)

            a.metric(
                f"พยากรณ์ครั้งที่ {next_round}",
                f"{pred:.2f} kg"
            )

            b.metric(
                "R²",
                f"{r2:.3f}"
            )

            c.metric(
                "MAE",
                f"{mae:.3f} kg"
            )

            st.subheader("ข้อมูลที่ใช้วิเคราะห์")

            display_data = grouped.rename(
                columns={col: "ปริมาณ (kg)"}
            )

            st.dataframe(
                display_data,
                use_container_width=True
            )

            st.warning(
                "ผลพยากรณ์เป็นค่าประมาณจากแบบจำลอง "
                "Linear Regression โดย MAE ที่แสดงเป็นค่าคลาดเคลื่อน "
                "จากข้อมูลที่ใช้ฝึกแบบจำลอง ไม่ใช่ผลทดสอบกับข้อมูลใหม่"
            )


# ==============================
# RECOMMENDATIONS
# ==============================

else:

    st.subheader("🌱 คำแนะนำการจัดการขยะ")

    st.markdown("""
    **ขยะพลาสติก**

    ลดพลาสติกใช้ครั้งเดียว ใช้ภาชนะซ้ำ
    และแยกพลาสติกสะอาดเพื่อรีไซเคิล

    **ขวดน้ำพลาสติก**

    พกขวดน้ำส่วนตัว เทน้ำออกก่อนแยก
    และรวบรวมส่งรีไซเคิล

    **ขยะกระดาษ**

    ใช้กระดาษสองหน้า แยกกระดาษแห้งสะอาด
    และนำกลับมาใช้ใหม่

    **หลัก 3Rs**

    - Reduce (ลดการใช้)
    - Reuse (ใช้ซ้ำ)
    - Recycle (นำกลับมาใช้ใหม่)
    """)


# ==============================
# SIDEBAR FOOTER
# ==============================

st.sidebar.divider()

st.sidebar.caption(
    "รุ่นต้นแบบสำหรับโครงงานโรงเรียน"
)

st.sidebar.caption(
    "Waste Predictive Model ♻️"
)
