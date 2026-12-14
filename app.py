import io
import zipfile
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Jejak Belanja",
    page_icon="●",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM CSS — MODERN MAROON WEB UI WITH SMOOTH ANIMATIONS
# ==============================================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --maroon-950: #360619;
    --maroon-900: #580D2B;
    --maroon-800: #7B143C;
    --maroon-700: #9E1B4E;
    --maroon-100: #FCE8F0;
    --maroon-50:  #FDF4F7;
    --rose:       #E11D48;
    --amber:      #F59E0B;
    --teal:       #0D9488;
    --violet:     #7C3AED;
    --bg-main:    #FCF7F9;
    --ink:        #1F1117;
    --muted:      #6F5661;
    --line:       rgba(123, 20, 60, 0.12);
}

/* KEYFRAME ANIMATIONS */
@keyframes fadeSlideUp {
    0% {
        opacity: 0;
        transform: translateY(14px);
    }
    100% {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes ambientGradient {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes pulseRing {
    0% {
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55);
    }
    70% {
        box-shadow: 0 0 0 7px rgba(16, 185, 129, 0);
    }
    100% {
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0);
    }
}

@keyframes expandWidth {
    from { width: 0%; }
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--ink);
}

.stApp {
    background:
        radial-gradient(circle at 6% 4%, rgba(158, 27, 78, 0.06), transparent 34%),
        radial-gradient(circle at 94% 10%, rgba(245, 158, 11, 0.05), transparent 30%),
        radial-gradient(circle at 88% 90%, rgba(13, 148, 136, 0.05), transparent 34%),
        var(--bg-main);
}

.block-container {
    max-width: 1400px;
    padding: 1.3rem 2.3rem 3rem;
}

h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: -0.03em;
    color: var(--ink);
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #FDF4F7 100%);
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--maroon-800);
    margin-bottom: 6px;
}

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: #FFFFFF;
    border: 1px solid rgba(123, 20, 60, 0.10);
    border-radius: 12px;
    padding: 10px 15px;
    transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
    box-shadow: 0 2px 6px rgba(54, 6, 25, 0.03);
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    border-color: var(--maroon-700);
    background: var(--maroon-50);
    transform: translateX(4px);
}

[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(135deg, #580D2B 0%, #9E1B4E 100%) !important;
    border-color: transparent !important;
    box-shadow: 0 8px 18px rgba(88, 13, 43, 0.25);
    transform: translateX(3px);
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* BRAND MARK IN SIDEBAR */
.sb-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 2px;
}
.sb-mark {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: linear-gradient(135deg, #580D2B, #9E1B4E, #E11D48);
    color: #FFFFFF;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1rem;
    letter-spacing: -0.04em;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 8px 18px rgba(123, 20, 60, 0.26);
    flex-shrink: 0;
}
.sb-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1.2rem;
    color: var(--maroon-900);
    line-height: 1.1;
}
.sb-sub {
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 2px;
}

/* CLEAN IDENTITY CARD IN SIDEBAR (MINIMALIST, NO DEVELOPER TITLE) */
.user-card {
    background: linear-gradient(135deg, #470921 0%, #7B143C 55%, #A31D52 100%);
    background-size: 200% 200%;
    animation: ambientGradient 9s ease infinite;
    border-radius: 16px;
    padding: 14px 16px;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    gap: 12px;
    box-shadow: 0 10px 24px rgba(71, 9, 33, 0.20);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.user-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 28px rgba(71, 9, 33, 0.28);
}
.user-initials {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #F59E0B, #F43F5E);
    color: #FFFFFF;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 0.9rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.user-fullname {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
    color: #FFFFFF;
    line-height: 1.25;
}
.user-tag {
    font-size: 0.72rem;
    color: rgba(255, 238, 244, 0.82);
    margin-top: 2px;
}

/* TOP NAVBAR STRIP */
.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 10px 18px;
    margin-bottom: 18px;
    box-shadow: 0 4px 14px rgba(88, 13, 43, 0.04);
    animation: fadeSlideUp 0.45s ease both;
}
.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--ink);
}
.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    animation: pulseRing 2s infinite;
}
.name-badge {
    background: var(--maroon-100);
    color: var(--maroon-900);
    border-radius: 999px;
    padding: 4px 13px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 0.76rem;
}

/* HERO BANNER */
.hero-box {
    background: linear-gradient(125deg, #360619 0%, #6B1134 45%, #9E1B4E 80%, #C8235A 100%);
    background-size: 200% 200%;
    animation: ambientGradient 12s ease infinite, fadeSlideUp 0.55s ease both;
    border-radius: 22px;
    padding: 30px 34px;
    color: #FFFFFF;
    position: relative;
    overflow: hidden;
    box-shadow: 0 18px 38px rgba(54, 6, 25, 0.22);
    margin-bottom: 20px;
}
.hero-box::before {
    content: "";
    position: absolute;
    width: 300px;
    height: 300px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(245, 158, 11, 0.26), transparent 68%);
    right: -50px;
    top: -80px;
}
.hero-grid {
    display: grid;
    grid-template-columns: 1.5fr 0.8fr;
    gap: 22px;
    align-items: center;
    position: relative;
    z-index: 2;
}
.hero-kicker {
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 999px;
    padding: 5px 13px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #FDE68A;
    margin-bottom: 12px;
}
.hero-h1 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    line-height: 1.14 !important;
    color: #FFFFFF !important;
    margin: 0 0 10px 0 !important;
}
.hero-p {
    font-size: 0.94rem;
    line-height: 1.6;
    color: rgba(255, 242, 246, 0.9);
    max-width: 600px;
    margin: 0;
}
.hero-stat-card {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.24);
    backdrop-filter: blur(10px);
    border-radius: 18px;
    padding: 20px 22px;
    transition: transform 0.25s ease;
}
.hero-stat-card:hover {
    transform: translateY(-3px);
}
.hero-stat-lbl {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #FDE68A;
}
.hero-stat-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.05;
    margin: 6px 0;
}
.hero-stat-note {
    font-size: 0.79rem;
    color: rgba(255, 240, 245, 0.86);
}

/* KPI CARDS WITH HOVER ANIMATION */
.kpi-box {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 6px 20px rgba(88, 13, 43, 0.04);
    position: relative;
    overflow: hidden;
    animation: fadeSlideUp 0.6s ease both;
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease, border-color 0.25s ease;
}
.kpi-box:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 28px rgba(88, 13, 43, 0.10);
    border-color: rgba(158, 27, 78, 0.32);
}
.kpi-accent {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
}
.kpi-lbl {
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
}
.kpi-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    color: var(--ink);
    margin: 6px 0 3px;
    line-height: 1.1;
}
.kpi-sub {
    font-size: 0.76rem;
    color: var(--muted);
}

/* SECTION HEADER */
.sec-bar {
    margin: 24px 0 14px;
    padding-bottom: 9px;
    border-bottom: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
}
.sec-sub {
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--maroon-700);
}
.sec-h2 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.28rem;
    font-weight: 800;
    color: var(--ink);
    margin: 2px 0 0;
}

/* CARD CONTAINER */
.clean-card {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: 0 6px 20px rgba(88, 13, 43, 0.04);
    animation: fadeSlideUp 0.65s ease both;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.clean-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(88, 13, 43, 0.08);
}

/* ANIMATED PROGRESS BARS FOR TOP FEATURES */
.bar-row {
    margin-bottom: 14px;
}
.bar-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 5px;
}
.bar-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--ink);
}
.bar-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.8rem;
    font-weight: 800;
    color: var(--maroon-800);
    background: var(--maroon-50);
    padding: 2px 8px;
    border-radius: 7px;
}
.bar-bg {
    width: 100%;
    height: 9px;
    background: #F4E7EC;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
    animation: expandWidth 1.1s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* BUTTONS & FORMS */
div.stButton > button {
    background: #FFFFFF;
    color: var(--maroon-900);
    border: 1px solid rgba(123, 20, 60, 0.22);
    border-radius: 11px;
    padding: 0.6rem 1rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    transition: all 0.22s ease;
}
div.stButton > button:hover {
    background: linear-gradient(135deg, #580D2B 0%, #9E1B4E 100%);
    color: #FFFFFF;
    border-color: transparent;
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(88, 13, 43, 0.22);
}

[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 22px 24px;
    box-shadow: 0 8px 24px rgba(88, 13, 43, 0.04);
}

[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #580D2B 0%, #9E1B4E 55%, #E11D48 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 13px !important;
    padding: 0.78rem 1.4rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 800 !important;
    font-size: 0.94rem !important;
    box-shadow: 0 10px 22px rgba(123, 20, 60, 0.26) !important;
    transition: transform 0.22s ease, box-shadow 0.22s ease !important;
}
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 14px 28px rgba(123, 20, 60, 0.34) !important;
}

/* RESULT BANNERS */
.res-positive {
    background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
    border: 1px solid #6EE7B7;
    border-left: 6px solid #0D9488;
    border-radius: 16px;
    padding: 18px 20px;
    animation: fadeSlideUp 0.45s ease both;
}
.res-neutral {
    background: linear-gradient(135deg, #FFF7ED 0%, #FFEDD5 100%);
    border: 1px solid #FDBA74;
    border-left: 6px solid #F59E0B;
    border-radius: 16px;
    padding: 18px 20px;
    animation: fadeSlideUp 0.45s ease both;
}

/* FOOTER */
.app-footer {
    margin-top: 40px;
    padding: 16px 20px;
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.77rem;
    color: var(--muted);
}

footer { visibility: hidden; }

@media (max-width: 960px) {
    .hero-grid { grid-template-columns: 1fr; }
    .block-container { padding: 1rem; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==============================================================================
# DATASET & MODEL PIPELINE
# ==============================================================================
DATA_URLS = [
    "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv",
]

FEATURE_NAMES_ID = {
    "PageValues": "Nilai Halaman Transaksi",
    "ExitRates": "Rasio Keluar Halaman",
    "ProductRelated": "Halaman Produk Dibuka",
    "ProductRelated_Duration": "Durasi Melihat Produk",
    "TotalPagesVisited": "Total Halaman Dikunjungi",
    "TotalDuration": "Total Waktu Kunjungan",
    "BounceRates": "Rasio Langsung Keluar",
    "Administrative": "Halaman Akun & Layanan",
    "Administrative_Duration": "Durasi Halaman Akun",
    "Month": "Bulan Kunjungan",
    "TrafficType": "Sumber Trafik",
    "VisitorType": "Kategori Pengunjung",
    "Region": "Wilayah Pengunjung",
    "OperatingSystems": "Sistem Operasi",
    "Browser": "Peramban Web",
    "Informational": "Halaman Informasi",
    "Informational_Duration": "Durasi Halaman Info",
    "SpecialDay": "Kedekatan Hari Spesial",
    "Weekend": "Kunjungan Akhir Pekan",
}

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_MAP = {
    "Jan": "Jan", "Feb": "Feb", "Mar": "Mar", "Apr": "Apr",
    "May": "Mei", "June": "Jun", "Jul": "Jul", "Aug": "Agu",
    "Sep": "Sep", "Oct": "Okt", "Nov": "Nov", "Dec": "Des",
}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = None
    last_err = None
    for url in DATA_URLS:
        try:
            resp = requests.get(url, timeout=45)
            resp.raise_for_status()
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
                    if not csvs:
                        raise ValueError("Berkas CSV tidak ditemukan.")
                    with z.open(csvs[0]) as f:
                        df = pd.read_csv(f)
            else:
                df = pd.read_csv(io.BytesIO(resp.content))
            if df is not None and not df.empty:
                break
        except Exception as exc:
            last_err = exc
    if df is None or df.empty:
        raise RuntimeError(f"Gagal memuat dataset: {last_err}")

    df = df.drop_duplicates().reset_index(drop=True)
    df["Revenue"] = df["Revenue"].astype(bool)
    df["TotalPagesVisited"] = (
        df["Administrative"] + df["Informational"] + df["ProductRelated"]
    )
    df["TotalDuration"] = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )
    return df


@st.cache_resource(show_spinner="Menyiapkan data dan melatih model...")
def train_models():
    df = load_data()
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"].astype(int)

    cat_cols = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf_std = Pipeline(
        [
            ("prep", preprocessor),
            ("model", RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)),
        ]
    )
    rf_smote = Pipeline(
        [
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)),
        ]
    )

    rf_std.fit(X_train, y_train)
    rf_smote.fit(X_train, y_train)

    models = {"Dengan SMOTE": rf_smote, "Standar": rf_std}
    eval_data = {}

    for name, mdl in models.items():
        probs = mdl.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        eval_data[name] = {
            "akurasi": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "cm": confusion_matrix(y_test, preds),
            "probs": probs,
        }

    ohe = rf_smote.named_steps["prep"].named_transformers_["cat"]
    cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
    all_names = cat_feature_names + num_cols
    raw_imp = rf_smote.named_steps["model"].feature_importances_

    grouped_imp = {col: 0.0 for col in X.columns}
    for feat_name, imp in zip(all_names, raw_imp):
        matched = False
        for c in cat_cols:
            if feat_name.startswith(f"{c}_"):
                grouped_imp[c] += float(imp)
                matched = True
                break
        if not matched and feat_name in grouped_imp:
            grouped_imp[feat_name] += float(imp)

    fi_df = (
        pd.DataFrame([{"Fitur": k, "Skor": v} for k, v in grouped_imp.items()])
        .sort_values("Skor", ascending=False)
        .reset_index(drop=True)
    )

    return df, models, eval_data, fi_df, y_test.values


# ==============================================================================
# UI HELPERS
# ==============================================================================
def kpi_card(label: str, value: str, sub: str, accent: str):
    st.markdown(
        f'<div class="kpi-box">'
        f'<div class="kpi-accent" style="background:{accent};"></div>'
        f'<div class="kpi-lbl">{label}</div>'
        f'<div class="kpi-num">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_title(kicker: str, title: str):
    st.markdown(
        f'<div class="sec-bar">'
        f'<div><div class="sec-sub">{kicker}</div><div class="sec-h2">{title}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# SIDEBAR — RINGKAS & BERSIH (HANYA MENU INTI + NAMA ZIKA)
# ==============================================================================
with st.sidebar:
    st.markdown(
        '<div class="sb-brand">'
        '<div class="sb-mark">JB</div>'
        '<div><div class="sb-title">Jejak Belanja</div>'
        '<div class="sb-sub">Analisis Niat Beli Pengunjung</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Menu Utama",
        ["Beranda", "Prediksi", "Evaluasi Model"],
    )
    st.markdown("---")
    st.markdown(
        '<div class="user-card">'
        '<div class="user-initials">ZD</div>'
        '<div>'
        '<div class="user-fullname">Zika Dwi Alya Putri</div>'
        '<div class="user-tag">Jejak Belanja · 2026</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

# ==============================================================================
# LOAD DATA & MODELS
# ==============================================================================
try:
    df, models, eval_data, fi_df, y_test = train_models()
except Exception as err:
    st.error("Gagal memuat dataset atau melatih model. Periksa koneksi internet Anda.")
    st.code(str(err))
    st.stop()

total_sessions = len(df)
buyers_count = int(df["Revenue"].sum())
conv_rate = buyers_count / total_sessions
main_res = eval_data["Dengan SMOTE"]

# TOPBAR
st.markdown(
    f'<div class="topbar">'
    f'<div class="live-pill"><span class="live-dot"></span>Sistem Aktif · {total_sessions:,} Sesi Kunjungan</div>'
    f'<div class="name-badge">Zika Dwi Alya Putri</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ==============================================================================
# HALAMAN 1: BERANDA (RINGKASAN & ANALITIK INTERAKTIF)
# ==============================================================================
if page == "Beranda":
    st.markdown(
        f'<div class="hero-box">'
        f'<div class="hero-grid">'
        f'<div>'
        f'<div class="hero-kicker">Analisis Perilaku Belanja Daring</div>'
        f'<h1 class="hero-h1">Kenali Pengunjung yang Siap Melakukan Pembelian.</h1>'
        f'<p class="hero-p">Pantau pola penjelajahan pengunjung toko daring, temukan faktor utama pendorong transaksi, dan perkirakan peluang pembelian secara langsung.</p>'
        f'</div>'
        f'<div class="hero-stat-card">'
        f'<div class="hero-stat-lbl">Tingkat Konversi</div>'
        f'<div class="hero-stat-num">{conv_rate:.1%}</div>'
        f'<div class="hero-stat-note">{buyers_count:,} dari {total_sessions:,} sesi unik berakhir dengan transaksi.</div>'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Sesi Unik", f"{total_sessions:,}", "Data bersih tanpa duplikasi", "#7B143C")
    with c2:
        kpi_card("Sesi Membeli", f"{buyers_count:,}", f"{conv_rate:.1%} dari total kunjungan", "#0D9488")
    with c3:
        kpi_card("Deteksi Pembeli", f"{main_res['recall']:.1%}", "Recall Random Forest + SMOTE", "#F59E0B")
    with c4:
        kpi_card("Skor F1 Model", f"{main_res['f1']:.1%}", f"Akurasi uji {main_res['akurasi']:.1%}", "#E11D48")

    section_title("01 · TREN & FAKTOR UTAMA", "Aktivitas Kunjungan Bulanan & Sinyal Pembelian")

    left_col, right_col = st.columns([1.35, 1])

    with left_col:
        view_mode = st.radio(
            "Tampilan Grafik Bulanan",
            ["Perbandingan Sesi", "Persentase Konversi (%)"],
            horizontal=True,
        )

        monthly = (
            df.groupby(["Month", "Revenue"])
            .size()
            .unstack(fill_value=0)
            .reindex([m for m in MONTH_ORDER if m in df["Month"].unique()])
        )
        m_df = pd.DataFrame(
            {
                "Bulan": [MONTH_MAP.get(m, m) for m in monthly.index],
                "Tidak Membeli": monthly.get(False, 0).values,
                "Membeli": monthly.get(True, 0).values,
            }
        )
        m_df["Konversi"] = (
            m_df["Membeli"] / (m_df["Membeli"] + m_df["Tidak Membeli"]) * 100
        ).round(1)

        if view_mode == "Perbandingan Sesi":
            fig_m = go.Figure()
            fig_m.add_trace(
                go.Bar(
                    x=m_df["Bulan"],
                    y=m_df["Tidak Membeli"],
                    name="Tidak Membeli",
                    marker_color="#F3B8CA",
                )
            )
            fig_m.add_trace(
                go.Bar(
                    x=m_df["Bulan"],
                    y=m_df["Membeli"],
                    name="Membeli",
                    marker_color="#7B143C",
                )
            )
            fig_m.update_layout(
                barmode="group",
                height=340,
                margin=dict(l=10, r=10, t=24, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(showgrid=False, title=""),
                yaxis=dict(gridcolor="rgba(123,20,60,0.08)", title="Jumlah Sesi"),
                transition=dict(duration=500),
            )
        else:
            fig_m = go.Figure(
                go.Scatter(
                    x=m_df["Bulan"],
                    y=m_df["Konversi"],
                    mode="lines+markers+text",
                    text=m_df["Konversi"].map(lambda v: f"{v}%"),
                    textposition="top center",
                    line=dict(color="#9E1B4E", width=3.5),
                    marker=dict(size=10, color="#F59E0B", line=dict(width=2, color="#580D2B")),
                    fill="tozeroy",
                    fillcolor="rgba(158, 27, 78, 0.10)",
                )
            )
            fig_m.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=28, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(showgrid=False, title=""),
                yaxis=dict(
                    gridcolor="rgba(123,20,60,0.08)",
                    title="Konversi (%)",
                    range=[0, max(m_df["Konversi"]) * 1.25],
                ),
                transition=dict(duration=500),
            )

        st.plotly_chart(fig_m, use_container_width=True)

    with right_col:
        top5 = fi_df.head(5).copy()
        max_s = top5["Skor"].max() if not top5.empty else 1.0
        palette = ["#7B143C", "#E11D48", "#F59E0B", "#0D9488", "#7C3AED"]

        bars_html = [
            '<div class="clean-card" style="height:385px;display:flex;flex-direction:column;justify-content:space-between;">'
            '<div>'
            '<div style="font-family:Plus Jakarta Sans,sans-serif;font-weight:800;font-size:1.05rem;margin-bottom:4px;">Faktor Paling Berpengaruh</div>'
            '<div style="font-size:0.78rem;color:#6F5661;margin-bottom:16px;">Bobot pengaruh fitur terhadap prediksi pembelian</div>'
        ]
        for idx, row in top5.iterrows():
            fname = row["Fitur"]
            label_id = FEATURE_NAMES_ID.get(fname, fname)
            pct = min(100, int((row["Skor"] / max_s) * 100))
            clr = palette[idx % len(palette)]
            bars_html.append(
                f'<div class="bar-row">'
                f'<div class="bar-top"><span class="bar-title">{label_id}</span><span class="bar-val">{row["Skor"]:.1%}</span></div>'
                f'<div class="bar-bg"><div class="bar-fill" style="width:{pct}%;background:{clr};"></div></div>'
                f'</div>'
            )
        bars_html.append("</div></div>")
        st.markdown("".join(bars_html), unsafe_allow_html=True)

    section_title("02 · SEGMEN PENGUNJUNG", "Perbandingan Perilaku Membeli Berdasarkan Kategori")
    s1, s2 = st.columns([1, 1.35])

    with s1:
        vis_map = {
            "Returning_Visitor": "Pelanggan Kembali",
            "New_Visitor": "Pengunjung Baru",
            "Other": "Lainnya",
        }
        v_df = (
            df["VisitorType"]
            .map(lambda x: vis_map.get(x, x))
            .value_counts()
            .reset_index()
        )
        v_df.columns = ["Kategori", "Sesi"]
        fig_pie = px.pie(
            v_df,
            names="Kategori",
            values="Sesi",
            hole=0.62,
            color="Kategori",
            color_discrete_map={
                "Pelanggan Kembali": "#7B143C",
                "Pengunjung Baru": "#F59E0B",
                "Lainnya": "#0D9488",
            },
        )
        fig_pie.update_traces(textinfo="percent", textposition="inside")
        fig_pie.update_layout(
            height=290,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with s2:
        summary_tbl = pd.DataFrame(
            [
                {
                    "Model": "Random Forest + SMOTE",
                    "Akurasi": f"{eval_data['Dengan SMOTE']['akurasi']:.2%}",
                    "Precision": f"{eval_data['Dengan SMOTE']['precision']:.2%}",
                    "Recall": f"{eval_data['Dengan SMOTE']['recall']:.2%}",
                    "F1-Score": f"{eval_data['Dengan SMOTE']['f1']:.2%}",
                },
                {
                    "Model": "Random Forest Standar",
                    "Akurasi": f"{eval_data['Standar']['akurasi']:.2%}",
                    "Precision": f"{eval_data['Standar']['precision']:.2%}",
                    "Recall": f"{eval_data['Standar']['recall']:.2%}",
                    "F1-Score": f"{eval_data['Standar']['f1']:.2%}",
                },
            ]
        )
        st.markdown(
            '<div class="clean-card" style="margin-bottom:12px;">'
            '<div style="font-family:Plus Jakarta Sans,sans-serif;font-weight:800;font-size:1rem;color:#580D2B;margin-bottom:4px;">Ringkasan Performa Model</div>'
            '<div style="font-size:0.83rem;color:#6F5661;line-height:1.5;">Penyeimbangan data latih dengan <b>SMOTE</b> meningkatkan kemampuan deteksi pengunjung yang benar-benar akan membeli dibanding model standar.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(summary_tbl, use_container_width=True, hide_index=True)

# ==============================================================================
# HALAMAN 2: PREDIKSI INTERAKTIF
# ==============================================================================
elif page == "Prediksi":
    st.markdown(
        '<div class="hero-box" style="padding:24px 30px;">'
        '<div class="hero-kicker">Simulasi Interaktif</div>'
        '<h1 class="hero-h1" style="font-size:1.85rem !important;">Prediksi Peluang Pembelian Pengunjung</h1>'
        '<p class="hero-p">Pilih skenario cepat di bawah atau sesuaikan aktivitas kunjungan untuk melihat perkiraan peluang pembelian secara langsung.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if "sim_preset" not in st.session_state:
        st.session_state.sim_preset = {
            "adm": 2, "inf": 1, "prod": 18,
            "adt": 45.0, "it": 15.0, "pt": 520.0,
            "bounce": 0.01, "exitv": 0.03, "pv": 28.0,
            "month": "Nov", "special": 0.0, "weekend": "Hari kerja",
            "visitor": "Returning_Visitor", "osid": 2, "browser": 2,
            "region": 1, "traffic": 2,
        }

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Skenario: Siap Checkout", use_container_width=True):
            st.session_state.sim_preset = {
                "adm": 3, "inf": 1, "prod": 28,
                "adt": 75.0, "it": 25.0, "pt": 980.0,
                "bounce": 0.005, "exitv": 0.018, "pv": 42.0,
                "month": "Nov", "special": 0.0, "weekend": "Hari kerja",
                "visitor": "Returning_Visitor", "osid": 2, "browser": 2,
                "region": 1, "traffic": 2,
            }
    with b2:
        if st.button("Skenario: Sekadar Lihat-Lihat", use_container_width=True):
            st.session_state.sim_preset = {
                "adm": 0, "inf": 0, "prod": 5,
                "adt": 0.0, "it": 0.0, "pt": 85.0,
                "bounce": 0.08, "exitv": 0.14, "pv": 0.0,
                "month": "May", "special": 0.0, "weekend": "Akhir pekan",
                "visitor": "Returning_Visitor", "osid": 3, "browser": 2,
                "region": 3, "traffic": 3,
            }
    with b3:
        if st.button("Skenario: Pengunjung Baru", use_container_width=True):
            st.session_state.sim_preset = {
                "adm": 1, "inf": 0, "prod": 14,
                "adt": 20.0, "it": 0.0, "pt": 410.0,
                "bounce": 0.01, "exitv": 0.03, "pv": 18.0,
                "month": "Dec", "special": 0.4, "weekend": "Akhir pekan",
                "visitor": "New_Visitor", "osid": 2, "browser": 1,
                "region": 1, "traffic": 1,
            }

    pr = st.session_state.sim_preset
    months_list = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    visitor_opts = ["Returning_Visitor", "New_Visitor", "Other"]
    special_opts = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    with st.form("form_prediksi_utama"):
        col_a, col_b = st.columns(2)
        with col_a:
            prod = st.slider("Jumlah halaman produk dibuka", 0, 150, int(pr["prod"]))
            pt = st.number_input("Durasi melihat produk (detik)", 0.0, 100000.0, float(pr["pt"]))
            pv = st.number_input(
                "Nilai halaman transaksi (PageValues)",
                0.0, 5000.0, float(pr["pv"]), step=1.0,
            )
            bounce = st.slider("Rasio langsung keluar (Bounce Rate)", 0.0, 1.0, float(pr["bounce"]), 0.005)
            exitv = st.slider("Rasio keluar halaman (Exit Rate)", 0.0, 1.0, float(pr["exitv"]), 0.005)

        with col_b:
            visitor = st.selectbox(
                "Kategori pengunjung",
                visitor_opts,
                index=visitor_opts.index(pr["visitor"]) if pr["visitor"] in visitor_opts else 0,
                format_func=lambda x: {
                    "Returning_Visitor": "Pelanggan Kembali",
                    "New_Visitor": "Pengunjung Baru",
                    "Other": "Lainnya",
                }[x],
            )
            month = st.selectbox(
                "Bulan kunjungan",
                months_list,
                index=months_list.index(pr["month"]) if pr["month"] in months_list else 10,
                format_func=lambda m: f"{MONTH_MAP.get(m, m)} ({m})",
            )
            weekend = st.selectbox(
                "Waktu kunjungan",
                ["Hari kerja", "Akhir pekan"],
                index=0 if pr["weekend"] == "Hari kerja" else 1,
            )
            model_choice = st.selectbox(
                "Model prediksi",
                ["Random Forest + SMOTE", "Random Forest Standar"],
            )

        with st.expander("Pengaturan Tambahan (Halaman Akun, Info & Perangkat)"):
            e1, e2, e3 = st.columns(3)
            with e1:
                adm = st.number_input("Halaman akun dibuka", 0, 100, int(pr["adm"]))
                adt = st.number_input("Durasi halaman akun (detik)", 0.0, 100000.0, float(pr["adt"]))
            with e2:
                inf = st.number_input("Halaman info dibuka", 0, 100, int(pr["inf"]))
                it = st.number_input("Durasi halaman info (detik)", 0.0, 100000.0, float(pr["it"]))
            with e3:
                special = st.selectbox(
                    "Kedekatan hari spesial",
                    special_opts,
                    index=special_opts.index(pr["special"]) if pr["special"] in special_opts else 0,
                )
                osid = st.selectbox("Sistem operasi", list(range(1, 9)), index=int(pr["osid"]) - 1)
                browser = st.selectbox("Peramban", list(range(1, 14)), index=int(pr["browser"]) - 1)
                region = st.selectbox("Wilayah", list(range(1, 10)), index=int(pr["region"]) - 1)
                traffic = st.selectbox("Sumber trafik", list(range(1, 21)), index=int(pr["traffic"]) - 1)

        submitted = st.form_submit_button("Hitung Peluang Pembelian", use_container_width=True)

    if submitted:
        row_df = pd.DataFrame(
            [
                {
                    "Administrative": adm,
                    "Administrative_Duration": adt,
                    "Informational": inf,
                    "Informational_Duration": it,
                    "ProductRelated": prod,
                    "ProductRelated_Duration": pt,
                    "BounceRates": bounce,
                    "ExitRates": exitv,
                    "PageValues": pv,
                    "SpecialDay": special,
                    "Month": month,
                    "OperatingSystems": osid,
                    "Browser": browser,
                    "Region": region,
                    "TrafficType": traffic,
                    "VisitorType": visitor,
                    "Weekend": weekend == "Akhir pekan",
                    "TotalPagesVisited": adm + inf + prod,
                    "TotalDuration": adt + it + pt,
                }
            ]
        )
        m_key = "Dengan SMOTE" if "SMOTE" in model_choice else "Standar"
        mdl = models[m_key]
        pred = int(mdl.predict(row_df)[0])
        prob = float(mdl.predict_proba(row_df)[0][1])

        section_title("HASIL PREDIKSI", "Skor Peluang & Kesimpulan")
        g_col, r_col = st.columns([1, 1.35])

        with g_col:
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    number={"suffix": "%", "font": {"size": 40, "family": "Plus Jakarta Sans", "color": "#580D2B"}},
                    title={"text": "Probabilitas Membeli", "font": {"size": 14, "family": "Plus Jakarta Sans"}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#7B143C"},
                        "bgcolor": "#FDF4F7",
                        "steps": [
                            {"range": [0, 40], "color": "#FEE2E2"},
                            {"range": [40, 70], "color": "#FEF3C7"},
                            {"range": [70, 100], "color": "#CCFBF1"},
                        ],
                        "threshold": {"line": {"color": "#0D9488", "width": 4}, "value": 50},
                    },
                )
            )
            fig_g.update_layout(height=270, margin=dict(l=16, r=16, t=38, b=8), paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_g, use_container_width=True)

        with r_col:
            if pred == 1:
                st.markdown(
                    f'<div class="res-positive">'
                    f'<div style="font-size:0.72rem;font-weight:800;letter-spacing:0.08em;color:#065F46;text-transform:uppercase;">Potensi Transaksi Tinggi</div>'
                    f'<h3 style="margin:6px 0 8px;color:#064E3B;">Pengunjung Berpotensi Melakukan Pembelian ({prob:.1%})</h3>'
                    f'<p style="margin:0;font-size:0.87rem;color:#065F46;line-height:1.55;">Interaksi pada halaman produk dan nilai transaksi menunjukkan kesiapan belanja yang kuat.</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="res-neutral">'
                    f'<div style="font-size:0.72rem;font-weight:800;letter-spacing:0.08em;color:#9A3412;text-transform:uppercase;">Tahap Eksplorasi</div>'
                    f'<h3 style="margin:6px 0 8px;color:#7C2D12;">Belum Menunjukkan Sinyal Pembelian Kuat ({prob:.1%})</h3>'
                    f'<p style="margin:0;font-size:0.87rem;color:#9A3412;line-height:1.55;">Pengunjung masih cenderung menelusuri katalog dan memerlukan dorongan promo atau rekomendasi produk.</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            tips = []
            if pv == 0:
                tips.append("Arahkan pengunjung ke halaman penawaran atau keranjang belanja untuk meningkatkan nilai sesi.")
            if bounce > 0.05:
                tips.append("Optimalkan tampilan halaman awal karena rasio langsung keluar tergolong tinggi.")
            if visitor == "New_Visitor":
                tips.append("Berikan insentif pengunjung baru untuk mendorong transaksi pertama.")
            if not tips:
                tips.append("Pertahankan kelancaran navigasi katalog dan proses checkout.")

            li_html = "".join([f"<li style='margin-bottom:4px;'>{t}</li>" for t in tips])
            st.markdown(
                f'<div class="clean-card" style="margin-top:12px;">'
                f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-weight:800;font-size:0.94rem;color:#580D2B;margin-bottom:6px;">Saran Tindakan</div>'
                f'<ul style="margin:0;padding-left:18px;font-size:0.84rem;color:#4B3640;line-height:1.5;">{li_html}</ul>'
                f'</div>',
                unsafe_allow_html=True,
            )

# ==============================================================================
# HALAMAN 3: EVALUASI MODEL (INTERAKTIF DENGAN THRESHOLD SLIDER)
# ==============================================================================
else:
    st.markdown(
        '<div class="hero-box" style="padding:24px 30px;">'
        '<div class="hero-kicker">Pengujian & Diagnostik</div>'
        '<h1 class="hero-h1" style="font-size:1.85rem !important;">Evaluasi Kinerja Model Prediksi</h1>'
        '<p class="hero-p">Uji sensitivitas model secara interaktif dengan memilih pendekatan algoritma dan mengatur ambang batas probabilitas.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2 = st.columns([1.2, 1])
    with ctrl1:
        selected_model_name = st.radio(
            "Pilih Model",
            ["Dengan SMOTE", "Standar"],
            horizontal=True,
            format_func=lambda x: "Random Forest + SMOTE" if x == "Dengan SMOTE" else "Random Forest Standar",
        )
    with ctrl2:
        threshold = st.slider(
            "Ambang Batas Probabilitas (Threshold)",
            min_value=0.25,
            max_value=0.75,
            value=0.50,
            step=0.05,
        )

    probs = eval_data[selected_model_name]["probs"]
    dyn_preds = (probs >= threshold).astype(int)

    acc_val = accuracy_score(y_test, dyn_preds)
    prec_val = precision_score(y_test, dyn_preds, zero_division=0)
    rec_val = recall_score(y_test, dyn_preds, zero_division=0)
    f1_val = f1_score(y_test, dyn_preds, zero_division=0)
    cm_val = confusion_matrix(y_test, dyn_preds)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Akurasi", f"{acc_val:.2%}", f"Threshold {threshold:.2f}", "#7B143C")
    with m2:
        kpi_card("Precision", f"{prec_val:.2%}", "Ketepatan tebakan membeli", "#7C3AED")
    with m3:
        kpi_card("Recall", f"{rec_val:.2%}", "Pembeli terdeteksi", "#0D9488")
    with m4:
        kpi_card("F1-Score", f"{f1_val:.2%}", "Keseimbangan skor", "#F59E0B")

    section_title("MATRIKS & FITUR", "Confusion Matrix & Peringkat Variabel")
    c_left, c_right = st.columns([1, 1.2])

    with c_left:
        fig_cm = px.imshow(
            cm_val,
            text_auto=True,
            x=["Prediksi: Tidak Beli", "Prediksi: Beli"],
            y=["Aktual: Tidak Beli", "Aktual: Beli"],
            color_continuous_scale=[[0.0, "#FDF4F7"], [0.5, "#C8235A"], [1.0, "#470921"]],
            labels={"color": "Jumlah"},
            title="Confusion Matrix Data Uji",
        )
        fig_cm.update_layout(height=370, paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_right:
        top8 = fi_df.head(8).copy()
        top8["Label"] = top8["Fitur"].map(lambda f: FEATURE_NAMES_ID.get(f, f))
        top8 = top8.iloc[::-1]
        fig_imp = px.bar(
            top8,
            x="Skor",
            y="Label",
            orientation="h",
            text=top8["Skor"].map(lambda v: f"{v:.1%}"),
            color="Skor",
            color_continuous_scale=["#F59E0B", "#E11D48", "#580D2B"],
            title="8 Variabel Paling Berpengaruh",
        )
        fig_imp.update_layout(
            height=370,
            showlegend=False,
            coloraxis_showscale=False,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Bobot Pengaruh", gridcolor="rgba(123,20,60,0.08)"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown(
    '<div class="app-footer">'
    '<span><b>Jejak Belanja</b> · Analisis Niat Beli Pengunjung</span>'
    '<span><b>Zika Dwi Alya Putri</b> · 2026</span>'
    '</div>',
    unsafe_allow_html=True,
)
