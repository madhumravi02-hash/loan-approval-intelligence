import sys
import os
import json
import requests
import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.database import get_all_predictions, initialize_database
initialize_database()


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Loan Approval Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv(
    "API_URL",
    "https://loan-approval-intelligence.onrender.com"
)
TIMEOUT = 30


# ============================================================
# PREMIUM DASHBOARD STYLING
# ============================================================
st.markdown(
    """
    <style>
    :root {
        --ink: #172b4d;
        --muted: #64748b;
        --blue: #2563eb;
        --teal: #0f766e;
        --surface: #ffffff;
        --canvas: #f3f6fb;
        --line: #e2e8f0;
    }

    .stApp {
        background: #f3f6fb;
        color: #172b4d;
    }

    [data-testid="stAppViewContainer"] {
        background: #f3f6fb;
    }

    [data-testid="stHeader"] {
        background: rgba(243, 246, 251, 0.92);
    }

    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    label,
    .stText,
    .stMetric label,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #172b4d !important;
    }

    h1, h2, h3, h4, h5 {
        color: #142b4a !important;
        letter-spacing: -0.025em;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #10243e;
        border-right: 1px solid #1d3858;
    }

    section[data-testid="stSidebar"] * {
        color: #e7eef8 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #b8c7da !important;
    }

    section[data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent;
        border-radius: 10px;
        padding: 8px 10px;
        margin: 3px 0;
    }

    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #1b3859;
    }

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #b8c7da !important;
    }

    /* Hero with an original inline vector illustration */
    .hero-wrap {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        min-height: 235px;
        padding: 34px 38px;
        margin-bottom: 26px;
        border-radius: 22px;
        color: #ffffff;
        background: linear-gradient(115deg, #102a43 0%, #174a76 55%, #2563eb 100%);
        box-shadow: 0 16px 38px rgba(24, 57, 99, 0.16);
    }

    .hero-copy {
        position: relative;
        z-index: 2;
        max-width: 650px;
    }

    .hero-kicker {
        display: inline-block;
        padding: 6px 11px;
        margin-bottom: 13px;
        border: 1px solid rgba(255,255,255,.28);
        border-radius: 30px;
        background: rgba(255,255,255,.10);
        color: #dbeafe !important;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .09em;
        text-transform: uppercase;
    }

    .hero-wrap h1 {
        margin: 0 0 10px 0;
        color: #ffffff !important;
        font-size: clamp(28px, 3.4vw, 42px);
        font-weight: 800;
        line-height: 1.12;
    }

    .hero-wrap p {
        margin: 0;
        max-width: 610px;
        color: #e4efff !important;
        font-size: 16px;
        line-height: 1.65;
    }

    .hero-art {
        width: 290px;
        min-width: 220px;
        max-width: 34%;
        height: auto;
        opacity: .98;
        z-index: 1;
    }

    /* Cards and section labels */
    .section-eyebrow {
        margin: 4px 0 6px 0;
        color: #2563eb !important;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }

    .section-heading {
        margin: 0 0 16px 0;
        color: #142b4a !important;
        font-size: 25px;
        font-weight: 800;
    }

    div[data-testid="stMetric"] {
        min-height: 128px;
        padding: 19px 20px;
        background: #ffffff;
        border: 1px solid #e3eaf3;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(25, 50, 80, .045);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-size: 13px;
        font-weight: 650;
    }

    div[data-testid="stMetricValue"] {
        color: #142b4a !important;
        font-size: 31px;
        font-weight: 800;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 12px;
        border-radius: 30px;
        background: #dcfce7;
        color: #166534 !important;
        font-size: 13px;
        font-weight: 750;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #16a34a;
        display: inline-block;
    }

    .info-panel {
        padding: 17px 19px;
        border: 1px solid #cfe0f5;
        border-radius: 14px;
        background: #eaf3ff;
        color: #183b63 !important;
        line-height: 1.6;
    }

    .warning-panel {
        padding: 16px 19px;
        border: 1px solid #f2d59a;
        border-radius: 14px;
        background: #fff7e6;
        color: #754c0e !important;
        line-height: 1.6;
    }

    .mini-card {
        height: 100%;
        padding: 18px;
        background: #ffffff;
        border: 1px solid #e3eaf3;
        border-radius: 15px;
    }

    .mini-card h4 {
        margin: 0 0 7px 0;
        color: #17365d !important;
        font-size: 16px;
    }

    .mini-card p {
        margin: 0;
        color: #64748b !important;
        font-size: 13px;
        line-height: 1.55;
    }

    /* Inputs and buttons */
    div[data-testid="stForm"] {
        padding: 22px;
        background: #ffffff;
        border: 1px solid #e3eaf3;
        border-radius: 17px;
    }

    .stButton button,
    .stDownloadButton button,
    [data-testid="stFormSubmitButton"] button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 42px;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {
        color: #172b4d !important;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #e3eaf3;
        border-radius: 13px;
        overflow: hidden;
    }

    hr {
        border-color: #dce5ef;
    }

    @media (max-width: 760px) {
        .hero-wrap {
            padding: 25px;
        }
        .hero-art {
            display: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

if "latest_payload" not in st.session_state:
    st.session_state.latest_payload = None


# ============================================================
# HELPERS
# ============================================================
def as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def api_health():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException:
        return False, {}


def get_database_history():
    try:
        response = requests.get(
            f"{API_URL}/predictions",
            timeout=15
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as exc:
        st.error(f"Could not read prediction history: {exc}")
        return []


def make_hero():
    # Inline SVG illustration: no external image or image download required.
    art = """
    <svg class="hero-art" viewBox="0 0 330 220" role="img"
         aria-label="Illustration of a loan analytics dashboard">
      <defs>
        <linearGradient id="cardGrad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#ffffff" stop-opacity=".98"/>
          <stop offset="100%" stop-color="#dbeafe" stop-opacity=".96"/>
        </linearGradient>
      </defs>
      <circle cx="260" cy="45" r="42" fill="#93c5fd" opacity=".22"/>
      <circle cx="55" cy="180" r="35" fill="#5eead4" opacity=".18"/>
      <rect x="36" y="27" width="254" height="164" rx="17"
            fill="url(#cardGrad)" opacity=".98"/>
      <rect x="54" y="45" width="104" height="9" rx="4.5" fill="#94a3b8"/>
      <rect x="54" y="65" width="64" height="23" rx="6" fill="#dbeafe"/>
      <rect x="126" y="65" width="64" height="23" rx="6" fill="#dcfce7"/>
      <rect x="198" y="65" width="72" height="23" rx="6" fill="#fef3c7"/>
      <rect x="54" y="105" width="216" height="66" rx="10" fill="#eff6ff"/>
      <path d="M68 153 L98 137 L126 145 L154 121 L183 131 L211 112 L253 122"
            fill="none" stroke="#2563eb" stroke-width="5"
            stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="211" cy="112" r="6" fill="#0f766e"/>
      <rect x="65" y="180" width="54" height="8" rx="4" fill="#bfdbfe"/>
      <rect x="127" y="180" width="84" height="8" rx="4" fill="#99f6e4"/>
    </svg>
    """
    st.markdown(
        f"""
        <div class="hero-wrap">
          <div class="hero-copy">
            <div class="hero-kicker">Machine learning • Analytics • Insights</div>
            <h1>Loan Approval Intelligence</h1>
            <p>
              Explore an end-to-end educational loan prediction workflow.
              Review applicant inputs, model estimates and saved application history
              from one dashboard.
            </p>
          </div>
          {art}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(result):
    prediction = str(result.get("prediction", ""))
    label = result.get("label", "Unknown")
    probability = min(
        1.0, max(0.0, as_float(result.get("approval_probability")))
    )
    threshold = as_float(result.get("threshold", 0.5))

    left, right = st.columns([1.25, 1])

    with left:
        if prediction == "Y":
            st.success(f"Model estimate: {label.title()}")
        else:
            st.warning(f"Model estimate: {label.title()}")

    with right:
        st.metric("Estimated approval probability", f"{probability * 100:.2f}%")

    st.progress(probability)
    st.caption(f"Model threshold: {threshold:.2f}")

    features = result.get("top_global_features") or []
    if features:
        st.markdown("#### Important model features")
        st.caption(
            "Global model associations only; these do not explain an individual prediction."
        )
        feature_rows = [
            {
                "Feature": item.get("feature", "Unknown"),
                "Importance (%)": round(
                    max(0.0, as_float(item.get("importance"))) * 100, 2
                ),
            }
            for item in features[:8]
        ]
        feature_df = pd.DataFrame(feature_rows)
        st.bar_chart(feature_df.set_index("Feature"))

    st.markdown(
        """
        <div class="warning-panel">
          Educational estimate only. This is not a credit decision or guarantee.
          Do not use this demonstration to approve or reject real credit applications.
        </div>
        """,
        unsafe_allow_html=True,
    )


def history_dataframe(records):
    rows = []
    for record in records:
        applicant = json.loads(record.get("applicant_data") or "{}")
        probability = as_float(record.get("approval_probability"))
        rows.append(
            {
                "ID": record.get("id"),
                "Date": record.get("created_at"),
                "Applicant Income": applicant.get("ApplicantIncome"),
                "Co-applicant Income": applicant.get("CoapplicantIncome"),
                "Total Income": applicant.get("TotalIncome"),
                "Loan Amount": applicant.get("LoanAmount"),
                "Property Area": applicant.get("Property_Area"),
                "Prediction": record.get("prediction_label"),
                "Probability (%)": round(probability * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def create_pdf_report(applicant_data, result):
    """Build a downloadable PDF report for one prediction."""
    from io import BytesIO
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
    )

    buffer = BytesIO()
    generated_at = datetime.now()
    report_id = generated_at.strftime("LAI-%Y%m%d-%H%M%S")
    probability = min(
        1.0, max(0.0, as_float(result.get("approval_probability")))
    )
    threshold = as_float(result.get("threshold", 0.5))
    prediction_label = str(result.get("label", "Unknown")).title()

    # Register a Unicode-capable Windows font so the Indian rupee symbol renders.
    # If Arial is unavailable, use INR text instead of a missing-glyph square.
    regular_font = "Helvetica"
    bold_font = "Helvetica-Bold"
    rupee_supported = False
    font_candidates = [
        (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
        (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
    ]
    for regular_path, bold_path in font_candidates:
        if os.path.exists(regular_path) and os.path.exists(bold_path):
            try:
                pdfmetrics.registerFont(TTFont("LoanArial", regular_path))
                pdfmetrics.registerFont(TTFont("LoanArial-Bold", bold_path))
                regular_font = "LoanArial"
                bold_font = "LoanArial-Bold"
                rupee_supported = True
                break
            except Exception:
                continue

    styles = getSampleStyleSheet()
    styles["Normal"].fontName = regular_font
    styles["BodyText"].fontName = regular_font
    styles["Heading2"].fontName = bold_font
    styles["Title"].fontName = bold_font
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName=bold_font,
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#163B63"),
        alignment=TA_CENTER,
        spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="SmallMuted",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748B"),
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName=bold_font,
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#174A76"),
        spaceBefore=10,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="CellText",
        parent=styles["BodyText"],
        fontName=regular_font,
        fontSize=9,
        leading=12,
    ))

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="Loan Approval Intelligence - Prediction Report",
        author="Loan Approval Intelligence",
    )

    story = [
        Paragraph("LOAN APPROVAL INTELLIGENCE", styles["ReportTitle"]),
        Paragraph("Educational Loan Prediction Report", styles["Heading2"]),
        Spacer(1, 5),
    ]

    meta_rows = [
        ["Report ID", report_id],
        ["Generated", generated_at.strftime("%d %B %Y, %I:%M:%S %p")],
    ]
    meta_table = Table(meta_rows, colWidths=[35 * mm, 125 * mm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF3FF")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#183B63")),
        ("FONTNAME", (0, 0), (0, -1), bold_font),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7E2EF")),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([meta_table, Paragraph("Applicant Information", styles["SectionHeading"])])

    applicant_labels = [
        ("Gender", "Gender"),
        ("Married", "Married"),
        ("Dependents", "Dependents"),
        ("Education", "Education"),
        ("Self Employed", "Self_Employed"),
        ("Applicant Income (₹)", "ApplicantIncome"),
        ("Co-applicant Income (₹)", "CoapplicantIncome"),
        ("Loan Amount (model input)", "LoanAmount"),
        ("Loan Term (months)", "Loan_Amount_Term"),
        ("Credit History", "Credit_History"),
        ("Property Area", "Property_Area"),
    ]
    applicant_rows = [["Field", "Value"]]
    for label, key in applicant_labels:
        value = applicant_data.get(key, "Not provided")
        if value is None:
            value = "Not provided"
        if key in ("ApplicantIncome", "CoapplicantIncome"):
            try:
                currency_prefix = "₹" if rupee_supported else "INR "
                value = f"{currency_prefix}{float(value):,.2f}"
            except (TypeError, ValueError):
                pass
        applicant_rows.append([
            Paragraph(escape(label), styles["CellText"]),
            Paragraph(escape(str(value)), styles["CellText"]),
        ])

    applicant_table = Table(applicant_rows, colWidths=[70 * mm, 90 * mm], repeatRows=1)
    applicant_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174A76")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), bold_font),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F4F7FB")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D7E2EF")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.extend([applicant_table, Paragraph("Prediction Result", styles["SectionHeading"])])

    result_rows = [
        ["Model estimate", prediction_label],
        ["Estimated approval probability", f"{probability * 100:.2f}%"],
        ["Model threshold", f"{threshold:.2f} ({threshold * 100:.0f}%)"],
    ]
    result_table = Table(result_rows, colWidths=[70 * mm, 90 * mm])
    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF3FF")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#183B63")),
        ("FONTNAME", (0, 0), (0, -1), bold_font),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7E2EF")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(result_table)

    features = result.get("top_global_features") or []
    if features:
        story.append(Paragraph("Top Global Model Features", styles["SectionHeading"]))
        feature_rows = [["Feature", "Global importance"]]
        for item in features[:8]:
            feature_name = str(item.get("feature", "Unknown"))
            importance = as_float(item.get("importance")) * 100
            feature_rows.append([
                Paragraph(escape(feature_name), styles["CellText"]),
                f"{importance:.2f}%",
            ])
        feature_table = Table(feature_rows, colWidths=[110 * mm, 50 * mm], repeatRows=1)
        feature_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174A76")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), bold_font),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F4F7FB")]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D7E2EF")),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        story.append(feature_table)
        story.append(Spacer(1, 5))
        story.append(Paragraph(
            "Feature importance represents global model associations only. "
            "It is not a case-specific explanation and does not establish causation.",
            styles["SmallMuted"],
        ))

    story.extend([
        Spacer(1, 12),
        Paragraph("Important Disclaimer", styles["SectionHeading"]),
        Paragraph(
            "This report is generated by an educational demonstration using a "
            "synthetic dataset. The prediction is an estimate only, not a credit "
            "decision, guarantee, or recommendation. Do not use this model to "
            "approve or reject real applicants. Human review is required.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        Paragraph(
            "Loan Approval Intelligence • Educational Machine Learning Project",
            styles["SmallMuted"],
        ),
    ])

    doc.build(story)
    return buffer.getvalue(), report_id


# ============================================================
# SIDEBAR
# ============================================================
online, health_data = api_health()

with st.sidebar:
    st.markdown("## 🏦 Loan Intelligence")
    st.caption("Educational machine-learning application")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "New Prediction",
            "Prediction History",
            "Model Insights",
            "About Project",
        ],
        label_visibility="visible",
    )

    st.divider()

    if online:
        st.markdown(
            '<div class="status-pill"><span class="status-dot"></span> API Connected</div>',
            unsafe_allow_html=True,
        )
        if health_data.get("model_loaded"):
            st.caption("✓ Trained model loaded")
        else:
            st.caption("⚠ Model file not detected")
    else:
        st.markdown(
            '<div style="background:#fee2e2;color:#991b1b;padding:10px 12px;'
            'border-radius:10px;font-weight:700;">● API Offline</div>',
            unsafe_allow_html=True,
        )
        st.caption("Start FastAPI on port 8001.")

    st.caption(f"API endpoint: {API_URL}")
    st.divider()
    st.caption("Project demonstration build")


# ============================================================
# HERO
# ============================================================
make_hero()


# ============================================================
# OVERVIEW
# ============================================================
if page == "Overview":
    records = get_database_history()
    total = len(records)
    approved = sum(1 for item in records if item.get("prediction") == "Y")
    rejected = total - approved

    st.markdown('<div class="section-eyebrow">Workspace summary</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Project Overview</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", total, help="Records stored in SQLite")
    c2.metric("Likely Approved", approved)
    c3.metric("Likely Rejected", rejected)
    c4.metric("API Status", "Online" if online else "Offline")

    st.write("")
    left, right = st.columns([1.35, 1])

    with left:
        st.markdown("### Application activity")
        if records:
            chart_data = pd.DataFrame(
                {
                    "Outcome": ["Likely approved", "Likely rejected"],
                    "Applications": [approved, rejected],
                }
            ).set_index("Outcome")
            st.bar_chart(chart_data)
        else:
            st.markdown(
                '<div class="info-panel">No saved predictions yet. '
                'Open <b>New Prediction</b> to submit a sample application.</div>',
                unsafe_allow_html=True,
            )

    with right:
        st.markdown("### System status")
        status_color = "#dcfce7" if online else "#fee2e2"
        status_text = "#166534" if online else "#991b1b"
        status_label = "Connected" if online else "Offline"
        model_label = (
            "Trained model available"
            if health_data.get("model_loaded")
            else "Model not detected"
        )
        st.markdown(
            f"""
            <div class="mini-card">
              <h4>Prediction API</h4>
              <p style="color:{status_text} !important;background:{status_color};
                        display:inline-block;padding:5px 10px;border-radius:20px;
                        font-weight:700;">{status_label}</p>
              <p>{model_label}</p>
              <p>Storage: SQLite database</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### How the application works")
    w1, w2, w3, w4 = st.columns(4)
    workflow = [
        ("01", "Applicant details", "Enter sample application information."),
        ("02", "Prediction API", "FastAPI sends data to the trained model."),
        ("03", "ML estimate", "The model returns an estimated outcome."),
        ("04", "Saved history", "The API stores the result in SQLite."),
    ]
    for col, (number, title, description) in zip(
        [w1, w2, w3, w4], workflow
    ):
        with col:
            st.markdown(
                f"""
                <div class="mini-card">
                  <div style="color:#2563eb;font-size:12px;font-weight:800;">
                    STEP {number}
                  </div>
                  <h4>{title}</h4>
                  <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if records:
        st.markdown("### Latest saved prediction")
        latest = records[0]
        applicant = json.loads(latest.get("applicant_data") or "{}")
        p1, p2, p3 = st.columns(3)
        p1.metric("Latest estimate", latest.get("prediction_label", "Unknown"))
        p2.metric(
            "Approval probability",
            f"{as_float(latest.get('approval_probability')) * 100:.2f}%",
        )
        p3.metric("Applicant income", f"₹{as_float(applicant.get('ApplicantIncome')):,.0f}")

    st.markdown(
        """
        <div class="warning-panel">
          <b>Important:</b> This is an educational demonstration using a model and
          demo data. Its outputs are estimates, not lending decisions, guarantees,
          or recommendations for real applicants.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# NEW PREDICTION
# ============================================================
elif page == "New Prediction":
    st.markdown('<div class="section-eyebrow">Prediction workspace</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-heading">New Loan Application</div>',
                unsafe_allow_html=True)
    st.write("Enter sample applicant details to receive an educational model estimate.")

    if not online:
        st.error("FastAPI is offline. Start it with: python -m uvicorn api.main:app --port 8001")

    with st.form("loan_application_form"):
        personal, financial = st.columns(2)

        with personal:
            st.markdown("#### Personal and employment details")
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])

        with financial:
            st.markdown("#### Financial details")
            applicant_income = st.number_input(
                "Applicant Income (₹)", min_value=0, value=5000, step=500
            )
            coapplicant_income = st.number_input(
                "Co-applicant Income (₹)", min_value=0, value=2000, step=500
            )
            loan_amount = st.number_input(
                "Loan Amount", min_value=1, value=150, step=10
            )
            loan_term = st.selectbox(
                "Loan Term (months)", [360, 300, 240, 180, 120, 60, 36, 12]
            )
            credit_history = st.selectbox(
                "Credit History",
                [1.0, 0.0],
                format_func=lambda x: (
                    "1 — Good / available" if x == 1.0
                    else "0 — Not available / adverse"
                ),
            )
            property_area = st.selectbox(
                "Property Area", ["Urban", "Semiurban", "Rural"]
            )

        submitted = st.form_submit_button(
            "Run Loan Prediction",
            type="primary",
            use_container_width=True,
            disabled=not online,
        )

    if submitted:
        payload = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area,
        }

        try:
            with st.spinner("Sending application to the trained model..."):
                response = requests.post(
                    f"{API_URL}/predict", json=payload, timeout=TIMEOUT
                )
                response.raise_for_status()
                result = response.json()

            st.session_state.latest_result = result
            st.session_state.latest_payload = payload

            st.success("Prediction completed and saved to SQLite.")
            st.markdown("### Prediction result")
            render_result(result)

            report = {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "applicant": payload,
                "model_response": result,
                "disclaimer": (
                    "Educational estimate only; not a credit decision or guarantee."
                ),
            }
            st.download_button(
                "Download prediction report (JSON)",
                data=json.dumps(report, indent=2),
                file_name="loan_prediction_report.json",
                mime="application/json",
            )

            try:
                pdf_bytes, report_id = create_pdf_report(payload, result)
                st.download_button(
                    "Download prediction report (PDF)",
                    data=pdf_bytes,
                    file_name=f"{report_id}.pdf",
                    mime="application/pdf",
                    type="primary",
                )
            except ImportError:
                st.warning(
                    "PDF report support needs ReportLab. In your activated "
                    "environment, run: python -m pip install reportlab"
                )

        except requests.HTTPError as exc:
            st.error(f"Prediction API returned an error: {exc}")
            st.code(response.text)
        except requests.RequestException as exc:
            st.error(f"Could not contact prediction API: {exc}")
        except (ValueError, TypeError) as exc:
            st.error(f"Could not process API response: {exc}")


# ============================================================
# PREDICTION HISTORY
# ============================================================
elif page == "Prediction History":
    st.markdown('<div class="section-eyebrow">Permanent records</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Prediction History</div>',
                unsafe_allow_html=True)
    st.caption("Records are retrieved directly from your SQLite database.")

    records = get_database_history()
    if not records:
        st.info("No saved predictions yet. Run a prediction first.")
    else:
        history = history_dataframe(records)
        st.metric("Saved prediction records", len(history))
        st.dataframe(history, use_container_width=True, hide_index=True)

        st.download_button(
            "Download complete history (CSV)",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="loan_prediction_history.csv",
            mime="text/csv",
        )


# ============================================================
# MODEL INSIGHTS
# ============================================================
elif page == "Model Insights":
    st.markdown('<div class="section-eyebrow">Model explainability</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Model Insights</div>',
                unsafe_allow_html=True)
    st.write("Global feature importance returned by the prediction API.")

    result = st.session_state.latest_result
    if not result:
        st.info("Run a prediction during this session to view feature importance.")
    else:
        features = result.get("top_global_features") or []
        if features:
            feature_df = pd.DataFrame(
                [
                    {
                        "Feature": item.get("feature", "Unknown"),
                        "Importance (%)": as_float(item.get("importance")) * 100,
                    }
                    for item in features
                ]
            ).sort_values("Importance (%)", ascending=False)

            st.bar_chart(feature_df.set_index("Feature"))
            st.dataframe(feature_df, use_container_width=True, hide_index=True)
        else:
            st.info("The API did not return feature-importance values.")

    st.markdown(
        """
        <div class="warning-panel">
          Feature importance describes global model associations. It is not causal
          evidence and does not explain an individual prediction.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# ABOUT PROJECT
# ============================================================
elif page == "About Project":
    st.markdown('<div class="section-eyebrow">Project information</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-heading">About Loan Approval Intelligence</div>',
                unsafe_allow_html=True)

    st.write(
        "An educational end-to-end machine-learning project demonstrating data "
        "preparation, exploratory analysis, model training, API integration, "
        "database storage and an interactive dashboard."
    )

    st.markdown("### Technology stack")
    technologies = [
        ("Python", "Core programming language"),
        ("Pandas / NumPy", "Data processing"),
        ("Scikit-learn", "Machine-learning pipeline"),
        ("FastAPI", "Prediction API"),
        ("Streamlit", "Interactive web dashboard"),
        ("SQLite", "Persistent prediction storage"),
        ("Matplotlib / Seaborn", "Data analysis and visualization"),
    ]

    cols = st.columns(3)
    for index, (name, description) in enumerate(technologies):
        with cols[index % 3]:
            st.markdown(
                f"""
                <div class="mini-card">
                  <h4>{name}</h4>
                  <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Important limitations")
    st.markdown(
        """
        <div class="warning-panel">
          The included demonstration dataset is synthetic. Predictions are
          educational estimates, not real lending decisions. The model may have
          bias and limitations and must not be used to make decisions about real people.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "Loan Approval Intelligence  •  Educational Machine Learning Project  •  "
    "Predictions are estimates, not credit decisions."
)
