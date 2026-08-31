import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    PageBreak
)
from sklearn.preprocessing import LabelEncoder


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Customer Churn AI",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(135deg, #243b64, #456fa8);
    padding: 35px;
    border-radius: 22px;
    text-align: center;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0px 8px 25px rgba(0,0,0,0.15);
}

.hero h1 {
    font-size: 45px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 18px;
}

.section-title {
    font-size: 28px;
    font-weight: 700;
    color: #243b64;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 3px 12px rgba(0,0,0,0.08);
}

.metric-title {
    color: #666;
    font-size: 15px;
}

.metric-value {
    color: #243b64;
    font-size: 28px;
    font-weight: bold;
}

.result-box {
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    font-size: 25px;
    font-weight: bold;
}

.stButton > button {
    width: 100%;
    border-radius: 12px;
    height: 50px;
    font-size: 17px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD DATASET
# =========================================================

DATASET_PATH = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "churn_model.pkl"

try:
    df = pd.read_csv(DATASET_PATH)
except Exception as e:
    st.error(f"Dataset load error: {e}")
    st.stop()


# =========================================================
# LOAD MODEL
# =========================================================

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Model load error: {e}")
    st.stop()


# =========================================================
# DATA PREPARATION FOR MODEL
# =========================================================

data_model = df.copy()

# Convert TotalCharges to numeric
data_model["TotalCharges"] = pd.to_numeric(
    data_model["TotalCharges"],
    errors="coerce"
)

# Fill missing numeric values
data_model["TotalCharges"] = data_model["TotalCharges"].fillna(0)

# Remove customerID and target
X_raw = data_model.drop(
    columns=["customerID", "Churn"]
)

# Create encoders
encoders = {}

X = X_raw.copy()

for col in X.columns:

    if X[col].dtype == "object":

        le = LabelEncoder()

        X[col] = le.fit_transform(
            X[col].astype(str)
        )

        encoders[col] = le


# =========================================================
# MODEL METRICS
# =========================================================

MODEL_NAME = "Gradient Boosting"

ACCURACY = 0.8055
PRECISION = 0.6761
RECALL = 0.5134
F1 = 0.5836
ROC_AUC = 0.8455


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        "## 📡 Customer Churn AI"
    )

    st.divider()

    st.markdown("### 🧠 Model Information")

    st.write(
        f"👥 **Customers:** {len(df):,}"
    )

    st.write(
        f"🔢 **Features:** {X.shape[1]}"
    )

    st.write(
        f"🤖 **Model:** {MODEL_NAME}"
    )

    st.divider()

    st.write(f"🎯 **Accuracy:** {ACCURACY:.2%}")
    st.write(f"📌 **Precision:** {PRECISION:.2%}")
    st.write(f"🔎 **Recall:** {RECALL:.2%}")
    st.write(f"⚡ **F1 Score:** {F1:.2%}")
    st.write(f"📈 **ROC-AUC:** {ROC_AUC:.4f}")

    st.divider()

    st.info(
        "This Machine Learning application "
        "predicts whether a telecom customer "
        "is likely to churn."
    )


# =========================================================
# HERO
# =========================================================

st.markdown("""
<div class="hero">

<h1>📡 Customer Churn AI</h1>

<p>
Machine Learning • Churn Prediction • Risk Analysis • Customer Retention
</p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# TABS
# =========================================================

tab1, tab2 = st.tabs(
    ["🎯 Churn Prediction", "📊 Analytics"]
)


# =========================================================
# TAB 1 - PREDICTION
# =========================================================

with tab1:

    st.markdown(
        '<div class="section-title">👤 Customer Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    # -----------------------------------------------------
    # INPUTS
    # -----------------------------------------------------

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=100,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

    with col2:

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    with col3:

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=1000.0,
            step=10.0
        )

    st.divider()

    predict_button = st.button(
        "🔮 PREDICT CUSTOMER CHURN"
    )


    # =====================================================
    # PREDICTION
    # =====================================================

    if predict_button:

        input_data = pd.DataFrame([{

            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges

        }])

        # Encode categorical values
        for col in input_data.columns:

            if col in encoders:

                le = encoders[col]

                value = str(input_data.loc[0, col])

                if value in le.classes_:
                    input_data[col] = le.transform([value])
                else:
                    input_data[col] = 0


        # Make sure column order matches training
        input_data = input_data[X.columns]


        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        try:

            prediction = model.predict(input_data)[0]

            if hasattr(model, "predict_proba"):

                probability = model.predict_proba(
                    input_data
                )[0][1]

            else:

                probability = float(prediction)


            probability_percent = probability * 100


            # -------------------------------------------------
            # Result
            # -------------------------------------------------

            st.markdown("## 🔍 Prediction Result")

            if prediction == 1:

                st.markdown(
                    f"""
                    <div class="result-box"
                    style="background:#ffe5e5;color:#b30000;">
                    ⚠️ CUSTOMER IS LIKELY TO CHURN
                    <br>
                    <span style="font-size:18px;">
                    Churn Probability: {probability_percent:.2f}%
                    </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="result-box"
                    style="background:#e5f8ec;color:#087f3e;">
                    ✅ CUSTOMER IS LIKELY TO STAY
                    <br>
                    <span style="font-size:18px;">
                    Churn Probability: {probability_percent:.2f}%
                    </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


            # -------------------------------------------------
            # Risk level
            # -------------------------------------------------

            if probability_percent >= 70:

                risk = "HIGH RISK"

            elif probability_percent >= 40:

                risk = "MEDIUM RISK"

            else:

                risk = "LOW RISK"


            st.metric(
                "🚦 Risk Level",
                risk
            )


            # -------------------------------------------------
            # Suggestions
            # -------------------------------------------------

            st.markdown("## 💡 Retention Suggestions")

            suggestions = []

            if contract == "Month-to-month":
                suggestions.append(
                    "Offer a discount for upgrading to a yearly contract."
                )

            if tenure < 12:
                suggestions.append(
                    "Provide onboarding and loyalty benefits for new customers."
                )

            if monthly_charges > 70:
                suggestions.append(
                    "Consider personalized pricing or bundled service offers."
                )

            if payment == "Electronic check":
                suggestions.append(
                    "Encourage automatic payment methods with small incentives."
                )

            if internet_service == "Fiber optic":
                suggestions.append(
                    "Monitor service satisfaction and technical support quality."
                )

            if not suggestions:
                suggestions.append(
                    "Continue loyalty programs and personalized customer engagement."
                )

            for suggestion in suggestions:
                st.info("💡 " + suggestion)


            # Save prediction data in session
            st.session_state["prediction"] = int(prediction)
            st.session_state["probability"] = probability_percent
            st.session_state["risk"] = risk
            st.session_state["suggestions"] = suggestions

            st.session_state["customer"] = {
                "Gender": gender,
                "Senior Citizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "Tenure": tenure,
                "Phone Service": phone_service,
                "Multiple Lines": multiple_lines,
                "Internet Service": internet_service,
                "Online Security": online_security,
                "Online Backup": online_backup,
                "Device Protection": device_protection,
                "Tech Support": tech_support,
                "Streaming TV": streaming_tv,
                "Streaming Movies": streaming_movies,
                "Contract": contract,
                "Paperless Billing": paperless,
                "Payment Method": payment,
                "Monthly Charges": monthly_charges,
                "Total Charges": total_charges
            }

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )


# =========================================================
# ANALYTICS TAB
# =========================================================

with tab2:

    st.markdown(
        '<div class="section-title">📊 Customer Churn Analytics</div>',
        unsafe_allow_html=True
    )

    total_customers = len(df)

    churned = (
        df["Churn"].astype(str).str.strip().eq("Yes").sum()
    )

    stayed = total_customers - churned

    churn_rate = (
        churned / total_customers * 100
    )


    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

    with c2:
        st.metric(
            "Churned Customers",
            f"{churned:,}"
        )

    with c3:
        st.metric(
            "Stayed Customers",
            f"{stayed:,}"
        )

    with c4:
        st.metric(
            "Churn Rate",
            f"{churn_rate:.2f}%"
        )


    st.divider()


    # -----------------------------------------------------
    # CHURN DISTRIBUTION
    # -----------------------------------------------------

    st.markdown("### 📊 Churn Distribution")

    fig1, ax1 = plt.subplots()

    ax1.bar(
        ["Stayed", "Churned"],
        [stayed, churned]
    )

    ax1.set_title(
        "Customer Churn Distribution"
    )

    ax1.set_ylabel(
        "Number of Customers"
    )

    st.pyplot(fig1)

    plt.close(fig1)


    # -----------------------------------------------------
    # CONTRACT ANALYSIS
    # -----------------------------------------------------

    st.markdown("### 📑 Churn by Contract Type")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    fig2, ax2 = plt.subplots()

    contract_churn.plot(
        kind="bar",
        ax=ax2
    )

    ax2.set_title(
        "Churn Percentage by Contract"
    )

    ax2.set_ylabel(
        "Percentage"
    )

    ax2.set_xlabel(
        "Contract"
    )

    ax2.legend(
        title="Churn"
    )

    plt.xticks(rotation=0)

    st.pyplot(fig2)

    plt.close(fig2)


    # -----------------------------------------------------
    # INTERNET SERVICE
    # -----------------------------------------------------

    st.markdown("### 🌐 Churn by Internet Service")

    internet_churn = pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index"
    ) * 100

    fig3, ax3 = plt.subplots()

    internet_churn.plot(
        kind="bar",
        ax=ax3
    )

    ax3.set_title(
        "Churn Percentage by Internet Service"
    )

    ax3.set_ylabel(
        "Percentage"
    )

    ax3.set_xlabel(
        "Internet Service"
    )

    plt.xticks(rotation=0)

    st.pyplot(fig3)

    plt.close(fig3)


    # -----------------------------------------------------
    # TENURE
    # -----------------------------------------------------

    st.markdown("### 📅 Tenure Analysis")

    fig4, ax4 = plt.subplots()

    df[df["Churn"] == "No"]["tenure"].plot(
        kind="hist",
        alpha=0.6,
        ax=ax4,
        label="Stayed"
    )

    df[df["Churn"] == "Yes"]["tenure"].plot(
        kind="hist",
        alpha=0.6,
        ax=ax4,
        label="Churned"
    )

    ax4.set_title(
        "Tenure Distribution"
    )

    ax4.set_xlabel(
        "Tenure (Months)"
    )

    ax4.legend()

    st.pyplot(fig4)

    plt.close(fig4)


# =========================================================
# PDF REPORT FUNCTION
# =========================================================

def create_pdf_report():

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=24,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "HeadingCustom",
        parent=styles["Heading2"],
        fontSize=16,
        spaceBefore=15,
        spaceAfter=8
    )

    story = []


    # -----------------------------------------------------
    # TITLE
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "📡 Customer Churn AI Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Machine Learning Based Customer Churn Analysis",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))


    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    if "prediction" in st.session_state:

        prediction = st.session_state["prediction"]
        probability = st.session_state["probability"]
        risk = st.session_state["risk"]

        result_text = (
            "Customer is likely to CHURN"
            if prediction == 1
            else "Customer is likely to STAY"
        )

        story.append(
            Paragraph(
                "🎯 Prediction Result",
                heading_style
            )
        )

        prediction_table = Table([
            ["Prediction", result_text],
            ["Churn Probability", f"{probability:.2f}%"],
            ["Risk Level", risk],
            ["Model", MODEL_NAME]
        ], colWidths=[170, 330])

        prediction_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0,0), (0,-1), colors.lightgrey),
                ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
                ("PADDING", (0,0), (-1,-1), 8),
                ("FONTNAME", (0,0), (-1,-1), "Helvetica")
            ])
        )

        story.append(
            prediction_table
        )

        story.append(Spacer(1, 15))


        # Customer details

        story.append(
            Paragraph(
                "👤 Customer Details",
                heading_style
            )
        )

        customer = st.session_state["customer"]

        customer_rows = [
            [str(k), str(v)]
            for k, v in customer.items()
        ]

        customer_table = Table(
            customer_rows,
            colWidths=[220, 280]
        )

        customer_table.setStyle(
            TableStyle([
                ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
                ("BACKGROUND", (0,0), (0,-1), colors.whitesmoke),
                ("PADDING", (0,0), (-1,-1), 6)
            ])
        )

        story.append(
            customer_table
        )


    # -----------------------------------------------------
    # ANALYTICS
    # -----------------------------------------------------

    story.append(
        PageBreak()
    )

    story.append(
        Paragraph(
            "📊 Dataset Analytics",
            heading_style
        )
    )

    analytics_table = Table([
        ["Metric", "Value"],
        ["Total Customers", f"{total_customers:,}"],
        ["Churned Customers", f"{churned:,}"],
        ["Stayed Customers", f"{stayed:,}"],
        ["Overall Churn Rate", f"{churn_rate:.2f}%"],
        ["Model Accuracy", f"{ACCURACY:.2%}"],
        ["Model Precision", f"{PRECISION:.2%}"],
        ["Model Recall", f"{RECALL:.2%}"],
        ["Model F1 Score", f"{F1:.2%}"],
        ["Model ROC-AUC", f"{ROC_AUC:.4f}"]
    ], colWidths=[220, 280])

    analytics_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#243b64")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
            ("PADDING", (0,0), (-1,-1), 7)
        ])
    )

    story.append(
        analytics_table
    )

    story.append(
        Spacer(1, 20)
    )


    # -----------------------------------------------------
    # GRAPH 1
    # -----------------------------------------------------

    fig, ax = plt.subplots(figsize=(7,4))

    ax.bar(
        ["Stayed", "Churned"],
        [stayed, churned]
    )

    ax.set_title(
        "Customer Churn Distribution"
    )

    ax.set_ylabel(
        "Customers"
    )

    img_buffer = BytesIO()

    fig.savefig(
        img_buffer,
        format="png",
        bbox_inches="tight",
        dpi=150
    )

    plt.close(fig)

    img_buffer.seek(0)

    story.append(
        RLImage(
            img_buffer,
            width=500,
            height=285
        )
    )


    # -----------------------------------------------------
    # GRAPH 2
    # -----------------------------------------------------

    story.append(
        Spacer(1, 20)
    )

    fig, ax = plt.subplots(figsize=(7,4))

    contract_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Churn Percentage by Contract"
    )

    ax.set_ylabel(
        "Percentage"
    )

    plt.xticks(rotation=0)

    img_buffer2 = BytesIO()

    fig.savefig(
        img_buffer2,
        format="png",
        bbox_inches="tight",
        dpi=150
    )

    plt.close(fig)

    img_buffer2.seek(0)

    story.append(
        RLImage(
            img_buffer2,
            width=500,
            height=285
        )
    )


    # -----------------------------------------------------
    # GRAPH 3
    # -----------------------------------------------------

    story.append(
        PageBreak()
    )

    story.append(
        Paragraph(
            "🌐 Internet Service Analysis",
            heading_style
        )
    )

    fig, ax = plt.subplots(figsize=(7,4))

    internet_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Churn Percentage by Internet Service"
    )

    ax.set_ylabel(
        "Percentage"
    )

    plt.xticks(rotation=0)

    img_buffer3 = BytesIO()

    fig.savefig(
        img_buffer3,
        format="png",
        bbox_inches="tight",
        dpi=150
    )

    plt.close(fig)

    img_buffer3.seek(0)

    story.append(
        RLImage(
            img_buffer3,
            width=500,
            height=285
        )
    )


    # -----------------------------------------------------
    # SUGGESTIONS
    # -----------------------------------------------------

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "💡 Retention Recommendations",
            heading_style
        )
    )

    if "suggestions" in st.session_state:

        suggestions = st.session_state["suggestions"]

    else:

        suggestions = [
            "Focus on customers with month-to-month contracts.",
            "Provide loyalty incentives for long-term customers.",
            "Improve technical support and service quality.",
            "Encourage automatic payment methods.",
            "Monitor customers with high monthly charges."
        ]

    for suggestion in suggestions:

        story.append(
            Paragraph(
                "• " + suggestion,
                styles["Normal"]
            )
        )

        story.append(
            Spacer(1, 5)
        )


    # -----------------------------------------------------
    # MODEL SUMMARY
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "🤖 Machine Learning Summary",
            heading_style
        )
    )

    story.append(
        Paragraph(
            "The application uses a Gradient Boosting classification "
            "model to predict whether a telecom customer is likely "
            "to churn. Customer demographic, service, contract and "
            "billing information are processed before generating "
            "the prediction.",
            styles["Normal"]
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer


# =========================================================
# PDF DOWNLOAD
# =========================================================

if "prediction" in st.session_state:

    st.divider()

    st.markdown(
        "## 📄 Download Complete Analytics Report"
    )

    st.write(
        "PDF includes prediction, customer details, "
        "model metrics, analytics and graphs."
    )

    pdf_file = create_pdf_report()

    st.download_button(
        label="📥 DOWNLOAD PDF REPORT",
        data=pdf_file,
        file_name="Customer_Churn_AI_Report.pdf",
        mime="application/pdf"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#777;">
    📡 Customer Churn AI • Machine Learning Project<br>
    Built with Python • Scikit-learn • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)