
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path
from io import BytesIO
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="VOLT AI | Ola Customer Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------
# DESIGN
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#0b1020 0%,#111a32 55%,#17152e 100%);
    color: #f4f6ff;
}
section[data-testid="stSidebar"] {
    background: #10182b;
    border-right: 1px solid #293858;
}
h1,h2,h3 { color: #f4f6ff !important; }
p, label, span { color: #d7def0; }
.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(110deg,#173e76,#542a83,#8a315e);
    margin-bottom: 22px;
    border: 1px solid #5575b7;
}
.hero h1 {font-size: 38px; margin: 0;}
.hero p {font-size: 16px; color: #e4eaff;}
.metric-card {
    background: linear-gradient(145deg,#1c2b49,#202044);
    border: 1px solid #394d78;
    padding: 20px;
    border-radius: 16px;
    min-height: 115px;
}
.metric-label {color:#aebfe0;font-size:13px;}
.metric-value {color:white;font-size:30px;font-weight:800;}
.metric-note {color:#91e7d0;font-size:12px;}
.panel {
    background: #17223b;
    border: 1px solid #344566;
    border-radius: 16px;
    padding: 20px;
}
.stButton>button {
    background: linear-gradient(90deg,#377dff,#8a4dff);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}
.stButton>button:hover {border:1px solid #b8caff;color:white;}
div[data-testid="stFileUploader"] {
    background:#182440;
    border-radius:12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODELS AND HISTORICAL DATA
# --------------------------------------------------
@st.cache_resource
def load_models():
    aspect = joblib.load(BASE_DIR / "ola_aspect_model.pkl")
    sentiment = joblib.load(BASE_DIR / "ola_sentiment_model.pkl")
    return aspect, sentiment

@st.cache_data
def load_history():
    path = BASE_DIR / "ola_dashboard_data.csv"
    return pd.read_csv(path)

try:
    aspect_model, sentiment_model = load_models()
    history = load_history()
    models_ready = True
except Exception as e:
    models_ready = False
    history = pd.DataFrame()
    st.error(f"Could not load project files: {e}")
    st.stop()

# --------------------------------------------------
# DATA HELPERS
# --------------------------------------------------
ASPECTS = [
    "Service",
    "Range/Battery",
    "Build/Reliability",
    "Software/App",
    "Price/Value",
    "Other/Not about scooter"
]

def priority_for(aspect, sentiment, review):
    text = review.lower()

    critical_words = [
        "fire", "smoke", "accident", "brake failure",
        "not starting", "breakdown", "unsafe", "stranded"
    ]
    high_words = [
        "battery failure", "motor failure", "repeated",
        "dead", "stopped working", "not working"
    ]

    if any(word in text for word in critical_words):
        return "Critical", 5
    if any(word in text for word in high_words):
        return "High", 4
    if sentiment == "Negative" and aspect in [
        "Service", "Build/Reliability", "Range/Battery"
    ]:
        return "High", 4
    if sentiment == "Negative":
        return "Medium", 3
    return "Low", 1

def card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def heading(title, subtitle):
    st.markdown(f"## {title}")
    st.caption(subtitle)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
with st.sidebar:
    st.markdown("# ⚡ VOLT AI")
    st.caption("OLA ELECTRIC | CUSTOMER INTELLIGENCE")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Live Review Analyzer",
            "Historical Results",
            "Negative Reviews",
            "Pain-point Intelligence",
            "Competitor Analysis",
            "Training & Model Lab",
            "Strategic Recommendations"
        ]
    )

    st.divider()
    st.caption("GROUP 9 | MARKETING ANALYTICS USING AI")
    st.caption("Academic prototype")

# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------
if page == "Overview":
    st.markdown("""
    <div class="hero">
        <h1>⚡ VOLT AI</h1>
        <p>Turn customer voices into smarter product and marketing decisions.</p>
        <p>OLA ELECTRIC | CUSTOMER INTELLIGENCE PLATFORM</p>
    </div>
    """, unsafe_allow_html=True)

    total = len(history)
    negative = (history["Predicted_Sentiment"] == "Negative").sum()
    positive = (history["Predicted_Sentiment"] == "Positive").sum()
    negative_share = negative / total * 100 if total else 0
    brands = history["Brand"].nunique() if "Brand" in history else 0

    a,b,c,d = st.columns(4)
    with a: card("REVIEWS ANALYSED", f"{total:,}", "Historical dataset")
    with b: card("NEGATIVE PREDICTIONS", f"{negative:,}", f"{negative_share:.1f}% of sample")
    with c: card("POSITIVE PREDICTIONS", f"{positive:,}", "Historical model output")
    with d: card("BRANDS COVERED", str(brands), "Brands in dataset")

    st.markdown("### Customer voice at a glance")

    left,right = st.columns(2)

    with left:
        counts = history["Predicted_Sentiment"].value_counts().reset_index()
        counts.columns = ["Sentiment","Reviews"]
        fig = px.pie(
            counts, names="Sentiment", values="Reviews",
            hole=.58, title="Predicted sentiment distribution",
            color="Sentiment",
            color_discrete_map={
                "Positive":"#26c6a0",
                "Negative":"#ff5577",
                "Neutral":"#f5b942"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        counts = history["Predicted_Aspect"].value_counts().reset_index()
        counts.columns = ["Pain Point","Reviews"]
        fig = px.bar(
            counts, x="Pain Point", y="Reviews",
            color="Reviews", title="Reviews by predicted pain point",
            color_continuous_scale="Plasma"
        )
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "These are model-generated predictions on the historical sample, "
        "not independently verified market-wide customer satisfaction figures."
    )

    st.markdown("### Explore the platform")
    st.write(
        "Use Live Review Analyzer to assess a new customer comment, "
        "or explore historical insights, competitor comparisons and model evaluation."
    )

# --------------------------------------------------
# PAGE 2: LIVE REVIEW ANALYZER
# --------------------------------------------------
elif page == "Live Review Analyzer":
    heading(
        "Live Customer Review Analyzer",
        "Paste an individual customer comment to identify its likely pain point and sentiment."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    review = st.text_area(
        "Paste customer feedback here",
        height=170,
        placeholder="Example: My Ola scooter has good performance, but the service centre has not resolved my battery issue for two weeks..."
    )
    st.caption("You can analyse one review at a time.")
    analyse = st.button("⚡ Analyse Customer Voice", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if analyse:
        if not review.strip():
            st.warning("Please paste a customer review first.")
        else:
            aspect = aspect_model.predict([review])[0]
            sentiment = sentiment_model.predict([review])[0]
            priority, score = priority_for(aspect, sentiment, review)

            st.session_state["last_review"] = {
                "Review": review,
                "Aspect": aspect,
                "Sentiment": sentiment,
                "Priority": priority,
                "Priority Score": score,
                "Date": datetime.now().strftime("%d %b %Y, %I:%M %p")
            }

    if "last_review" in st.session_state:
        result = st.session_state["last_review"]

        st.divider()
        st.markdown("### Analysis result")

        a,b,c = st.columns(3)
        with a: card("PREDICTED PAIN POINT", result["Aspect"], "Model classification")
        with b: card("SENTIMENT", result["Sentiment"], "Model classification")
        with c: card("ACTION PRIORITY", result["Priority"], "Rule-based screening")

        st.markdown("### Customer comment")
        st.markdown(f'<div class="panel">{result["Review"]}</div>', unsafe_allow_html=True)

        st.markdown("### Recommended next action")

        recommendations = {
            "Service": "Investigate service turnaround time, complaint resolution and service-centre experience.",
            "Range/Battery": "Review real-world range complaints, battery diagnostics and charging experience.",
            "Build/Reliability": "Investigate recurring component failures and product quality concerns.",
            "Software/App": "Review app stability, connectivity, software bugs and update experience.",
            "Price/Value": "Assess customer value perception, pricing communication and ownership costs.",
            "Other/Not about scooter": "Review the comment manually to identify whether it is relevant to the scooter."
        }

        st.info(recommendations.get(result["Aspect"], "Review the customer complaint."))

        st.caption(
            "Priority is a preliminary rule-based screening score, not a validated "
            "safety assessment. Critical safety-related complaints must be escalated "
            "through the company's official safety process."
        )

        # Optional model selection: do not infer a scooter model from aspect/sentiment.
        st.markdown("### Scooter model reference")
        st.write(
            "The review model does not identify the exact scooter variant. "
            "Select the model mentioned by the customer to view its official product reference."
        )

        scooter = st.selectbox(
            "Select the model mentioned in the review",
            [
                "Not specified",
                "Ola S1 Pro",
                "Ola S1 Pro+",
                "Ola S1 X",
                "Ola S1 X+"
            ]
        )

        if scooter != "Not specified":
            st.markdown(f"**Selected model: {scooter}**")
            st.link_button(
                "View official Ola product information",
                "https://www.olaelectric.com/s1pro-gen3"
                if "Pro" in scooter else
                "https://www.olaelectric.com/s1x-gen3"
            )

            uploaded_image = st.file_uploader(
                "Optional: upload the correct scooter image for this review",
                type=["png","jpg","jpeg"],
                key="scooter_image"
            )
            if uploaded_image:
                st.image(uploaded_image, caption=scooter, use_container_width=True)

        if st.button("Clear current analysis"):
            del st.session_state["last_review"]
            st.rerun()

# --------------------------------------------------
# PAGE 3: HISTORICAL RESULTS
# --------------------------------------------------
elif page == "Historical Results":
    heading(
        "Historical Customer Results",
        "Explore the existing 1,910 model-analysed records."
    )

    df = history.copy()

    if "Brand" in df:
        selected_brand = st.multiselect(
            "Filter by brand",
            sorted(df["Brand"].dropna().unique()),
            default=[]
        )
        if selected_brand:
            df = df[df["Brand"].isin(selected_brand)]

    if "Predicted_Aspect" in df:
        selected_aspect = st.multiselect(
            "Filter by pain point",
            sorted(df["Predicted_Aspect"].dropna().unique()),
            default=[]
        )
        if selected_aspect:
            df = df[df["Predicted_Aspect"].isin(selected_aspect)]

    st.write(f"Showing {len(df):,} records")

    st.dataframe(df, use_container_width=True, height=450)

    st.download_button(
        "Download filtered historical results",
        df.to_csv(index=False).encode("utf-8"),
        "Ola_Filtered_Historical_Results.csv",
        "text/csv"
    )

# --------------------------------------------------
# PAGE 4: NEGATIVE REVIEWS
# --------------------------------------------------
elif page == "Negative Reviews":
    heading(
        "Negative Review Intelligence",
        "Explore records predicted as negative and identify recurring issue categories."
    )

    neg = history[
        history["Predicted_Sentiment"].astype(str).str.lower() == "negative"
    ].copy()

    a,b = st.columns(2)
    with a: card("NEGATIVE PREDICTIONS", f"{len(neg):,}", "Historical sample")
    with b:
        share = len(neg)/len(history)*100 if len(history) else 0
        card("NEGATIVE SHARE", f"{share:.1f}%", "Within this dataset")

    aspect_counts = neg["Predicted_Aspect"].value_counts().reset_index()
    aspect_counts.columns = ["Pain Point","Negative Reviews"]

    fig = px.bar(
        aspect_counts, x="Pain Point", y="Negative Reviews",
        color="Negative Reviews", color_continuous_scale="Reds",
        title="Negative predictions by pain point"
    )
    st.plotly_chart(fig, use_container_width=True)

    if "Brand" in neg:
        st.markdown("### Negative predictions by brand")
        brand_counts = neg["Brand"].value_counts().reset_index()
        brand_counts.columns = ["Brand","Negative Reviews"]
        fig = px.bar(
            brand_counts, x="Brand", y="Negative Reviews",
            color="Negative Reviews", color_continuous_scale="Reds"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Negative prediction records")
    st.dataframe(neg, use_container_width=True)

    st.caption(
        "The historical prediction file does not contain original review text. "
        "These records can be explored by metadata, but individual complaint wording "
        "requires a source file containing the original comments."
    )

# --------------------------------------------------
# PAGE 5: PAIN-POINT INTELLIGENCE
# --------------------------------------------------
elif page == "Pain-point Intelligence":
    heading(
        "Pain-point Intelligence",
        "Compare the volume and negative prediction rate across customer issue categories."
    )

    df = history.copy()
    df = df[df["Predicted_Aspect"] != "Other/Not about scooter"]

    summary = df.groupby("Predicted_Aspect").agg(
        Total_Reviews=("Review_ID","count"),
        Negative_Reviews=(
            "Predicted_Sentiment",
            lambda x: (x == "Negative").sum()
        )
    ).reset_index()

    summary["Negative Rate (%)"] = (
        summary["Negative_Reviews"] / summary["Total_Reviews"] * 100
    ).round(1)

    summary = summary.sort_values("Negative Rate (%)", ascending=False)

    left,right = st.columns(2)
    with left:
        fig = px.bar(
            summary, x="Predicted_Aspect", y="Total_Reviews",
            title="Issue volume",
            color="Total_Reviews", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            summary, x="Predicted_Aspect", y="Negative Rate (%)",
            title="Negative prediction rate",
            color="Negative Rate (%)", color_continuous_scale="Reds"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Pain-point summary")
    st.dataframe(summary, use_container_width=True)

    st.caption(
        "Negative rates are calculated from model predictions and are exploratory."
    )

# --------------------------------------------------
# PAGE 6: COMPETITOR ANALYSIS
# --------------------------------------------------
elif page == "Competitor Analysis":
    heading(
        "Competitor Intelligence",
        "Compare predicted sentiment across brands represented in the dataset."
    )

    if "Brand" not in history:
        st.warning("Brand information is unavailable.")
    else:
        competitor = history.groupby("Brand").agg(
            Reviews=("Brand","count"),
            Negative=("Predicted_Sentiment",lambda x: (x=="Negative").sum()),
            Positive=("Predicted_Sentiment",lambda x: (x=="Positive").sum())
        ).reset_index()

        competitor["Negative Share (%)"] = (
            competitor["Negative"] / competitor["Reviews"] * 100
        ).round(1)

        fig = px.bar(
            competitor, x="Brand", y="Negative Share (%)",
            color="Negative Share (%)",
            color_continuous_scale="RdYlGn_r",
            title="Predicted negative share by brand"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(competitor, use_container_width=True)

        st.warning(
            "Brand samples may differ in size, platform and composition. "
            "This is not a representative market-wide satisfaction ranking."
        )

# --------------------------------------------------
# PAGE 7: TRAINING & MODEL LAB
# --------------------------------------------------
elif page == "Training & Model Lab":
    heading(
        "Training & Model Development",
        "How the customer review classification prototype was developed and evaluated."
    )

    st.markdown("### Project workflow")

    stages = [
        ("01","Data collection","1,910 review records across 7 brands."),
        ("02","Label preparation","300 selected records with AI-assisted draft labels."),
        ("03","Text processing","TF-IDF with unigram and bigram features."),
        ("04","Model training","LinearSVC for aspect; Logistic Regression for sentiment."),
        ("05","Evaluation","Group-aware train/test split to reduce group leakage."),
        ("06","Deployment","Predictions on the historical review dataset.")
    ]

    for number,title,description in stages:
        st.markdown(
            f"""
            <div class="panel" style="margin-bottom:10px;">
                <span style="color:#70aaff;font-size:14px;">STEP {number}</span>
                <h3>{title}</h3>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Model evaluation")

    metrics = pd.DataFrame([
        ["Aspect","LinearSVC",0.477,0.442,0.427],
        ["Aspect","Logistic Regression",0.440,0.397,0.384],
        ["Sentiment","LinearSVC",0.881,0.605,0.586],
        ["Sentiment","Logistic Regression",0.881,0.605,0.590]
    ], columns=[
        "Task","Model","Accuracy","Macro Recall","Macro F1"
    ])

    st.dataframe(metrics, use_container_width=True)

    st.markdown("### Model limitations")

    st.warning(
        "The 300 training labels are AI-assisted draft labels, not independent "
        "human-verified gold-standard annotations. The reported evaluation scores "
        "measure agreement with those draft labels, not proven real-world accuracy."
    )

    st.write(
        "- Neutral sentiment had very few test examples.\n"
        "- Software/App had limited training examples.\n"
        "- Human review and relabelling are needed before operational use.\n"
        "- Predictions should support, not replace, customer-service judgement."
    )

# --------------------------------------------------
# PAGE 8: STRATEGIC RECOMMENDATIONS
# --------------------------------------------------
elif page == "Strategic Recommendations":
    heading(
        "Strategic Recommendations",
        "Translate exploratory customer feedback patterns into areas for investigation."
    )

    recommendations = [
        (
            "01 | Service experience",
            "Investigate complaint resolution time, service-centre capacity and repeat visits.",
            "Service"
        ),
        (
            "02 | Range and battery",
            "Study real-world range expectations, charging experience and battery-related complaints.",
            "Range/Battery"
        ),
        (
            "03 | Product reliability",
            "Review recurring component failures, quality concerns and reliability feedback.",
            "Build/Reliability"
        ),
        (
            "04 | Connected experience",
            "Investigate app stability, connectivity and software update-related friction.",
            "Software/App"
        ),
        (
            "05 | Value perception",
            "Understand the relationship between ownership cost, customer expectations and perceived value.",
            "Price/Value"
        )
    ]

    for title,description,aspect in recommendations:
        st.markdown(
            f"""
            <div class="panel" style="margin-bottom:12px;">
                <h3>{title}</h3>
                <p>{description}</p>
                <span style="color:#86b7ff;">Related area: {aspect}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "These are investigation priorities informed by exploratory model outputs. "
        "Validate them with human-labelled reviews, customer interviews and operational data."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption(
    "VOLT AI | Group 9 | Marketing Analytics Using AI | "
    "Academic research prototype. Predictions require human validation."
)
