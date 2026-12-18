
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path
from datetime import datetime
from io import BytesIO

# ==================================================
# 1. CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="VOLT AI | Customer Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).resolve().parent

# ==================================================
# 2. LIGHT AUTOMOTIVE DESIGN
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F7F8FA;
    color: #243447;
}

header[data-testid="stHeader"] {
    background: #F7F8FA;
}

.block-container {
    max-width: 1440px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #183B56 !important;
    font-weight: 700 !important;
}

p, label {
    color: #536477;
}

div[data-testid="stRadio"] > div {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    gap: 8px;
}

div[data-testid="stRadio"] label {
    background: white;
    border: 1px solid #DFE5EC;
    border-radius: 22px;
    padding: 8px 15px;
    color: #183B56 !important;
}

div[data-testid="stRadio"] label:hover {
    background: #EAF3FC;
}

.hero {
    background: linear-gradient(110deg,#DDEAF5,#EEF2F7,#E8E2F5);
    border-radius: 24px;
    padding: 42px;
    margin: 12px 0 26px 0;
    border: 1px solid #E0E7EF;
}

.hero-tag {
    color: #2878B9;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero-title {
    color: #183B56;
    font-size: 43px;
    font-weight: 800;
    line-height: 1.12;
    margin-top: 14px;
}

.hero-sub {
    color: #52677D;
    font-size: 16px;
    max-width: 650px;
    line-height: 1.7;
}

.feature-card {
    background: white;
    border: 1px solid #E2E8EF;
    border-radius: 18px;
    padding: 23px;
    min-height: 155px;
    box-shadow: 0 5px 20px rgba(32,55,80,.035);
}

.metric-card {
    background: white;
    border: 1px solid #E0E7EF;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(32,55,80,.04);
}

.metric-label {
    color: #718096;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .6px;
}

.metric-value {
    color: #183B56;
    font-size: 29px;
    font-weight: 800;
    margin: 8px 0;
}

.metric-note {
    color: #3786BD;
    font-size: 12px;
}

.section-tag {
    color: #3286BD;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.stButton > button {
    background: #1E6FA8;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #164F7B;
    color: white;
}

textarea {
    background: white !important;
    border-radius: 12px !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E1E7EE;
    border-radius: 12px;
}

hr {
    border-color: #E1E7EE;
}

.small-note {
    color: #8190A0;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD PROJECT FILES
# ==================================================

@st.cache_resource
def load_models():
    aspect = joblib.load(BASE / "ola_aspect_model.pkl")
    sentiment = joblib.load(BASE / "ola_sentiment_model.pkl")
    return aspect, sentiment

@st.cache_data
def load_history():
    return pd.read_csv(BASE / "ola_dashboard_data.csv")

try:
    aspect_model, sentiment_model = load_models()
    history = load_history()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def priority_result(aspect, sentiment, review):
    text = review.lower()

    critical_terms = [
        "fire", "smoke", "brake failure",
        "accident", "unsafe", "overheating"
    ]

    high_terms = [
        "battery failure", "motor failure",
        "breakdown", "stopped working",
        "stranded", "not starting"
    ]

    if any(term in text for term in critical_terms):
        return "Critical", 5

    if any(term in text for term in high_terms):
        return "High", 4

    if sentiment == "Negative" and aspect in [
        "Service", "Range/Battery", "Build/Reliability"
    ]:
        return "High", 4

    if sentiment == "Negative":
        return "Medium", 3

    return "Low", 1


def recommendation(aspect):
    actions = {
        "Service":
            "Investigate service-centre turnaround time, complaint resolution and repeat visits.",

        "Range/Battery":
            "Investigate real-world range expectations, battery performance and charging experience.",

        "Build/Reliability":
            "Examine product quality, component failures and recurring reliability complaints.",

        "Software/App":
            "Investigate application stability, connectivity and software update experience.",

        "Price/Value":
            "Study ownership cost, pricing communication and perceived customer value.",

        "Other/Not about scooter":
            "Review the comment manually to determine its relevance to the scooter."
    }

    return actions.get(aspect, "Investigate the customer complaint.")


# ==================================================
# 5. TOP NAVIGATION
# ==================================================

st.markdown("""
<div style="display:flex;justify-content:space-between;
align-items:center;padding:5px 0 15px 0;">
    <div>
        <div style="font-size:29px;font-weight:800;color:#183B56;">
            VOLT <span style="color:#318CE7;">AI.</span>
        </div>
        <div style="font-size:10px;letter-spacing:2px;color:#718096;">
            CUSTOMER INTELLIGENCE
        </div>
    </div>
    <div style="font-size:12px;color:#718096;font-weight:700;">
        OLA ELECTRIC | MARKETING ANALYTICS
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

pages = [
    "Home",
    "Customer Analyzer",
    "Pain Points",
    "Customer Insights",
    "Competitors",
    "Research Lab",
    "Recommendations"
]

page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# ==================================================
# PAGE 1: HOME
# ==================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">CUSTOMER INTELLIGENCE PLATFORM</div>
        <div class="hero-title">
            Every ride tells a story.<br>
            Every review reveals an opportunity.
        </div>
        <p class="hero-sub">
            Understand customer experiences, identify product
            flaws and transform feedback into smarter business
            and marketing decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Optional product image supplied by the project team
    image_path = BASE / "ola_hero.jpg"

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)
    else:
        st.info(
            "Add an official Ola scooter photograph named "
            "'ola_hero.jpg' to your GitHub repository to display "
            "the full-width product hero image here."
        )

    total = len(history)
    negative = (
        history["Predicted_Sentiment"] == "Negative"
    ).sum()

    positive = (
        history["Predicted_Sentiment"] == "Positive"
    ).sum()

    brands = history["Brand"].nunique()

    st.markdown("### Customer intelligence at a glance")

    a, b, c, d = st.columns(4)

    with a:
        metric_card("REVIEWS ANALYSED", f"{total:,}", "Historical dataset")

    with b:
        metric_card("NEGATIVE PREDICTIONS", f"{negative:,}",
                    "Historical model output")

    with c:
        metric_card("POSITIVE PREDICTIONS", f"{positive:,}",
                    "Historical model output")

    with d:
        metric_card("BRANDS COVERED", brands, "Dataset coverage")

    st.markdown("### Explore the platform")

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="feature-card">
            <h3>01 | Customer Voice</h3>
            <p>Analyse individual customer comments and
            understand their concerns.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="feature-card">
            <h3>02 | Research Lab</h3>
            <p>Explore dataset preparation, model training
            and evaluation.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="feature-card">
            <h3>03 | Business Insights</h3>
            <p>Explore historical trends, competitor patterns
            and strategic priorities.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Historical sentiment")

    sentiment_counts = (
        history["Predicted_Sentiment"]
        .value_counts()
        .reset_index()
    )

    sentiment_counts.columns = ["Sentiment", "Reviews"]

    fig = px.pie(
        sentiment_counts,
        names="Sentiment",
        values="Reviews",
        hole=.55,
        color="Sentiment",
        color_discrete_map={
            "Positive": "#36B98A",
            "Negative": "#E66B79",
            "Neutral": "#E9B44C"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Historical values represent model predictions, "
        "not verified market-wide customer satisfaction."
    )


# ==================================================
# PAGE 2: CUSTOMER ANALYZER
# ==================================================

elif page == "Customer Analyzer":

    st.markdown('<div class="section-tag">LIVE CUSTOMER INTELLIGENCE</div>',
                unsafe_allow_html=True)

    st.title("What is the customer saying?")
    st.write(
        "Paste a customer comment. Our prototype will identify "
        "its primary pain point, sentiment and preliminary action priority."
    )

    review = st.text_area(
        "Customer feedback",
        height=180,
        placeholder=(
            "Example: I purchased the Ola S1 Pro because of its "
            "impressive range. However, the battery performance "
            "has reduced, and the service centre has not resolved "
            "my complaint..."
        )
    )

    if st.button("Analyse Customer Review", use_container_width=True):

        if not review.strip():
            st.warning("Please enter a customer review.")

        else:
            aspect = aspect_model.predict([review])[0]
            sentiment = sentiment_model.predict([review])[0]

            priority, score = priority_result(
                aspect, sentiment, review
            )

            st.session_state["analysis"] = {
                "Review": review,
                "Aspect": aspect,
                "Sentiment": sentiment,
                "Priority": priority,
                "Score": score,
                "Date": datetime.now().strftime(
                    "%d %b %Y, %I:%M %p"
                )
            }

    if "analysis" in st.session_state:

        result = st.session_state["analysis"]

        st.divider()
        st.markdown("### Analysis results")

        a, b, c = st.columns(3)

        with a:
            metric_card("PRIMARY PAIN POINT",
                        result["Aspect"], "Predicted category")

        with b:
            metric_card("SENTIMENT",
                        result["Sentiment"], "Predicted sentiment")

        with c:
            metric_card("ACTION PRIORITY",
                        result["Priority"], "Preliminary screening")

        st.markdown("### Customer comment")

        st.info(result["Review"])

        st.markdown("### Recommended business action")

        st.write(recommendation(result["Aspect"]))

        st.markdown("### Priority explanation")

        if result["Priority"] == "Critical":
            st.error(
                "Potential safety-related language detected. "
                "Escalate through the official safety process."
            )
        elif result["Priority"] == "High":
            st.warning(
                "This complaint deserves prompt investigation."
            )
        elif result["Priority"] == "Medium":
            st.info(
                "Review the complaint and assess whether similar "
                "issues are recurring."
            )
        else:
            st.success(
                "No high-priority complaint was identified by "
                "the preliminary screening rules."
            )

        st.markdown("### Scooter model reference")

        st.caption(
            "Select the model mentioned by the customer. "
            "The current text models do not reliably identify "
            "the exact scooter variant automatically."
        )

        model = st.selectbox(
            "Select scooter model",
            [
                "Not specified",
                "Ola S1 Pro",
                "Ola S1 Pro+",
                "Ola S1 X",
                "Ola S1 X+"
            ]
        )

        if model != "Not specified":

            st.write(f"Selected model: **{model}**")

            product_image = st.file_uploader(
                "Upload the correct model image (optional)",
                type=["jpg", "jpeg", "png"],
                key="product_image"
            )

            if product_image:
                st.image(
                    product_image,
                    caption=model,
                    use_container_width=True
                )

        st.caption(
            "Priority is a rule-based screening indicator, not "
            "a validated severity or safety assessment. "
            "Human review is required."
        )

        if st.button("Clear analysis"):
            del st.session_state["analysis"]
            st.rerun()


# ==================================================
# PAGE 3: PAIN POINTS
# ==================================================

elif page == "Pain Points":

    st.markdown('<div class="section-tag">PRODUCT EXPERIENCE</div>',
                unsafe_allow_html=True)

    st.title("Where are customers experiencing friction?")
    st.write(
        "Explore predicted issue volume and negative sentiment rates."
    )

    df = history[
        history["Predicted_Aspect"]
        != "Other/Not about scooter"
    ].copy()

    summary = df.groupby("Predicted_Aspect").agg(
        Total=("Predicted_Aspect", "count"),
        Negative=(
            "Predicted_Sentiment",
            lambda x: (x == "Negative").sum()
        )
    ).reset_index()

    summary["Negative Rate (%)"] = (
        summary["Negative"] / summary["Total"] * 100
    ).round(1)

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            summary,
            x="Predicted_Aspect",
            y="Total",
            title="Issue volume",
            color="Total",
            color_continuous_scale="Blues"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            summary,
            x="Predicted_Aspect",
            y="Negative Rate (%)",
            title="Negative prediction rate",
            color="Negative Rate (%)",
            color_continuous_scale="OrRd"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Issue comparison")

    st.dataframe(summary, use_container_width=True)

    st.caption(
        "These are exploratory model predictions. "
        "They should not be interpreted as independently verified findings."
    )


# ==================================================
# PAGE 4: CUSTOMER INSIGHTS
# ==================================================

elif page == "Customer Insights":

    st.markdown('<div class="section-tag">HISTORICAL CUSTOMER VOICE</div>',
                unsafe_allow_html=True)

    st.title("Understand the historical customer experience")

    df = history.copy()

    if "Brand" in df.columns:

        brands = sorted(df["Brand"].dropna().unique())

        selected = st.multiselect(
            "Filter brands",
            brands,
            default=[]
        )

        if selected:
            df = df[df["Brand"].isin(selected)]

    if "Predicted_Aspect" in df.columns:

        aspects = sorted(df["Predicted_Aspect"].dropna().unique())

        selected_aspects = st.multiselect(
            "Filter pain points",
            aspects,
            default=[]
        )

        if selected_aspects:
            df = df[
                df["Predicted_Aspect"].isin(selected_aspects)
            ]

    st.write(f"**{len(df):,} historical records selected**")

    st.dataframe(df, use_container_width=True)

    st.download_button(
        "Download filtered results",
        df.to_csv(index=False).encode("utf-8"),
        "Ola_Historical_Insights.csv",
        "text/csv"
    )

    st.caption(
        "The existing prediction CSV does not include original review text. "
        "We will add the original review comments in a later data integration step."
    )


# ==================================================
# PAGE 5: COMPETITORS
# ==================================================

elif page == "Competitors":

    st.markdown('<div class="section-tag">MARKET INTELLIGENCE</div>',
                unsafe_allow_html=True)

    st.title("How does Ola compare with competitors?")

    if "Brand" not in history.columns:
        st.warning("Brand data is unavailable.")

    else:

        competitor = history.groupby("Brand").agg(
            Reviews=("Brand", "count"),
            Negative=(
                "Predicted_Sentiment",
                lambda x: (x == "Negative").sum()
            ),
            Positive=(
                "Predicted_Sentiment",
                lambda x: (x == "Positive").sum()
            )
        ).reset_index()

        competitor["Negative Share (%)"] = (
            competitor["Negative"] / competitor["Reviews"] * 100
        ).round(1)

        fig = px.bar(
            competitor,
            x="Brand",
            y="Negative Share (%)",
            color="Negative Share (%)",
            color_continuous_scale="RdYlGn_r",
            title="Predicted negative share by brand"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(competitor, use_container_width=True)

        st.warning(
            "Different brands may have different sample sizes "
            "and review sources. This is not a representative "
            "market-wide satisfaction ranking."
        )


# ==================================================
# PAGE 6: RESEARCH LAB
# ==================================================

elif page == "Research Lab":

    st.markdown('<div class="section-tag">MODEL DEVELOPMENT</div>',
                unsafe_allow_html=True)

    st.title("Inside the Research Lab")

    st.write(
        "The analytical workflow used to develop the customer "
        "review classification prototype."
    )

    stages = [
        ("01", "Data collection",
         "1,910 records covering seven brands."),

        ("02", "Label preparation",
         "300 selected records with AI-assisted draft labels."),

        ("03", "Text preprocessing",
         "TF-IDF vectorisation with unigram and bigram features."),

        ("04", "Model development",
         "LinearSVC for aspect classification and Logistic Regression for sentiment."),

        ("05", "Model evaluation",
         "Group-aware train/test split to reduce group leakage."),

        ("06", "Prediction",
         "Models applied to the historical dataset.")
    ]

    for number, title, description in stages:

        st.markdown(f"""
        <div class="feature-card" style="margin-bottom:12px;">
            <div class="section-tag">STAGE {number}</div>
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Model performance")

    metrics = pd.DataFrame([
        ["Aspect", "LinearSVC", 0.477, 0.442, 0.427],
        ["Aspect", "Logistic Regression", 0.440, 0.397, 0.384],
        ["Sentiment", "LinearSVC", 0.881, 0.605, 0.586],
        ["Sentiment", "Logistic Regression", 0.881, 0.605, 0.590]
    ], columns=[
        "Task", "Model", "Accuracy", "Macro Recall", "Macro F1"
    ])

    st.dataframe(metrics, use_container_width=True)

    st.markdown("### Research limitations")

    st.warning(
        "The models were evaluated against AI-assisted draft labels, "
        "not independent human-verified gold-standard annotations."
    )

    st.write("""
    - Neutral sentiment had very few test examples.
    - Software/App had limited training examples.
    - Human validation is needed.
    - The predictions are exploratory.
    - Model performance does not establish real-world accuracy.
    """)


# ==================================================
# PAGE 7: RECOMMENDATIONS
# ==================================================

elif page == "Recommendations":

    st.markdown('<div class="section-tag">BUSINESS ACTION</div>',
                unsafe_allow_html=True)

    st.title("From customer feedback to business priorities")

    actions = [
        (
            "01",
            "Service experience",
            "Investigate service turnaround time, complaint resolution and repeat visits.",
            "Service"
        ),
        (
            "02",
            "Range and battery",
            "Study real-world range expectations, charging and battery performance.",
            "Range/Battery"
        ),
        (
            "03",
            "Product reliability",
            "Investigate recurring component and quality concerns.",
            "Build/Reliability"
        ),
        (
            "04",
            "Connected experience",
            "Study software bugs, app stability and connectivity issues.",
            "Software/App"
        ),
        (
            "05",
            "Value perception",
            "Understand pricing, ownership costs and perceived value.",
            "Price/Value"
        )
    ]

    for number, title, description, aspect in actions:

        st.markdown(f"""
        <div class="feature-card" style="margin-bottom:14px;">
            <div class="section-tag">PRIORITY AREA {number}</div>
            <h3>{title}</h3>
            <p>{description}</p>
            <span style="color:#318CE7;font-weight:700;">
                Related category: {aspect}
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "These are areas for further investigation based on "
        "exploratory predictions, not confirmed product defects."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div style="text-align:center;padding:20px;color:#8A98A8;">
    <b style="color:#183B56;">VOLT AI</b><br>
    Customer Intelligence Platform | Group 9<br>
    Marketing Analytics Using AI<br>
    <span style="font-size:11px;">
    Academic prototype · Model predictions require human validation
    </span>
</div>
""", unsafe_allow_html=True)
