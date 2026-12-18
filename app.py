
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from io import BytesIO

st.set_page_config(
    page_title="Ola Customer Voice Analyzer",
    page_icon="📊",
    layout="wide"
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_models():
    aspect_model = joblib.load(BASE_DIR / "ola_aspect_model.pkl")
    sentiment_model = joblib.load(BASE_DIR / "ola_sentiment_model.pkl")
    return aspect_model, sentiment_model

aspect_model, sentiment_model = load_models()

st.title("Ola Electric | Customer Voice Analyzer")
st.caption("AI-assisted customer review analysis and pain-point detection")

st.info(
    "Upload customer reviews in CSV or Excel format. "
    "The application will predict the pain point and sentiment for each review."
)

uploaded_file = st.file_uploader(
    "Upload your customer review file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        if df.empty:
            st.error("The uploaded file is empty.")
            st.stop()

        st.success(f"Successfully uploaded {len(df)} records.")

        st.subheader("Preview of uploaded reviews")
        st.dataframe(df.head(5), use_container_width=True)

        possible_columns = [
            "Text", "text", "Review", "review",
            "Review_Text", "review_text",
            "Comment", "comment", "Customer_Review"
        ]

        detected_column = next(
            (col for col in possible_columns if col in df.columns),
            df.columns[0]
        )

        review_column = st.selectbox(
            "Select the column containing customer reviews",
            options=list(df.columns),
            index=list(df.columns).index(detected_column)
        )

        if st.button("Analyse Customer Reviews", type="primary"):

            reviews = df[review_column].fillna("").astype(str)

            valid_mask = reviews.str.strip().ne("")

            if not valid_mask.any():
                st.error("No valid customer reviews were found.")
                st.stop()

            results = df.loc[valid_mask].copy()
            review_text = reviews.loc[valid_mask]

            results["Predicted_Aspect"] = aspect_model.predict(review_text)
            results["Predicted_Sentiment"] = sentiment_model.predict(review_text)

            st.subheader("Analysis Overview")

            total = len(results)
            negative = (results["Predicted_Sentiment"] == "Negative").sum()
            negative_percentage = negative / total * 100

            c1, c2, c3 = st.columns(3)

            c1.metric("Reviews Analysed", total)
            c2.metric("Negative Reviews", negative)
            c3.metric("Negative Review Share", f"{negative_percentage:.1f}%")

            st.divider()

            left, right = st.columns(2)

            with left:
                st.subheader("Customer Pain Points")
                aspect_counts = results["Predicted_Aspect"].value_counts()
                fig1 = px.bar(
                    x=aspect_counts.index,
                    y=aspect_counts.values,
                    labels={"x": "Pain Point", "y": "Number of Reviews"},
                    title="Reviews by Pain Point"
                )
                st.plotly_chart(fig1, use_container_width=True)

            with right:
                st.subheader("Customer Sentiment")
                sentiment_counts = results["Predicted_Sentiment"].value_counts()
                fig2 = px.pie(
                    names=sentiment_counts.index,
                    values=sentiment_counts.values,
                    title="Sentiment Distribution",
                    hole=0.4
                )
                st.plotly_chart(fig2, use_container_width=True)

            st.subheader("Negative Reviews by Pain Point")

            negative_results = results[
                results["Predicted_Sentiment"] == "Negative"
            ]

            negative_aspects = negative_results[
                "Predicted_Aspect"
            ].value_counts()

            fig3 = px.bar(
                x=negative_aspects.index,
                y=negative_aspects.values,
                labels={"x": "Pain Point", "y": "Negative Reviews"},
                title="Which Issues Generate Negative Sentiment?"
            )
            st.plotly_chart(fig3, use_container_width=True)

            st.subheader("Detailed Review Analysis")
            st.dataframe(results, use_container_width=True)

            output = BytesIO()

            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                results.to_excel(
                    writer,
                    index=False,
                    sheet_name="Analysed Reviews"
                )

            st.download_button(
                label="Download Analysed Reviews (Excel)",
                data=output.getvalue(),
                file_name="Ola_Customer_Review_Analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

            st.caption(
                "Research note: Predictions are generated by prototype "
                "models trained on AI-assisted draft labels. Human validation "
                "is required before making business decisions."
            )

    except Exception as e:
        st.error(f"Something went wrong: {e}")

else:
    st.write("👆 Upload a customer review file to begin.")
