import streamlit as st
import joblib
from pathlib import Path
import pandas as pd

st.set_page_config(
    page_title="NeuroNLP | AI Sentiment Studio",
    page_icon="🧠",
    layout="wide"
)

# Load the trained ML model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "sentiment_pipeline.joblib"
    return joblib.load(model_path)

model = load_model()

# CUSTOM CSS
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0b1120, #151b35);
    color: #f1f5f9;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Main heading */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    text-align: center;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #a5b4fc;
    font-size: 16px;
    margin-bottom: 35px;
}

/* Section headings */
h2, h3 {
    color: #c4b5fd !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #6366f1, #9333ea);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton > button:hover {
    border: 1px solid #a78bfa;
    color: white;
    transform: scale(1.02);
}

/* Text area */
.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 12px;
    border: 1px solid #475569;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #cbd5e1;
    font-weight: 600;
}

/* Download button */
.stDownloadButton > button {
    background: #059669;
    color: white;
    border-radius: 10px;
    border: none;
}

</style>
""", unsafe_allow_html=True)

# Application title
import pandas as pd

# Application title
st.markdown("""
<div class="main-title">
    🧠 NeuroNLP
</div>

<div class="subtitle">
    AI-Powered Sentiment Intelligence Studio
    <br>
    Understand emotions behind every review.
</div>
""", unsafe_allow_html=True)

st.success("AI Model Loaded Successfully")

# Create two tabs
tab1, tab2 = st.tabs(["Single Review", "CSV Analysis"])

# TAB 1: Single Review Analysis
with tab1:

    review = st.text_area("Enter your movie review:")

    if st.button("Analyze Sentiment"):

        words = review.strip().split()

        if len(words) == 0:
            st.warning("Please enter a review!")

        elif len(words) < 3:
            st.warning("Please enter at least 3 words!")

        else:
            prediction = model.predict([review])[0]
            probabilities = model.predict_proba([review])[0]
            confidence = max(probabilities) * 100

            if prediction == 1:
                st.success(f"Positive Sentiment 😊 | Confidence: {confidence:.2f}%")
            else:
                st.error(f"Negative Sentiment 😞 | Confidence: {confidence:.2f}%")

# TAB 2: CSV Analysis
with tab2:

    st.header("Batch Sentiment Analysis")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            if df.empty:
                st.error("The uploaded CSV file is empty!")

            elif len(df.columns) == 0:
                st.error("No columns found in the CSV file!")

            else:
                column = st.selectbox(
                    "Select Review Column",
                    df.columns
                )

                if st.button("Analyze CSV"):

                    reviews = df[column].fillna("").astype(str)

                    predictions = []

                    for review in reviews:

                        if len(review.strip().split()) < 3:
                            predictions.append("Invalid Review")

                        else:
                            prediction = model.predict([review])[0]

                            if prediction == 1:
                                predictions.append("Positive")
                            else:
                                predictions.append("Negative")

                    df["Sentiment"] = predictions

                    
                    # Display prediction results
                    st.subheader("Prediction Results")
                    st.dataframe(df)

                    # Count positive and negative reviews
                    counts = df[df["Sentiment"].isin(["Positive", "Negative"])]["Sentiment"].value_counts()

                    # Display sentiment counts
                    st.subheader("Sentiment Distribution")

                    st.write("Positive Reviews:", counts.get("Positive", 0))
                    st.write("Negative Reviews:", counts.get("Negative", 0))

                    # Display bar chart
                    st.bar_chart(counts)

                    # Convert results into CSV
                    csv_data = df.to_csv(index=False).encode("utf-8")

                    # Download button
                    st.download_button(
                        label="Download Results",
                        data=csv_data,
                        file_name="sentiment_results.csv",
                        mime="text/csv"
                    )


        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV file contains no data!")

        except pd.errors.ParserError:
            st.error("Invalid CSV format! Please upload a valid CSV.")
