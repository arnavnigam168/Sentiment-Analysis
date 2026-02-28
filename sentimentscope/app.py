"""
SentimentScope – AI Text Emotion Analyzer
=========================================
Streamlit web app for sentiment analysis.
Run with: streamlit run app.py

IMPORTANT: Run train_model.py first to create model.pkl and vectorizer.pkl
"""

import pickle
import streamlit as st

# Page config - must be first Streamlit command
st.set_page_config(
    page_title="SentimentScope – AI Text Emotion Analyzer",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a clean, modern, classy look
st.markdown("""
<style>
    /* Import a clean font */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    
    /* Main container - centered and clean */
    .main .block-container {
        max-width: 700px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Title styling - elegant and modern */
    h1 {
        font-family: 'DM Sans', sans-serif;
        font-weight: 700;
        font-size: 2.2rem;
        text-align: center;
        color: #1a1a2e;
        margin-bottom: 0.5rem;
    }
    
    /* Subtitle */
    .subtitle {
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        color: #64748b;
        text-align: center;
        margin-bottom: 2rem;
        line-height: 1.5;
    }
    
    /* Text area styling */
    .stTextArea textarea {
        font-size: 1rem;
        border-radius: 12px;
        border: 2px solid #e2e8f0;
    }
    
    /* Custom button - stylish */
    .stButton > button {
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
        font-size: 1.1rem;
        width: 100%;
        padding: 0.75rem 2rem;
        border-radius: 12px;
        border: none;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5);
    }
    
    /* Result boxes - colored by sentiment */
    .result-positive {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid #059669;
        font-size: 1.2rem;
        font-weight: 600;
        color: #065f46;
        margin: 1rem 0;
    }
    
    .result-negative {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid #dc2626;
        font-size: 1.2rem;
        font-weight: 600;
        color: #991b1b;
        margin: 1rem 0;
    }
    
    .result-neutral {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%);
        border-left: 4px solid #64748b;
        font-size: 1.2rem;
        font-weight: 600;
        color: #475569;
        margin: 1rem 0;
    }
    
    /* Info section styling */
    .info-box {
        padding: 1rem 1.25rem;
        border-radius: 10px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        margin: 0.5rem 0;
        font-size: 0.95rem;
        color: #475569;
    }
    
    .info-title {
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """
    Load the trained model, vectorizer, and metadata from pickle files.
    Uses cache so we only load once when the app starts.
    """
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        try:
            with open('model_metadata.pkl', 'rb') as f:
                metadata = pickle.load(f)
        except FileNotFoundError:
            metadata = {'accuracy': None}
        return model, vectorizer, metadata
    except FileNotFoundError:
        return None, None, {}


def predict_sentiment(text, model, vectorizer):
    """
    HOW PREDICTION WORKS:
    1. The input text is transformed using the SAME TF-IDF vectorizer used in training
    2. The model calculates probability for each class (positive, negative, neutral)
    3. Returns the class with highest probability
    """
    # Transform text to TF-IDF features (same format as training data)
    text_tfidf = vectorizer.transform([text])
    # Predict sentiment
    prediction = model.predict(text_tfidf)[0]
    return prediction


def main():
    # ---- Header Section ----
    st.markdown("# SentimentScope – AI Text Emotion Analyzer")
    st.markdown(
        '<p class="subtitle">Enter any text below and discover its emotional tone. '
        'Powered by TF-IDF and Naive Bayes — running entirely on your machine.</p>',
        unsafe_allow_html=True
    )

    # ---- Load Model ----
    model, vectorizer, metadata = load_model()
    if model is None or vectorizer is None:
        st.error(
            "⚠️ **Model not found!** Please run `train_model.py` first to create the model. "
            "Open a terminal and run: `python train_model.py`"
        )
        st.stop()

    # ---- Main Input ----
    user_input = st.text_area(
        "Enter your text here",
        placeholder="e.g., I absolutely love this product! It exceeded all my expectations...",
        height=150,
        label_visibility="collapsed"
    )

    # Analyze button
    if st.button("🔍 Analyze Sentiment", use_container_width=True):
        # Handle empty input
        if not user_input or not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            # Get prediction
            sentiment = predict_sentiment(user_input.strip(), model, vectorizer)

            # Map sentiment to emoji and CSS class
            sentiment_display = {
                'positive': ('😊 Positive', 'result-positive'),
                'negative': ('😡 Negative', 'result-negative'),
                'neutral': ('😐 Neutral', 'result-neutral'),
            }
            label, css_class = sentiment_display.get(sentiment, ('Unknown', 'result-neutral'))

            # Show colored result
            st.markdown(f'<div class="{css_class}">Sentiment: {label}</div>', unsafe_allow_html=True)

    # ---- Info Section ----
    st.markdown("---")
    st.markdown("### 📊 About This Model")

    # Model accuracy - loaded from metadata saved during training
    accuracy = metadata.get('accuracy') if metadata else None
    accuracy_text = f"{accuracy:.1%}" if accuracy is not None else "N/A (run train_model.py)"
    st.markdown(
        f'<div class="info-box">'
        f'<span class="info-title">Model Accuracy</span>'
        f'<strong>{accuracy_text}</strong> — Percentage of correct predictions on the test set. '
        f'Higher is better. Run <code>train_model.py</code> to retrain and update.'
        f'</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="info-box">'
        '<span class="info-title">How It Works</span>'
        '1. <strong>TF-IDF</strong> converts your text into numbers by measuring word importance. '
        '2. <strong>Naive Bayes</strong> uses these numbers to predict sentiment based on patterns learned from 500+ examples. '
        '3. The model outputs the most likely sentiment (Positive, Negative, or Neutral).'
        '</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
