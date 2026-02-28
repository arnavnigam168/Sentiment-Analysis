# SentimentScope – AI Sentiment Analysis System

A beginner-friendly, locally-run sentiment analysis web app that predicts whether text is **Positive**, **Negative**, or **Neutral**.

---

## 📋 Requirements

- Python 3.8+
- No API keys or external APIs — everything runs locally

---

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
cd sentimentscope
pip install -r requirements.txt
```

### Step 2: Train the Model

```bash
python train_model.py
```

This creates:
- `model.pkl` — Trained Naive Bayes classifier
- `vectorizer.pkl` — TF-IDF vectorizer
- `model_metadata.pkl` — Model accuracy and metadata

### Step 3: Run the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
sentimentscope/
├── train_model.py      # Training script (run first)
├── app.py              # Streamlit web app
├── model.pkl           # Saved model (created by train_model.py)
├── vectorizer.pkl      # Saved vectorizer (created by train_model.py)
├── model_metadata.pkl  # Accuracy info (created by train_model.py)
├── requirements.txt
└── README.md
```

---

## 🎯 How to Use

1. Enter any text in the input box (e.g., "I love this product!")
2. Click **Analyze Sentiment**
3. See the result:
   - **Green** → Positive
   - **Red** → Negative
   - **Gray** → Neutral

---

## 📚 Short Viva / Presentation Explanation

### What is SentimentScope?
SentimentScope is an AI system that analyzes text and predicts emotional tone: positive, negative, or neutral. It uses a TF-IDF vectorizer and Multinomial Naive Bayes classifier, running entirely on your machine with no external APIs.

### What is TF-IDF?
**TF-IDF** (Term Frequency – Inverse Document Frequency) converts text into numbers. It gives higher weight to words that are important in a document but rare across all documents. For example, "love" in a positive review gets a high score, while common words like "the" get a low score. This lets the model "understand" text mathematically.

### Why Naive Bayes for text?
Naive Bayes works well for text because:
1. It handles many features (words) efficiently
2. It assumes words are independent — a simplification that works for bag-of-words
3. It needs little training data
4. It outputs probabilities, not just labels

### How does prediction work?
1. User enters text → 2. TF-IDF converts text to numbers → 3. The model calculates probability for each class (positive/negative/neutral) → 4. The class with highest probability is returned.

### What is accuracy?
**Accuracy** = (Correct predictions) ÷ (Total predictions). If the model gets 95 out of 100 right, accuracy is 95%. We use an 80/20 train/test split so we measure performance on unseen data.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python |
| ML Library | scikit-learn |
| Text Features | TF-IDF Vectorizer |
| Classifier | Multinomial Naive Bayes |
| UI | Streamlit |
| Data | pandas |

---

*Built for beginners. No APIs. No keys. Runs locally.*
