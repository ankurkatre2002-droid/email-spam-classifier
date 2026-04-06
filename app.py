import streamlit as st
import pickle
import os
from src.preprocess import transform_text

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# ── Load model & vectorizer ───────────────────────────────────
@st.cache_resource
def load_artifacts():
    model_path = os.path.join("models", "model.pkl")
    tfidf_path = os.path.join("models", "vectorizer.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(tfidf_path, "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf

model, tfidf = load_artifacts()

# ── UI ────────────────────────────────────────────────────────
st.title("📧 Email Spam Classifier")
st.markdown("Enter the email/SMS text below to check if it is **Spam** or **Not Spam**.")

input_text = st.text_area("✉️ Paste your message here", height=180, placeholder="Type or paste an email/SMS...")

if st.button("🔍 Check"):
    if not input_text.strip():
        st.warning("Please enter some text before clicking Check.")
    else:
        transformed = transform_text(input_text)
        vector = tfidf.transform([transformed]).toarray()
        result = model.predict(vector)[0]

        if result == 1:
            st.error("🚨 This message is **SPAM**")
        else:
            st.success("✅ This message is **NOT SPAM**")

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small>Built with Multinomial Naive Bayes + TF-IDF | Dataset: UCI SMS Spam Collection</small>",
    unsafe_allow_html=True
)
