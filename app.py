import os
import re

import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered",
)


@st.cache_resource
def ensure_nltk_resources():
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/wordnet", "wordnet"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


ensure_nltk_resources()

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


def preprocessing_text(text: str, method: str = "stem", keep_signals: bool = True) -> str:
    text = str(text).lower()

    if keep_signals:
        text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
        text = re.sub(r"(\$|£|rs\.?|pkr)\s*\d+", " moneytoken ", text)
        text = re.sub(r"\b\d+\b", " numtoken ", text)

    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in STOP_WORDS]

    if method == "stem":
        tokens = [STEMMER.stem(w) for w in tokens]
    elif method == "lemma":
        tokens = [LEMMATIZER.lemmatize(w) for w in tokens]

    return " ".join(tokens)


@st.cache_data
def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "message"]
    df = df.drop_duplicates().reset_index(drop=True)
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


@st.cache_resource
def train_pipeline(csv_path: str, method: str = "stem", keep_signals: bool = True):
    df = load_dataset(csv_path).copy()
    df["clean_message"] = df["message"].apply(
        lambda msg: preprocessing_text(msg, method=method, keep_signals=keep_signals)
    )

    X_train_text, _, y_train, _ = train_test_split(
        df["clean_message"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"],
    )

    vectorizer = TfidfVectorizer(max_features=3000)
    X_train = vectorizer.fit_transform(X_train_text)

    models = {
        "SVM": LinearSVC(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return vectorizer, models


def explain_prediction(message: str, vectorizer, model, method: str, keep_signals: bool, top_k: int = 5):
    cleaned = preprocessing_text(message, method=method, keep_signals=keep_signals)
    features = vectorizer.transform([cleaned])
    prediction = int(model.predict(features)[0])

    if hasattr(model, "decision_function"):
        score_value = float(model.decision_function(features)[0])
        score_label = f"Decision score: {score_value:.3f}"
    elif hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(features)[0][1])
        score_label = f"Spam probability: {proba:.1%}"
    else:
        score_label = ""

    feature_names = vectorizer.get_feature_names_out()
    nonzero_idx = np.where(features.toarray().flatten() > 0)[0]

    if hasattr(model, "coef_"):
        weights = model.coef_[0]
    else:
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]

    contributions = features.multiply(weights).toarray().flatten()
    word_scores = sorted(
        [(feature_names[i], float(contributions[i])) for i in nonzero_idx],
        key=lambda x: x[1],
        reverse=(prediction == 1),
    )[:top_k]

    return cleaned, prediction, score_label, word_scores


SAMPLE_MESSAGES = {
    "Prize Claim (Spam)": "Congratulations! You won a free prize. Call now to claim your reward",
    "Easypaisa Scam (Spam)": "Your Easypaisa account won Rs. 50000! Send CNIC to claim now",
    "Free Internet Link (Spam)": "Click http://bit.ly/free-data to get 50GB free internet today!",
    "Bank OTP Phishing": "URGENT: Your bank ATM card is blocked. Call 0300-1234567 with OTP.",
    "Library Meeting (Ham)": "Hey, are we meeting at the library at 4 pm?",
    "Assignment Notes (Ham)": "Please send me the NLP assignment notes before tonight.",
}


def main():
    st.title("SMS Spam Detection")
    st.caption("Live Message Checker powered by NLTK, TF-IDF, SVM, Logistic Regression, and Naive Bayes.")

    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spam.csv")
    if not os.path.exists(csv_path):
        st.error(f"Dataset not found at `{csv_path}`. Place `spam.csv` in the project directory.")
        st.stop()

    method = "stem"
    keep_signals = True

    with st.spinner("Training models on spam.csv..."):
        vectorizer, models = train_pipeline(csv_path, method, keep_signals)

    selected_model_name = st.selectbox("Classifier", ["SVM", "Logistic Regression", "Naive Bayes"], index=0)

    if "message_input" not in st.session_state:
        st.session_state.message_input = SAMPLE_MESSAGES["Prize Claim (Spam)"]

    st.write("Quick examples:")
    cols = st.columns(3)
    for idx, (label, sample) in enumerate(SAMPLE_MESSAGES.items()):
        if cols[idx % 3].button(label, use_container_width=True):
            st.session_state.message_input = sample

    user_message = st.text_area(
        "Enter SMS message",
        key="message_input",
        height=110,
        placeholder="Type or paste an SMS message here...",
    )

    if st.button("Classify Message", type="primary"):
        if not user_message.strip():
            st.warning("Please enter a message to classify.")
        else:
            model = models[selected_model_name]
            cleaned, prediction, score_label, word_scores = explain_prediction(
                user_message, vectorizer, model, method, keep_signals, top_k=5
            )

            if prediction == 1:
                st.error(f"**SPAM** — {selected_model_name} ({score_label})")
            else:
                st.success(f"**NOT SPAM (Ham)** — {selected_model_name} ({score_label})")

            with st.expander("Preprocessed Text & Word Contributions", expanded=True):
                st.markdown(f"**Cleaned tokens:** `{cleaned or '(empty after preprocessing)'}`")
                if word_scores:
                    contrib_df = pd.DataFrame(word_scores, columns=["Token", "Contribution"])
                    contrib_df["Contribution"] = contrib_df["Contribution"].round(4)
                    st.dataframe(contrib_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No vocabulary tokens matched this message.")


if __name__ == "__main__":
    main()
