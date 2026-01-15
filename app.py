import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Klasyfikator Spamu", page_icon="📧", layout="wide")


@st.cache_resource
def load_models():
    with open('trained_models.pkl', 'rb') as f:
        models = pickle.load(f)
    return models


@st.cache_resource
def load_vectorizer():
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return vectorizer


@st.cache_resource
def load_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/wordnet')
    except:
        nltk.download('punkt')
        nltk.download('stopwords')
        nltk.download('wordnet')
        nltk.download('omw-1.4')


load_nltk_data()
models = load_models()
vectorizer = load_vectorizer()

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)


st.title("📧 Klasyfikator Spamu - NLP")
st.markdown("---")

menu = st.sidebar.selectbox(
    "Menu",
    ["🏠 Strona główna", "🔍 Klasyfikator", "📊 Analiza modelu", "💡 Przykłady"]
)

if menu == "🏠 Strona główna":
    st.header("Witaj w Klasyfikatorze Spamu!")

    st.subheader("📖 Opis projektu")
    st.write("""
    Aplikacja wykorzystuje techniki przetwarzania języka naturalnego (NLP) i uczenia maszynowego 
    do automatycznego wykrywania wiadomości spamowych.
    """)

    st.subheader("📊 Informacje o zbiorze danych")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Liczba próbek", "5796")
    with col2:
        st.metric("SPAM", "32.71%")
    with col3:
        st.metric("HAM", "67.29%")

    st.subheader("🛠️ Użyte techniki")
    st.write("""
    **Preprocessing:**
    - Czyszczenie tekstu
    - Tokenizacja
    - Usunięcie stop words
    - Lematyzacja

    **Wektoryzacja:**
    - TF-IDF (3000 features, 1-2 gramy)

    **Modele:**
    - Naive Bayes
    - Logistic Regression
    - Support Vector Machine (SVM)
    """)

elif menu == "🔍 Klasyfikator":
    st.header("Klasyfikator wiadomości")

    model_choice = st.selectbox(
        "Wybierz model:",
        ["SVM", "Logistic Regression", "Naive Bayes", "Logistic Regression (Tuned)"]
    )

    user_input = st.text_area(
        "Wprowadź treść wiadomości:",
        height=150,
        placeholder="Wpisz lub wklej treść wiadomości email..."
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        classify_button = st.button("🔍 Klasyfikuj", type="primary")

    if classify_button and user_input:
        with st.spinner("Przetwarzanie..."):
            processed_text = preprocess_text(user_input)
            vectorized = vectorizer.transform([processed_text]).toarray()

            model = models[model_choice]
            prediction = model.predict(vectorized)[0]
            probabilities = model.predict_proba(vectorized)[0]

            st.markdown("---")

            if prediction == 1:
                st.error("🚨 **SPAM**")
            else:
                st.success("✅ **HAM (Nie spam)**")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Prawdopodobieństwa")
                st.write(f"**HAM:** {probabilities[0] * 100:.2f}%")
                st.write(f"**SPAM:** {probabilities[1] * 100:.2f}%")

            with col2:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.bar(['HAM', 'SPAM'], probabilities, color=['green', 'red'], alpha=0.7)
                ax.set_ylabel('Prawdopodobieństwo')
                ax.set_ylim([0, 1])
                ax.set_title('Rozkład prawdopodobieństw')
                for i, v in enumerate(probabilities):
                    ax.text(i, v + 0.02, f'{v * 100:.1f}%', ha='center', va='bottom')
                st.pyplot(fig)

elif menu == "📊 Analiza modelu":
    st.header("Analiza i porównanie modeli")

    results_df = pd.read_csv('model_results.csv')

    st.subheader("📈 Metryki modeli")
    st.dataframe(results_df, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Porównanie F1-Score")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(results_df['Model'], results_df['F1-Score'], color='steelblue')
        ax.set_xlabel('F1-Score')
        ax.set_xlim([0.96, 1.0])
        st.pyplot(fig)

    with col2:
        st.subheader("Wszystkie metryki")
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(results_df))
        width = 0.2
        ax.bar(x - width * 1.5, results_df['Accuracy'], width, label='Accuracy', alpha=0.8)
        ax.bar(x - width * 0.5, results_df['Precision'], width, label='Precision', alpha=0.8)
        ax.bar(x + width * 0.5, results_df['Recall'], width, label='Recall', alpha=0.8)
        ax.bar(x + width * 1.5, results_df['F1-Score'], width, label='F1-Score', alpha=0.8)
        ax.set_ylabel('Wynik')
        ax.set_xticks(x)
        ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0.96, 1.0])
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("🎯 Confusion Matrices")
    st.image('confusion_matrices.png', use_container_width=True)

    st.subheader("📄 Classification Report - Najlepszy Model (SVM)")

    report_dict = {
        '': ['HAM', 'SPAM', '', 'accuracy', 'macro avg', 'weighted avg'],
        'precision': [0.99, 0.99, '', '', 0.99, 0.99],
        'recall': [1.00, 0.98, '', '', 0.99, 0.99],
        'f1-score': [0.99, 0.99, '', 0.99, 0.99, 0.99],
        'support': [781, 379, '', 1160, 1160, 1160]
    }

    report_df = pd.DataFrame(report_dict)
    st.dataframe(report_df, use_container_width=True, hide_index=True)

elif menu == "💡 Przykłady":
    st.header("Przykłady demonstracyjne")

    spam_examples = [
        "URGENT! You have won a $1000 Walmart gift card. Click here to claim now!",
        "Congratulations! You've been selected for a FREE iPhone. Act now!",
        "Make money fast! Work from home and earn $5000 per week!"
    ]

    ham_examples = [
        "Hi John, can we schedule a meeting for tomorrow at 2pm?",
        "As promised, I'm sending the project report from our last meeting. I'd appreciate your thoughts when you have a moment.",
        "Thanks for your email. I'll get back to you by end of day."
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🚨 Przykłady SPAM")
        for i, example in enumerate(spam_examples, 1):
            if st.button(f"Załaduj SPAM #{i}", key=f"spam_{i}"):
                st.session_state['example_text'] = example

    with col2:
        st.subheader("✅ Przykłady HAM")
        for i, example in enumerate(ham_examples, 1):
            if st.button(f"Załaduj HAM #{i}", key=f"ham_{i}"):
                st.session_state['example_text'] = example

    if 'example_text' in st.session_state:
        st.markdown("---")
        st.subheader("Wybrany przykład:")
        st.text_area("", st.session_state['example_text'], height=100, disabled=True)

        if st.button("🔍 Klasyfikuj ten przykład"):
            processed_text = preprocess_text(st.session_state['example_text'])
            vectorized = vectorizer.transform([processed_text]).toarray()

            model = models['SVM']
            prediction = model.predict(vectorized)[0]
            probabilities = model.predict_proba(vectorized)[0]

            if prediction == 1:
                st.error("🚨 **Wynik: SPAM**")
            else:
                st.success("✅ **Wynik: HAM**")

            st.write(f"HAM: {probabilities[0] * 100:.2f}% | SPAM: {probabilities[1] * 100:.2f}%")

st.sidebar.markdown("---")
st.sidebar.info("Projekt: Klasyfikator Spamu NLP")