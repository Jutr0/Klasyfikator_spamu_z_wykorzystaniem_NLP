import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

df = pd.read_csv('spam_NLP.csv', encoding='utf-8')
df.rename(columns={'CATEGORY': 'label', 'MESSAGE': 'text'}, inplace=True)
df['label'] = df['label'].map({1: 'spam', 0: 'ham'})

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


print("Przykłady preprocessingu:")
print("=" * 80)

for i in range(3):
    original = df['text'].iloc[i]
    processed = preprocess_text(original)
    print(f"\nPrzykład {i + 1} ({df['label'].iloc[i]}):")
    print(f"ORYGINALNY: {original[:150]}...")
    print(f"PRZETWORZONY: {processed[:150]}...")
    print("-" * 80)

print("\nPrzetwarzanie całego zbioru danych...")
df['text_processed'] = df['text'].apply(preprocess_text)

print(f"\nStatystyki po preprocessingu:")
print(f"Średnia długość przed: {df['text'].apply(len).mean():.2f}")
print(f"Średnia długość po: {df['text_processed'].apply(len).mean():.2f}")

df.to_csv('spam_preprocessed.csv', index=False, encoding='utf-8')
print("\nDane zapisane do 'spam_preprocessed.csv'")