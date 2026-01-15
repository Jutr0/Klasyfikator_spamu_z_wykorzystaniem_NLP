import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('spam_preprocessed.csv', encoding='utf-8')

print("="*80)
print("WEKTORYZACJA TEKSTÓW")
print("="*80)

count_vectorizer = CountVectorizer(max_features=3000, ngram_range=(1, 2))
X_count = count_vectorizer.fit_transform(df['text_processed'])

print("\n1. COUNT VECTORIZER (Bag of Words)")
print(f"   Wymiarowość: {X_count.shape}")
print(f"   Liczba dokumentów: {X_count.shape[0]}")
print(f"   Liczba features: {X_count.shape[1]}")
print(f"   Gęstość macierzy: {(X_count.nnz / (X_count.shape[0] * X_count.shape[1])) * 100:.2f}%")

tfidf_vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, max_df=0.95)
X_tfidf = tfidf_vectorizer.fit_transform(df['text_processed'])

print("\n2. TF-IDF VECTORIZER")
print(f"   Wymiarowość: {X_tfidf.shape}")
print(f"   Liczba dokumentów: {X_tfidf.shape[0]}")
print(f"   Liczba features: {X_tfidf.shape[1]}")
print(f"   Gęstość macierzy: {(X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])) * 100:.2f}%")

print("\n" + "="*80)
print("NAJWAŻNIEJSZE SŁOWA DLA KAŻDEJ KLASY (TF-IDF)")
print("="*80)

feature_names = tfidf_vectorizer.get_feature_names_out()

spam_indices = df[df['label'] == 'spam'].index
ham_indices = df[df['label'] == 'ham'].index

spam_tfidf = X_tfidf[spam_indices].mean(axis=0).A1
ham_tfidf = X_tfidf[ham_indices].mean(axis=0).A1

top_spam_indices = spam_tfidf.argsort()[-20:][::-1]
top_ham_indices = ham_tfidf.argsort()[-20:][::-1]

print("\nTOP 20 słów dla SPAM:")
for i, idx in enumerate(top_spam_indices, 1):
    print(f"{i:2d}. {feature_names[idx]:30s} (TF-IDF: {spam_tfidf[idx]:.4f})")

print("\nTOP 20 słów dla HAM:")
for i, idx in enumerate(top_ham_indices, 1):
    print(f"{i:2d}. {feature_names[idx]:30s} (TF-IDF: {ham_tfidf[idx]:.4f})")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

top_spam_words = [feature_names[i] for i in top_spam_indices[:15]]
top_spam_scores = [spam_tfidf[i] for i in top_spam_indices[:15]]
axes[0].barh(top_spam_words, top_spam_scores, color='red', alpha=0.7)
axes[0].set_xlabel('Średnie TF-IDF')
axes[0].set_title('TOP 15 cech dla SPAM')
axes[0].invert_yaxis()

top_ham_words = [feature_names[i] for i in top_ham_indices[:15]]
top_ham_scores = [ham_tfidf[i] for i in top_ham_indices[:15]]
axes[1].barh(top_ham_words, top_ham_scores, color='green', alpha=0.7)
axes[1].set_xlabel('Średnie TF-IDF')
axes[1].set_title('TOP 15 cech dla HAM')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('wektoryzacja_top_features.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nWykres zapisany jako 'wektoryzacja_top_features.png'")

np.save('X_count.npy', X_count.toarray())
np.save('X_tfidf.npy', X_tfidf.toarray())
df[['label']].to_csv('labels.csv', index=False)

import pickle
with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)

print("\nDane wektoryzowane zapisane:")
print("  - X_count.npy")
print("  - X_tfidf.npy")
print("  - labels.csv")
print("  - tfidf_vectorizer.pkl")