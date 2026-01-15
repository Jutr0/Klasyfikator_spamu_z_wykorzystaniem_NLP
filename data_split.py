import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

X_count = np.load('X_count.npy')
X_tfidf = np.load('X_tfidf.npy')
labels = pd.read_csv('labels.csv')
y = labels['label'].map({'spam': 1, 'ham': 0}).values

print("="*80)
print("PODZIAŁ DANYCH")
print("="*80)

print(f"\nRozmiar całego zbioru: {len(y)}")
print(f"Rozkład klas:")
print(f"  SPAM: {np.sum(y == 1)} ({np.sum(y == 1)/len(y)*100:.2f}%)")
print(f"  HAM:  {np.sum(y == 0)} ({np.sum(y == 0)/len(y)*100:.2f}%)")

X_count_train, X_count_test, y_train, y_test = train_test_split(
    X_count, y, test_size=0.2, random_state=42, stratify=y
)

X_tfidf_train, X_tfidf_test, _, _ = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "-"*80)
print("ZBIÓR TRENINGOWY (80%)")
print("-"*80)
print(f"Rozmiar: {len(y_train)}")
print(f"Rozkład klas:")
print(f"  SPAM: {np.sum(y_train == 1)} ({np.sum(y_train == 1)/len(y_train)*100:.2f}%)")
print(f"  HAM:  {np.sum(y_train == 0)} ({np.sum(y_train == 0)/len(y_train)*100:.2f}%)")

print("\n" + "-"*80)
print("ZBIÓR TESTOWY (20%)")
print("-"*80)
print(f"Rozmiar: {len(y_test)}")
print(f"Rozkład klas:")
print(f"  SPAM: {np.sum(y_test == 1)} ({np.sum(y_test == 1)/len(y_test)*100:.2f}%)")
print(f"  HAM:  {np.sum(y_test == 0)} ({np.sum(y_test == 0)/len(y_test)*100:.2f}%)")

np.save('X_count_train.npy', X_count_train)
np.save('X_count_test.npy', X_count_test)
np.save('X_tfidf_train.npy', X_tfidf_train)
np.save('X_tfidf_test.npy', X_tfidf_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

print("\n" + "="*80)
print("Dane zapisane:")
print("  - X_count_train.npy, X_count_test.npy")
print("  - X_tfidf_train.npy, X_tfidf_test.npy")
print("  - y_train.npy, y_test.npy")
print("="*80)