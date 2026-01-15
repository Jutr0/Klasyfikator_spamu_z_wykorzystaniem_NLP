import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
import pickle

X_train = np.load('X_tfidf_train.npy')
X_test = np.load('X_tfidf_test.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

print("="*80)
print("TRENING MODELI")
print("="*80)

models = {}
results = []

print("\n1. Naive Bayes (MultinomialNB)")
print("-"*80)
nb = MultinomialNB()
nb.fit(X_train, y_train)
train_score = nb.score(X_train, y_train)
test_score = nb.score(X_test, y_test)
print(f"   Train Accuracy: {train_score:.4f}")
print(f"   Test Accuracy:  {test_score:.4f}")
models['Naive Bayes'] = nb
results.append({'Model': 'Naive Bayes', 'Train_Acc': train_score, 'Test_Acc': test_score})

print("\n2. Logistic Regression")
print("-"*80)
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
train_score = lr.score(X_train, y_train)
test_score = lr.score(X_test, y_test)
print(f"   Train Accuracy: {train_score:.4f}")
print(f"   Test Accuracy:  {test_score:.4f}")
models['Logistic Regression'] = lr
results.append({'Model': 'Logistic Regression', 'Train_Acc': train_score, 'Test_Acc': test_score})

print("\n3. Support Vector Machine (SVM)")
print("-"*80)
svm = SVC(kernel='linear', random_state=42, probability=True)
svm.fit(X_train, y_train)
train_score = svm.score(X_train, y_train)
test_score = svm.score(X_test, y_test)
print(f"   Train Accuracy: {train_score:.4f}")
print(f"   Test Accuracy:  {test_score:.4f}")
models['SVM'] = svm
results.append({'Model': 'SVM', 'Train_Acc': train_score, 'Test_Acc': test_score})

print("\n" + "="*80)
print("TUNING HIPERPARAMETRÓW - Logistic Regression")
print("="*80)

param_grid = {
    'C': [0.1, 1, 10],
    'penalty': ['l2'],
    'solver': ['lbfgs', 'liblinear']
}

grid_search = GridSearchCV(
    LogisticRegression(max_iter=1000, random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

print("Rozpoczynam Grid Search...")
grid_search.fit(X_train, y_train)

print(f"\nNajlepsze parametry: {grid_search.best_params_}")
print(f"Najlepszy wynik CV: {grid_search.best_score_:.4f}")

best_lr = grid_search.best_estimator_
train_score = best_lr.score(X_train, y_train)
test_score = best_lr.score(X_test, y_test)
print(f"Train Accuracy (tuned): {train_score:.4f}")
print(f"Test Accuracy (tuned):  {test_score:.4f}")

models['Logistic Regression (Tuned)'] = best_lr
results.append({'Model': 'Logistic Regression (Tuned)', 'Train_Acc': train_score, 'Test_Acc': test_score})

results_df = pd.DataFrame(results)
print("\n" + "="*80)
print("PODSUMOWANIE WYNIKÓW")
print("="*80)
print(results_df.to_string(index=False))

with open('trained_models.pkl', 'wb') as f:
    pickle.dump(models, f)

print("\n" + "="*80)
print("Modele zapisane do 'trained_models.pkl'")
print("="*80)