import numpy as np
import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report
import matplotlib.pyplot as plt
import seaborn as sns

X_test = np.load('X_tfidf_test.npy')
y_test = np.load('y_test.npy')

with open('trained_models.pkl', 'rb') as f:
    models = pickle.load(f)

print("=" * 80)
print("EWALUACJA MODELI")
print("=" * 80)

results = []

for model_name, model in models.items():
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append({
        'Model': model_name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1
    })

    print(f"\n{model_name}")
    print("-" * 80)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")

results_df = pd.DataFrame(results)

print("\n" + "=" * 80)
print("TABELA PORÓWNAWCZA")
print("=" * 80)
print(results_df.to_string(index=False))

results_df.to_csv('model_results.csv', index=False)

best_model_name = results_df.loc[results_df['F1-Score'].idxmax(), 'Model']
best_model = models[best_model_name]

print("\n" + "=" * 80)
print(f"NAJLEPSZY MODEL: {best_model_name}")
print("=" * 80)

y_pred_best = best_model.predict(X_test)

print("\nClassification Report:")
class_report = classification_report(y_test, y_pred_best, target_names=['HAM', 'SPAM'])
print(class_report)


fig, axes = plt.subplots(2, 2, figsize=(16, 10))

metrics_plot = results_df[['Model', 'F1-Score']].sort_values('F1-Score', ascending=True)
axes[0, 0].barh(metrics_plot['Model'], metrics_plot['F1-Score'], color='steelblue')
axes[0, 0].set_xlabel('F1-Score')
axes[0, 0].set_title('Porównanie modeli - F1-Score')
axes[0, 0].set_xlim([0.95, 1.0])

model_list = ['Naive Bayes', 'Logistic Regression', 'SVM']
positions = [0, 1, 2]

for idx, model_name in enumerate(model_list):
    if model_name in models:
        y_pred = models[model_name].predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        row = idx // 2
        col = idx % 2
        if idx == 0:
            ax = axes[0, 1]
        elif idx == 1:
            ax = axes[1, 0]
        else:
            ax = axes[1, 1]

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['HAM', 'SPAM'], yticklabels=['HAM', 'SPAM'])
        ax.set_ylabel('Rzeczywista klasa')
        ax.set_xlabel('Predykcja')
        ax.set_title(f'Confusion Matrix - {model_name}')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()


print("\n" + "=" * 80)
print("Wykresy zapisane:")
print("  - confusion_matrices.png")
print("Wyniki zapisane:")
print("  - model_results.csv")
print("=" * 80)