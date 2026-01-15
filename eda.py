import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

df = pd.read_csv('spam_NLP.csv', encoding='utf-8')

df.rename(columns={'CATEGORY': 'label', 'MESSAGE': 'text'}, inplace=True)

df['label'] = df['label'].map({1: 'spam', 0: 'ham'})

print("="*50)
print("PODSTAWOWE STATYSTYKI")
print("="*50)
print(f"Rozmiar zbioru danych: {len(df)} próbek")

print(f"\nRozkład klas:")
print(df['label'].value_counts())
print(f"\nBalans klas (%):")
print(df['label'].value_counts(normalize=True) * 100)

print(f"\nBraki danych:")
print(df.isnull().sum())

print(f"\nDuplikaty: {df.duplicated().sum()}")

df['text_length'] = df['text'].apply(len)

print(f"\nStatystyki długości wiadomości:")
print(f"Średnia: {df['text_length'].mean():.2f}")
print(f"Mediana: {df['text_length'].median():.2f}")
print(f"Min: {df['text_length'].min()}")
print(f"Max: {df['text_length'].max()}")

print("\n" + "="*50)
print("PRZYKŁADOWE WIADOMOŚCI")
print("="*50)

print("\nPrzykłady HAM:")
for i, text in enumerate(df[df['label'] == 'ham']['text'].head(3), 1):
    print(f"\n{i}. {text[:200]}...")

print("\n\nPrzykłady SPAM:")
for i, text in enumerate(df[df['label'] == 'spam']['text'].head(3), 1):
    print(f"\n{i}. {text[:200]}...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

df['label'].value_counts().plot(kind='bar', ax=axes[0, 0], color=['green', 'red'])
axes[0, 0].set_title('Rozkład klas')
axes[0, 0].set_xlabel('Klasa')
axes[0, 0].set_ylabel('Liczba próbek')
axes[0, 0].tick_params(axis='x', rotation=0)

df.boxplot(column='text_length', by='label', ax=axes[0, 1])
axes[0, 1].set_title('Długość wiadomości według klasy')
axes[0, 1].set_xlabel('Klasa')
axes[0, 1].set_ylabel('Długość tekstu')

spam_text = ' '.join(df[df['label'] == 'spam']['text'].astype(str))
wordcloud_spam = WordCloud(width=600, height=400, background_color='white', colormap='Reds').generate(spam_text)
axes[1, 0].imshow(wordcloud_spam, interpolation='bilinear')
axes[1, 0].set_title('Chmura słów - SPAM')
axes[1, 0].axis('off')

ham_text = ' '.join(df[df['label'] == 'ham']['text'].astype(str))
wordcloud_ham = WordCloud(width=600, height=400, background_color='white', colormap='Greens').generate(ham_text)
axes[1, 1].imshow(wordcloud_ham, interpolation='bilinear')
axes[1, 1].set_title('Chmura słów - HAM')
axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('eda.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n\nWykres zapisany jako 'eda.png'")