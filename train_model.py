import pandas as pd
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Setup NLP
nltk.download('stopwords')
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text)).lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# 1. Load Dataset
print("Loading WELFake Dataset...")
df = pd.read_csv('WELFake_Dataset.csv')
df['content'] = df['title'].fillna('') + " " + df['text'].fillna('')
df = df.dropna(subset=['label'])

# 2. Preprocess
print("Cleaning data...")
df['content'] = df['content'].apply(clean_text)

# 3. Vectorization (Using N-grams for better context)
print("Vectorizing...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tfidf.fit_transform(df['content'])
y = df['label']

# 4. Train Model (Logistic Regression gives better probability scores)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(solver='liblinear')
model.fit(X_train, y_train)

# 5. Save
joblib.dump(model, 'model.pkl')
joblib.dump(tfidf, 'vectorizer.pkl')
print(f"Training Complete! Accuracy: {accuracy_score(y_test, model.predict(X_test))*100:.2f}%")