from flask import Flask, render_template, request
import joblib
import re
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from fact_checker import verify_news  # NEW

nltk.download('stopwords', quiet=True)

app = Flask(__name__)
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))  # FIXED — was missing before

try:
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
except FileNotFoundError as e:
    print(f"Model file not found: {e}")
    model, vectorizer = None, None

def preprocess_text(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text)).lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]  # FIXED
    return " ".join(words)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/main', methods=['GET', 'POST'])
def main_page():
    ml_prediction = None
    ml_confidence = None
    ml_status = "secondary"
    web_data = None
    final_verdict = None
    final_class = "secondary"

    if request.method == 'POST':
        raw_text = request.form.get('news_text', '').strip()

        if raw_text and model is not None:

            # --- ML Prediction ---
            cleaned = [preprocess_text(raw_text)]
            vec = vectorizer.transform(cleaned)
            prob_array = model.predict_proba(vec)[0]
            prediction_index = np.argmax(prob_array)
            raw_confidence = prob_array[prediction_index] * 100

            if raw_confidence < 62:
                ml_prediction = "UNCERTAIN"
                ml_status = "warning"
            else:
                ml_prediction = "REAL NEWS" if prediction_index == 1 else "FAKE NEWS"
                ml_status = "success" if ml_prediction == "REAL NEWS" else "danger"
            ml_confidence = round(raw_confidence, 2)

            # --- Web Verification ---
            web_data = verify_news(raw_text)

            # --- Combined Final Verdict ---
            ml_score = ml_confidence if ml_prediction == "REAL NEWS" else (100 - ml_confidence)
            combined = (ml_score * 0.4) + (web_data["web_score"] * 0.6)  # web weighs more

            if combined >= 60:
                final_verdict = "✅ LIKELY REAL"
                final_class = "success"
            elif combined >= 35:
                final_verdict = "⚠️ UNCERTAIN"
                final_class = "warning"
            else:
                final_verdict = "❌ LIKELY FAKE"
                final_class = "danger"

    return render_template('main.html',
                           ml_prediction=ml_prediction,
                           ml_confidence=ml_confidence,
                           ml_status=ml_status,
                           web_data=web_data,
                           final_verdict=final_verdict,
                           final_class=final_class)

if __name__ == '__main__':
    app.run(debug=True)