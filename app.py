"""
app.py
------
Flask web server with login, logout, and malaria risk prediction.

Setup:
    1. py -m pip install flask
    2. py train_model.py     (run once to create model.pkl)
    3. py app.py             (start the web server)

Then open: http://127.0.0.1:5000
Demo login: username=admin  password=malaria2024
"""

from flask import Flask, request, jsonify, render_template, redirect, url_for, session
import pickle
import numpy as np
import os
from functools import wraps

app = Flask(__name__)
app.secret_key = 'malariawatch_ogun_2024_secret'

# ── Demo users (username: password) ───────────────────────────────────────────
USERS = {
    'admin':  'malaria2024',
    'health': 'ogun2024',
}

# ── Load model ─────────────────────────────────────────────────────────────────
MODEL_PATH = 'model.pkl'
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("model.pkl not found. Run 'py train_model.py' first.")

with open(MODEL_PATH, 'rb') as f:
    saved = pickle.load(f)

model  = saved['model']
scaler = saved['scaler']

# ── Login required decorator ───────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
@login_required
def index():
    return render_template('index.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user' in session:
        return redirect(url_for('index'))

    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        if username in USERS and USERS[username] == password:
            session['user'] = username
            return redirect(url_for('index'))
        else:
            error = 'Invalid username or password. Please try again.'

    return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))


@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        data      = request.get_json()
        avg_temp  = float(data['avg_temp'])
        rainfall  = float(data['rainfall'])
        humidity  = float(data['humidity'])
        month_num = int(data['month_num'])

        if not (15 <= avg_temp <= 45):
            return jsonify({'error': 'Temperature must be between 15°C and 45°C'}), 400
        if not (0 <= rainfall <= 500):
            return jsonify({'error': 'Rainfall must be between 0 and 500 mm'}), 400
        if not (0 <= humidity <= 100):
            return jsonify({'error': 'Humidity must be between 0% and 100%'}), 400
        if not (1 <= month_num <= 12):
            return jsonify({'error': 'Invalid month'}), 400

        features        = np.array([[avg_temp, rainfall, humidity, month_num]])
        features_scaled = scaler.transform(features)
        prediction      = model.predict(features_scaled)[0]
        probability     = model.predict_proba(features_scaled)[0]
        confidence      = round(float(probability[int(prediction)]) * 100, 1)
        risk_label      = 'High Risk' if prediction == 1 else 'Low Risk'

        return jsonify({
            'prediction': int(prediction),
            'risk_label': risk_label,
            'confidence': confidence,
            'prob_low':   round(float(probability[0]) * 100, 1),
            'prob_high':  round(float(probability[1]) * 100, 1),
        })

    except (KeyError, ValueError) as e:
        return jsonify({'error': f'Invalid input: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


if __name__ == '__main__':
    print("\n🌿 MalariaWatch — Ogun State Malaria Risk Prediction")
    print("   Open your browser at: http://127.0.0.1:5000")
    print("   Login: admin / malaria2024\n")
    app.run(debug=True)
