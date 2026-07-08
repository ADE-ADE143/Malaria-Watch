"""
train_model.py
--------------
Trains the malaria risk prediction model.
Uses NASA POWER data (ogun_nasa_data.csv) if available,
otherwise falls back to the synthetic pilot dataset.

Usage:
    py download_nasa_data.py   (optional — gets real data first)
    py train_model.py
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

# ── 1. Load data ───────────────────────────────────────────────────────────────
NASA_FILE = 'ogun_nasa_data.csv'

if os.path.exists(NASA_FILE):
    print(f"✅ Using real NASA POWER data: {NASA_FILE}")
    df = pd.read_csv(NASA_FILE)
else:
    print("⚠️  NASA data not found. Using synthetic pilot dataset.")
    print("    Run 'py download_nasa_data.py' to get real data.\n")

    base_data = {
        'Month_Num': [1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12],
        'Avg_Temp':  [28.5,29.1,30.2,28.8,27.5,26.2,25.8,25.5,26.4,27.1,28.2,28.9],
        'Rainfall':  [5.2,12.4,50.1,110.5,180.2,250.8,210.4,120.6,190.2,130.5,30.4,8.1],
        'Humidity':  [45, 42, 55, 75, 82, 88, 90, 85, 87, 80, 60, 48],
        'Risk_Level':[0,  0,  0,  1,  1,  1,  1,  1,  1,  1,  0,  0]
    }
    base_df = pd.DataFrame(base_data)

    np.random.seed(42)
    rows = []
    for year in range(2015, 2025):
        for _, row in base_df.iterrows():
            new_row = {
                'Month_Num': row['Month_Num'],
                'Avg_Temp':  round(row['Avg_Temp'] + np.random.uniform(-2.0, 2.0), 2),
                'Rainfall':  round(max(0, row['Rainfall'] + np.random.uniform(-50, 50)), 2),
                'Humidity':  int(min(100, max(20, row['Humidity'] + np.random.randint(-12, 12)))),
                'Risk_Level': row['Risk_Level']
            }
            if new_row['Rainfall'] > 140 and new_row['Humidity'] > 75:
                new_row['Risk_Level'] = 1
            elif new_row['Rainfall'] < 30 and new_row['Humidity'] < 58:
                new_row['Risk_Level'] = 0
            else:
                score = (new_row['Rainfall'] / 280) + (new_row['Humidity'] / 100)
                new_row['Risk_Level'] = 1 if score > 0.95 else row['Risk_Level']
            rows.append(new_row)

    df = pd.DataFrame(rows)

print(f"Dataset: {len(df)} records\n")

# ── 2. Prepare features ────────────────────────────────────────────────────────
features = ['Avg_Temp', 'Rainfall', 'Humidity', 'Month_Num']
X = df[features]
y = df['Risk_Level']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 3. Scale ───────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 4. Train ───────────────────────────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    min_samples_leaf=4,
    max_features='sqrt',
    random_state=42
)
model.fit(X_train_scaled, y_train)

# ── 5. Evaluate ────────────────────────────────────────────────────────────────
y_pred    = model.predict(X_test_scaled)
accuracy  = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5)

print(f"✅ Test Accuracy:             {accuracy * 100:.2f}%")
print(f"✅ Cross-Validation Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
print(f"\n{classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk'])}")

# ── 6. Save ────────────────────────────────────────────────────────────────────
with open('model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'scaler': scaler}, f)

print("✅ Model saved as model.pkl — you can now run app.py")
