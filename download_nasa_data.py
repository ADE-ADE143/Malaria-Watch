"""
download_nasa_data.py
---------------------
Automatically downloads monthly environmental data for Ogun State
from NASA POWER API and saves it as ogun_nasa_data.csv

Usage:
    py download_nasa_data.py
"""

import requests
import pandas as pd
import json

print("Downloading Ogun State environmental data from NASA POWER...")
print("Please wait...\n")

# ── NASA POWER API settings ────────────────────────────────────────────────────
# Ogun State centre coordinates
LAT  = 7.0
LON  = 3.5

START = "20150101"
END   = "20241231"

# Parameters:
#   T2M           = Average Temperature at 2 metres (°C)
#   PRECTOTCORR   = Rainfall (mm/day) — we'll convert to monthly
#   RH2M          = Relative Humidity at 2 metres (%)
PARAMETERS = "T2M,PRECTOTCORR,RH2M"

URL = (
    f"https://power.larc.nasa.gov/api/temporal/monthly/point"
    f"?parameters={PARAMETERS}"
    f"&community=RE"
    f"&longitude={LON}"
    f"&latitude={LAT}"
    f"&start={START[:4]}"   # NASA monthly API uses year only
    f"&end={END[:4]}"
    f"&format=JSON"
)

# ── Download ───────────────────────────────────────────────────────────────────
try:
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    data = response.json()
except requests.exceptions.Timeout:
    print("❌ Request timed out. Check your internet connection and try again.")
    exit()
except requests.exceptions.RequestException as e:
    print(f"❌ Download failed: {e}")
    exit()

# ── Parse response ─────────────────────────────────────────────────────────────
try:
    props      = data['properties']['parameter']
    temp_data  = props['T2M']         # monthly avg temperature
    rain_data  = props['PRECTOTCORR'] # monthly avg rainfall mm/day
    humid_data = props['RH2M']        # monthly avg humidity %
except KeyError as e:
    print(f"❌ Unexpected data format: {e}")
    print("Raw response:", json.dumps(data, indent=2)[:500])
    exit()

# ── Build DataFrame ────────────────────────────────────────────────────────────
month_names = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']

rows = []
for key in temp_data:
    year      = int(key[:4])
    month_num = int(key[4:])

    # Skip NASA's annual average (month 13)
    if month_num > 12:
        continue

    temp     = round(temp_data[key], 2)
    days_in_month = pd.Period(f"{year}-{month_num:02d}").days_in_month
    rainfall = round(rain_data[key] * days_in_month, 2)
    humidity = round(humid_data[key], 1)

    # Skip invalid values
    if temp == -999 or rainfall < 0 or humidity == -999:
        continue

    rows.append({
        'Year':       year,
        'Month':      month_names[month_num - 1],
        'Month_Num':  month_num,
        'Avg_Temp':   temp,
        'Rainfall':   max(0, rainfall),
        'Humidity':   humidity,
    })

df = pd.DataFrame(rows)
df = df.sort_values(['Year', 'Month_Num']).reset_index(drop=True)

# ── Add Risk_Level based on thresholds ────────────────────────────────────────
# Rule: High risk when rainfall > 100mm AND humidity > 70%
# This matches known malaria transmission patterns in Southwest Nigeria
# More nuanced risk calculation based on combined environmental score
def calculate_risk(row):
    score = 0
    if row['Rainfall'] > 150:  score += 2
    elif row['Rainfall'] > 80: score += 1
    if row['Humidity'] > 85:   score += 2
    elif row['Humidity'] > 75: score += 1
    if 24 <= row['Avg_Temp'] <= 28: score += 1  # optimal mosquito temp
    return 1 if score >= 3 else 0

df['Risk_Level'] = df.apply(calculate_risk, axis=1)

# ── Save ───────────────────────────────────────────────────────────────────────
output_file = 'ogun_nasa_data.csv'
df.to_csv(output_file, index=False)

print(f"✅ Downloaded {len(df)} monthly records (2015–2024)")
print(f"✅ Saved to {output_file}")
print(f"\nRisk Level Distribution:")
print(f"  High Risk (1): {(df['Risk_Level']==1).sum()} months")
print(f"  Low Risk  (0): {(df['Risk_Level']==0).sum()} months")
print(f"\nPreview:")
print(df.head(12).to_string(index=False))
print("\n✅ Now update train_model.py to load ogun_nasa_data.csv instead of the synthetic data!")
