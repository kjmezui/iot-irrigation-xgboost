"""
Dataset Generation Script v2
Smart Irrigation System — XGBoost Pipeline
Correction : introduction de bruit réaliste
pour éviter la séparabilité parfaite
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 300

# ── 1. HUMIDITÉ DU SOL avec bruit capteur ────────────────────────────────
soil_dry     = np.random.uniform(0, 29, size=80)
soil_optimal = np.random.uniform(30, 70, size=160)
soil_humid   = np.random.uniform(71, 100, size=60)
soil_moisture = np.concatenate([soil_dry, soil_optimal, soil_humid])
np.random.shuffle(soil_moisture)

# Bruit gaussien simulant l'imprécision du capteur (±3%)
sensor_noise = np.random.normal(0, 3.0, size=N)
soil_moisture = np.clip(soil_moisture + sensor_noise, 0, 100)
soil_moisture = np.round(soil_moisture, 1)

# ── 2. TEMPÉRATURE DE L'AIR ──────────────────────────────────────────────
air_temperature = np.round(
    np.random.normal(loc=24.0, scale=3.5, size=N).clip(15, 38), 1
)

# ── 3. NIVEAU D'EAU (ordinal) ────────────────────────────────────────────
water_level = np.random.choice(
    [0, 1, 2], size=N, p=[0.15, 0.55, 0.30]
)

# ── 4. DONNÉES MÉTÉO ─────────────────────────────────────────────────────
weather_humidity = np.round(
    np.random.normal(loc=62.0, scale=15.0, size=N).clip(30, 95), 1
)
weather_temp_forecast = np.round(
    np.random.normal(loc=29.5, scale=3.0, size=N).clip(22, 38), 1
)

# ── 5. LABEL AVEC ZONE D'AMBIGUÏTÉ ───────────────────────────────────────
# Règle de base : seuil Arduino
base_label = np.where(soil_moisture < 30, 1, 0)

# Zone grise : humidité entre 25% et 35% → décision incertaine
# Dans cette zone, la météo et la température deviennent déterminantes
grey_zone = (soil_moisture >= 25) & (soil_moisture <= 35)

# Indice de stress hydrique combiné
hydric_stress = (
    (soil_moisture < 30).astype(float) * 0.6 +
    (weather_humidity < 60).astype(float) * 0.25 +
    (weather_temp_forecast > 30).astype(float) * 0.15
)

# Dans la zone grise, la décision dépend du stress hydrique combiné
grey_label = (hydric_stress > 0.45).astype(int)
label = np.where(grey_zone, grey_label, base_label)

# Bruit de label : 4% d'observations inversées (erreurs d'annotation réelles)
# Simule les cas où la règle de seuil ne capture pas la réalité terrain
noise_idx = np.random.choice(
    N, size=int(0.04 * N), replace=False
)
label[noise_idx] = 1 - label[noise_idx]

# ── 6. ASSEMBLAGE ────────────────────────────────────────────────────────
df = pd.DataFrame({
    'soil_moisture_pct':        soil_moisture,
    'air_temperature_c':        air_temperature,
    'water_level':              water_level,
    'weather_humidity_pct':     weather_humidity,
    'weather_temp_forecast_c':  weather_temp_forecast,
    'irrigation_required':      label
})

# ── 7. INTÉGRATION DES 6 OBSERVATIONS RÉELLES ───────────────────────────
real_observations = pd.DataFrame({
    'soil_moisture_pct':        [0, 46, 90, 69, 0, 56],
    'air_temperature_c':        [22.2, 22.0, 22.5, 22.5, 22.3, 22.8],
    'water_level':              [1, 0, 1, 1, 1, 2],
    'weather_humidity_pct':     [43.0, 44.0, 44.0, 43.0, 42.0, 42.0],
    'weather_temp_forecast_c':  [29.0, 29.0, 29.0, 29.0, 29.0, 29.0],
    'irrigation_required':      [1, 0, 0, 0, 1, 0]
})

df = pd.concat([df, real_observations], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# ── 8. EXPORT ────────────────────────────────────────────────────────────
df.to_csv('irrigation_dataset_v2.csv', index=False)

# ── 9. RAPPORT ───────────────────────────────────────────────────────────
print("=" * 60)
print("DATASET v2 — RAPPORT DE VÉRIFICATION")
print("=" * 60)
print(f"Observations totales : {len(df)}")
print(f"Features             : {df.shape[1] - 1}")
print(f"\nDistribution des classes :")
print(df['irrigation_required'].value_counts().to_string())
print(f"\nRatio irrigation : {df['irrigation_required'].mean()*100:.1f}%")
print(f"\nStatistiques descriptives :")
print(df.describe().round(2).to_string())
print(f"\nValeurs manquantes : {df.isnull().sum().sum()}")
print("\nFichier exporté : irrigation_dataset_v2.csv")
print("=" * 60)