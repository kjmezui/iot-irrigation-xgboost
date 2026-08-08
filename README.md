# IoT-Based Smart Irrigation System with XGBoost Classification

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains the complete code, dataset, and figures supporting the manuscript:

> **An IoT-Based Smart Irrigation System with XGBoost Binary Classification and UML Formal Modeling: Design and Prototype Validation**
>
> Kevin MEZUI, Vivien Armel EYANGOLO
>
> *Submitted to IEEE Internet of Things Journal, 2026*

The system integrates three IoT sensors (soil moisture, air temperature, water level) with real-time weather forecasts from the OpenWeatherMap API, and deploys an XGBoost binary classifier via a FastAPI REST endpoint on an Arduino Uno R4 prototype.

---

## Repository Structure

```
iot-irrigation-xgboost/
├── data/
│   └── irrigation_dataset_v2.csv     # Synthetic dataset (306 observations, 5 features)
├── code/
│   ├── generate_dataset_v2.py.       # Physics-informed synthetic data generation
│   ├── train_model.py                # XGBoost training pipeline
│   ├── generate_all_figures.py       # Unified figure generation (Figures 5–9)
│   └── uml_diagrams/             
│       ├── Figure_1_UseCase.xml
│       ├── Figure_2_Class.xml
│       ├── Figure_3_Sequence.xml
│       └── Figure_4_Deployment.xml
├── figures/
│   ├── Figure_1_UseCase.png       
│   ├── Figure_2_ClassDiagram.png
│   ├── Figure_3_Sequence.png
│   ├── Figure_4_Deployment.png
│   ├── Figure_5_ConfusionMatrix.png
│   ├── Figure_6_ROC_Curve.png
│   ├── Figure_7_FeatureImportance.png
│   ├── Figure_8_PrecisionRecall.png
│   └── Figure_9_ModelComparison.png
├── models/
│   └── xgboost_irrigation_model.joblib
└── README.md

```

---

## Dataset

The dataset (`irrigation_dataset_v2.csv`) was constructed through physics-informed synthetic generation calibrated on six empirical prototype observations collected from the Arduino Uno R4 prototype between June 20–23, 2025.

| Feature | Description | Unit | Source |
|---|---|---|---|
| `soil_moisture_pct` | Volumetric soil moisture content | % | Local sensor (pin A1) |
| `air_temperature_c` | Ambient air temperature | °C | DHT11 sensor (pin 7) |
| `water_level` | Reservoir fill status (ordinal: 0=Empty, 1=Half, 2=Full) | — | Local sensor (pin A2) |
| `weather_humidity_pct` | Forecast relative air humidity | % | OpenWeatherMap API |
| `weather_temp_forecast_c` | Forecast ambient temperature | °C | OpenWeatherMap API |

**Target variable:** `irrigation_required` — binary (0: No irrigation, 1: Irrigation required)

**Class distribution:** 215 negative (70.3%) / 91 positive (29.7%) — 306 total observations

---

## Reproducing the Results

### Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:
```
joblib==1.5.3
matplotlib==3.11.1
numpy==2.5.1
pandas==3.0.5
scikit-learn==1.9.0
scipy==1.18.0
seaborn==0.13.2
xgboost==3.4.0
```

### Step 1 — Generate the dataset

```bash
python code/generate_dataset_v2.py
```

Outputs `irrigation_dataset_v2.csv` in the `data/` directory.

### Step 2 — Train the model

```bash
python code/train_model.py
```

Outputs:
- `models/xgboost_irrigation_model.joblib` — serialized model
- Console output with cross-validation and test set metrics

### Step 3 — Generate all figures

```bash
python code/generate_all_figures.py
```

Outputs Figures 5–9 in PNG format (300 DPI) to the `figures/` directory.

---

### UML Diagrams (Figures 1–4)

The UML diagrams were produced using draw.io 
(https://app.diagrams.net). The source XML files 
are available in code/uml_diagrams/. To regenerate:

1. Open app.diagrams.net
2. Go to Extras → Edit Diagram
3. Paste the XML content from the corresponding file
4. Export as PNG at 300 DPI

---

## Key Results

| Metric | Value |
|---|---|
| Accuracy | 0.9677 |
| F1-score (weighted) | 0.9672 |
| ROC-AUC | 0.9331 |
| Average Precision | 0.9691 |
| Cross-validation F1 | 0.9547 ± 0.0156 |

XGBoost, Random Forest, and KNN all achieve similar classification performance on the held-out test set (weighted F1 = 0.967). XGBoost was chosen for deployment due to its compact serialized model, regularized objective, and native support for mixed feature types - qualities advantageous for embedded inference.

---

## Hardware Prototype

| Component | Specification |
|---|---|
| Microcontroller | Arduino Uno R4 |
| Soil moisture sensor | Resistive analog sensor (pin A1) |
| Temperature/humidity sensor | DHT11 (pin 7) |
| Water level sensor | Analog sensor (pin A2) |
| Actuator | Relay module (pin 10) + submersible pump |
| Weather data | OpenWeatherMap API (HTTPS) |
| ML deployment | FastAPI REST endpoint (< 50 ms latency) |

---

## Data Availability

The synthetic dataset and training scripts supporting the findings of this study are openly available in this repository. The six empirical prototype observations used to calibrate the synthetic generation are included in `data/irrigation_dataset_v2.csv` (rows 301–306).

---

## Citation

If you use this code or dataset in your research, please cite:

```
MEZUI K, EYANGOLO VA (2026) An IoT-Based Smart Irrigation System 
with XGBoost Binary Classification and UML Formal Modeling: 
Design and Prototype Validation. IEEE Internet of Things.
```

---

## License

This project is licensed under the MIT License.

---

## Contact

**Corresponding author:** Kevin MEZUI
Independent Researcher
Paris, France
kjmezui@gmail.com