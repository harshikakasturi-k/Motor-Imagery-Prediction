# 🧠 EEG Motor Imagery Classification Dashboard

A premium, medical-grade Streamlit dashboard for classifying **left-hand vs.
right-hand motor imagery** from raw EEG, built on **Common Spatial Patterns
(CSP)** feature extraction and a pre-trained **Linear SVM** classifier.
Built around the **BCI Competition IV Dataset 2a** (22-channel EEG, 250 Hz).

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.33%2B-FF4B4B)
![MNE](https://img.shields.io/badge/MNE--Python-1.6%2B-6C63FF)
![License](https://img.shields.io/badge/License-MIT-informational)

---

## ✨ Features

- 🎨 Custom dark, glassmorphic UI — no default Streamlit styling
- 📤 Drag-and-drop `.gdf` upload with live pipeline progress
- 🧬 Full MNE-Python preprocessing: EEG channel selection → 8–30 Hz
  band-pass filter → event extraction → epoching
- 📐 CSP feature extraction + Linear SVM prediction using your pre-trained
  models (`models/csp_model.pkl`, `models/svm_model.pkl`)
- 📊 Interactive Plotly visualizations: multi-channel EEG viewer, prediction
  distribution pie chart, left-vs-right bar chart, per-trial sequence chart
- 🔎 Sortable, searchable prediction table with CSV export
- 🧩 Modular architecture (`app.py` for UI, `utils.py` for pipeline logic)

## 🗂️ Project Structure

```
EEG_Motor_Imagery_Dashboard/
├── app.py                # Streamlit UI — pages, layout, charts
├── utils.py               # EEG loading, preprocessing, CSP+SVM pipeline
├── style.css               # Custom dark / glassmorphic design system
├── requirements.txt
├── README.md
├── assets/                # Static assets (logos, images)
├── models/
│   ├── csp_model.pkl       # Pre-trained CSP transformer (place your file here)
│   └── svm_model.pkl       # Pre-trained Linear SVM classifier (place your file here)
├── screenshots/            # App screenshots for documentation
└── dataset/                # Sample .gdf files (optional, not tracked)
```

## 🚀 Getting Started

### 1. Clone & install dependencies

```bash
git clone <your-repo-url>
cd EEG_Motor_Imagery_Dashboard
pip install -r requirements.txt
```

### 2. Add your trained models

Place your existing pickled models inside `models/`:

```
models/csp_model.pkl
models/svm_model.pkl
```

The CSP model must implement `.transform(X)` where `X` has shape
`(n_epochs, n_channels, n_times)`, and the SVM model must implement
`.predict(features)` (optionally `.predict_proba` / `.decision_function`
for confidence scores).

### 3. Run the app

```bash
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

## 🧠 Pipeline Overview

```
.gdf upload
   → MNE raw read
   → EEG channel selection
   → 8–30 Hz band-pass filter
   → Event extraction from annotations
   → Epoch creation
   → CSP transform (pre-trained)
   → SVM prediction (pre-trained)
   → Results dashboard
```

## 📊 Dataset

**BCI Competition IV Dataset 2a** — 22 EEG channels, 250 Hz sampling rate,
motor imagery cues for left hand, right hand, feet, and tongue (this
dashboard focuses on the binary left/right task).

## 🖥️ Pages

| Page | Description |
|---|---|
| Home | Upload, pipeline status, prediction summary, charts |
| Dataset | Recording metadata + interactive EEG signal viewer |
| Prediction | Full trial-by-trial table, search, CSV export, confusion matrix panel |
| Model | Pipeline architecture and model status |
| About | EEG / CSP / SVM background, future scope |
| Developer | Project credits |

## 🛠️ Tech Stack

Streamlit · Python · Plotly · Pandas · MNE-Python · Joblib · Custom CSS

## 👩‍💻 Developer

**Harshika Rao Kasturi** — ECE Student
Brain-Computer Interface · Machine Learning

## 📄 License

MIT — feel free to fork and build on this project.
