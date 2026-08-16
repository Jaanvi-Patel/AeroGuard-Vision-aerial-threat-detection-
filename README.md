# 📡 AeroGuard Vision — Aerial Threat Detection

A Streamlit web app that classifies sky-surveillance images as either a **Drone** or a **Bird**, built on a MobileNetV2 transfer-learning model.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Streamlit](https://img.shields.io/badge/streamlit-app-red)
![TensorFlow](https://img.shields.io/badge/tensorflow-2.15-orange)

## About

Distinguishing drones from birds in aerial imagery is a common early step in airspace-monitoring and surveillance systems. This project uses a fine-tuned MobileNetV2 image classifier, wrapped in a Streamlit interface, so any uploaded sky image gets an instant Drone/Bird verdict with a confidence score.

> This is a demonstration project and has not been validated for production or safety-critical use.

## Model

- **Architecture:** MobileNetV2 (ImageNet weights, frozen base) + GlobalAveragePooling2D + Dense(128, ReLU) + Dropout(0.5) + Dense(1, sigmoid)
- **Input size:** 224×224 RGB
- **Classes:** `Bird` (0), `Drone` (1)

## Project structure

```
.
├── app.py                     # Streamlit app
├── bird_vs_drone_model.h5     # Trained Keras model
├── main_code.ipynb            # Training & evaluation notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & run locally

```bash
git clone https://github.com/Jaanvi-Patel/AeroGuard-Vision-aerial-threat-detection-.git
cd AeroGuard-Vision-aerial-threat-detection-
python -m venv venv
venv\Scripts\activate      # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.
