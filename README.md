# 🚁 Drone vs Bird Classifier

A Streamlit web app that classifies sky-surveillance images as either a **Drone** or a **Bird**, built on a MobileNetV2 transfer-learning model.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-app-red)
![TensorFlow](https://img.shields.io/badge/tensorflow-2.x-orange)

## Demo

Upload a JPG/PNG image and the app returns a prediction with a confidence score, styled with a result card and alert/success messaging.

## Model

- **Architecture:** MobileNetV2 (ImageNet weights, frozen base) + GlobalAveragePooling2D + Dense(128, ReLU) + Dropout(0.5) + Dense(1, sigmoid)
- **Input size:** 224×224 RGB
- **Training:** Augmented with rotation, shift, shear, zoom, and horizontal flip; trained with early stopping and learning-rate reduction on plateau
- **Classes:** `Bird` (0), `Drone` (1)

### Test set performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 96.6%  |
| Precision | 0.967  |
| Recall    | 0.967  |
| F1-score  | 0.967  |
| AUC-ROC   | 0.993  |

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

## Setup

```bash
git clone https://github.com/<your-username>/drone-vs-bird-classifier.git
cd drone-vs-bird-classifier
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run locally

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in, and select this repo.
3. Set the main file to `app.py` and deploy.

> The model file (~11 MB) is well under GitHub's 100 MB per-file limit, so no Git LFS is needed.

## Training

The full training pipeline (data loading, augmentation, model build, training, evaluation with confusion matrix and ROC curve) is in `main_code.ipynb`. To retrain, update the `data_dir` path to your local dataset (expects `train/`, `val/`, `test/` subfolders, each containing `bird/` and `drone/` class folders).

## License

Add a license of your choice (e.g., MIT) if you plan to make this repo public.
