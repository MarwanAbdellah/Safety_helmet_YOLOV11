# 🪖 Safety Helmet Detection with YOLOv11

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)]()
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3-orange.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-red.svg)]()
[![Optuna](https://img.shields.io/badge/Optuna-4.4-green.svg)]()
[![MLflow](https://img.shields.io/badge/MLflow-3.1-blue.svg)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-teal.svg)]()
[![DVC](https://img.shields.io/badge/DVC-3.60-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Safety Helmet Detection with YOLOv11** is a computer vision project that fine-tunes a YOLOv11m model to detect **safety helmets** (helmet / no-helmet classes) in images. It combines Ultralytics YOLO with **Optuna** for automated hyperparameter search, **MLflow** for experiment tracking, **DVC** for a reproducible data and model pipeline, and a **FastAPI** endpoint for live deployment.

---

## ✨ Key Features

### 🎯 1. YOLOv11m Helmet Detection
- Fine-tuned YOLOv11m for binary detection: `helmet` and `nohelmet` classes.
- Annotated, bounding-box results returned as RGB PIL images.

### ⚡ 2. Optuna Hyperparameter Search
- Automated tuning over `batch`, `imgsz`, `lr0` (log scale), and `dropout` (see `params.yaml`).
- Best-trial weights loaded for inference (`runs/trial_3/weights/best.pt`).

### 🔍 3. MLflow Experiment Tracking
- Every training run is logged and comparable in MLflow.

### 📊 4. Reproducible DVC Pipeline
- `dvc.yaml` chains `prepare` and `train` stages executed via Papermill on Jupyter notebooks.
- Data and model artifacts versioned and tracked with DVC.

### ⚡ 5. FastAPI Inference API
- `POST /predict_helmet/` endpoint accepts an uploaded image and returns an annotated JPEG.
- Ready to run with Uvicorn for production deployment.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Roboflow Dataset YOLO Format] --> B[DVC Prepare - Papermill]
    B --> C[Optuna Hyperparameter Search]
    C --> D[MLflow Experiment Tracking]
    D --> E[YOLOv11m Training]
    E --> F[Best Weights best.pt]
    F --> G[FastAPI Inference /predict_helmet]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Deep Learning**: Ultralytics 8.3.145 (YOLOv11m), PyTorch 2.7.0 + CUDA 11.8
- **Hyperparameter Tuning**: Optuna 4.4.0
- **Experiment Tracking**: MLflow 3.1.0

### Data & Processing
- **Data Pipeline**: DVC 3.60.1, Papermill 2.6.0
- **Dataset Preparation**: Roboflow 1.1.64 (YOLO format)
- **Image Processing**: Pillow, OpenCV

### API / Interface
- **Web API**: FastAPI 0.115.12 + Uvicorn 0.34.2
- **Notebooks**: Jupyter (preprocessing + training)

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.x**
- **Roboflow API key** in an environment variable named `ROBOFLOW_API_KEY`, for downloading the helmet dataset
- **CUDA-compatible GPU** (recommended)

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Safety_helmet_YOLOV11.git
cd Safety_helmet_YOLOV11
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv
```
- **Windows**: `venv\Scripts\activate`
- **macOS/Linux**: `source venv/bin/activate`

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Run the DVC Pipeline (Train)
```bash
dvc repro
```
Or run the notebooks manually in order:
- `notebooks/preprocessing.ipynb`
- `notebooks/training.ipynb`

### 5. Running Inference
```python
from ultralytics import YOLO
from PIL import Image

model = YOLO("runs/trial_3/weights/best.pt")
results = model("path/to/image.jpg")

img = Image.fromarray(results[0].plot())
img.show()
img.save("prediction.jpg")
```
Or via the provided script:
```bash
python inferenece.py
```

### 6. FastAPI Inference
```bash
uvicorn app:app --reload
```
Open your browser at **http://127.0.0.1:8000/docs** and POST an image to `/predict_helmet/`.

---

## 📏 Results

Best Optuna trial (trial 3: 640 px, batch 16, 10 epochs), on the 117 validation images (445 objects):

| mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|
| 0.979 | 0.733 | 0.968 | 0.951 |

These are validation scores. The same images were used to choose the best trial, so expect a lower score on new images. The test split has not been scored yet.

---

## 🧪 Testing & Verification

No automated test suite is included; verify the pipeline as follows:

- **Training**: confirm DVC stages complete and weights appear under `runs/` (tracked runs in MLflow).
- **Inference**: run the inference snippet and visually inspect the annotated bounding boxes for correct helmet/no-helmet labels.
- **API**: call `/predict_helmet/` via the FastAPI docs UI and confirm a JPEG with detections is returned.

---

## 📁 Project Structure

```text
Safety_helmet_YOLOV11/
├── app.py                    # FastAPI inference server
├── inferenece.py             # YOLOv11m inference helper
├── dvc.yaml                  # DVC pipeline (prepare + train stages)
├── params.yaml               # Optuna search space definition
├── notebooks/
│   ├── preprocessing.ipynb   # Dataset preparation
│   └── training.ipynb        # Optuna + YOLOv11m training
├── requirements.txt
├── .gitignore                # Ignores runs/, dataset/, mlruns/, yolo weights
└── README.md
```

> Note: `dataset/`, `runs/`, `mlruns/`, `optuna_runs/`, and `yolo*` weights are gitignored - recreated via `dvc repro`.

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
