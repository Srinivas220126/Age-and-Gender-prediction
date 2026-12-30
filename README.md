# 🧠 Age & Gender Prediction (v2.0)

An end-to-end Deep Learning project to predict **age** and **gender** from facial images using PyTorch multi-task learning with an **EfficientNet-B0** backbone. Includes a production-ready **Streamlit web application** supporting live webcam capture, file upload (including Apple iPhone HEIC), Test-Time Augmentation (TTA), and intelligent face filtering.

---

## 🚀 Key Improvements in v2.0

- **EfficientNet-B0 Backbone**: Replaced basic ResNet18 with EfficientNet-B0 for superior feature extraction with lower parameter footprint.
- **Two-Phase Transfer Learning**: Phase 1 trains custom heads with frozen backbone; Phase 2 fine-tunes all layers with cosine annealing learning rate schedule and early stopping.
- **Test-Time Augmentation (TTA)**: Evaluates original and horizontally flipped face crops, eliminating pose and asymmetric lighting bias.
- **Non-Maximum Suppression (NMS)**: Eliminates duplicate detections and rejects background false positives.
- **Apple iPhone HEIC Support**: Native support for iPhone camera images (`.HEIC` / `.HEIF`).
- **Higher Accuracy**:
  - **Gender Accuracy**: **93.9%** (up from ~86%)
  - **Age MAE**: **7.17 years** (overall) | **4.7 years** for young adults (20–29)

---

## 📂 Repository Structure

```
├── dataset/                            # UTKFace dataset (not tracked in git)
├── dataset_loader.py                   # PyTorch Dataset with data augmentation & validation split
├── model.py                            # MultiTaskModel (EfficientNet-B0 / ResNet backbones)
├── train.py                            # Two-phase training pipeline with resume checkpoints
├── inference.py                        # Inference utilities, TTA, NMS, and face detector
├── streamlit_app.py                    # Interactive Streamlit web app
├── evaluate.py                         # Evaluation script with per-age-group breakdown
├── haarcascade_frontalface_default.xml # Bundled OpenCV face cascade detector
├── requirements.txt                    # Project dependencies
├── README.md                           # Documentation
└── .gitignore                          # Git ignore rules
```

---

## ⚙️ Installation

1. **Clone the repository:**
```bash
git clone https://github.com/Chaitanya1462k4/age_gender_prediction.git
cd age_gender_prediction
```

2. **Create and activate virtual environment:**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## 🏋️ Training

1. Download the [UTKFace Dataset](https://susanqq.github.io/UTKFace/) and extract it into `dataset/`
2. Run the two-phase training script:
```bash
python3 train.py
```

**Training Configuration:**
- `IMG_SIZE = 224`
- `BATCH_SIZE = 16`
- **Phase 1**: 8 epochs (backbone frozen, LR = 1e-3)
- **Phase 2**: 12 epochs (full fine-tune, CosineAnnealingLR, early stopping)
- Saves best checkpoint to `age_gender_model.pth`
- Saves recovery checkpoint to `training_checkpoint.pth`

---

## 🧪 Evaluation

Run the evaluation script to test on an honest validation split:
```bash
python3 evaluate.py
```

### 📊 Benchmark Results

| Metric | ResNet18 (v1) | EfficientNet-B0 (v2) |
|---|---|---|
| **Gender Accuracy** | ~86.0% | **93.90%** |
| **Overall Age MAE** | ~9.00 yrs | **7.17 yrs** |
| **Age 20–29 MAE** | ~8.00 yrs | **4.70 yrs** |
| **Age 30–39 MAE** | ~8.50 yrs | **5.30 yrs** |

---

## 🌐 Streamlit Web App

Launch the application:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

**App Highlights:**
- **Upload Image** (JPG, PNG, HEIC, WEBP) or **Webcam Camera** capture.
- **Single Face (Selfie)** vs **All Faces (Group)** detection toggle.
- Interactive confidence metric cards and visual probability bars.
- Live bounding box annotation with predicted age and gender.

---

## 📌 License

MIT License
