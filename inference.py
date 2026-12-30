# inference.py
"""
Inference utilities for Age & Gender prediction.

Model: EfficientNet-B0 MultiTask Model (trained on UTKFace)
Features:
  - Exact face alignment matching UTKFace crop distribution (tight framing)
  - Test-Time Augmentation (TTA) averaging original + flipped face crops
  - Non-Maximum Suppression (NMS) for clean multi-face or single-face detection
  - CLAHE contrast enhancement for low/harsh lighting
  - Local Haar cascade fallback for OpenCV 4.x/5.x compatibility
"""

import sys
import os

VENV_PACKAGES = r"D:\Projects\age_gender_project\venv\Lib\site-packages"
if os.path.exists(VENV_PACKAGES) and VENV_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_PACKAGES)

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model import MultiTaskModel

# ── Constants ──────────────────────────────────────────────────────────────
MAX_AGE   = 116.0
IMG_SIZE  = 224
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

# ── Inference transform (standard ImageNet normalization) ──────────────────
tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])


# ── Face detector setup ────────────────────────────────────────────────────
def _build_face_detector():
    """Load face cascade detector with multiple fallback paths for OpenCV."""
    # 1. Local XML file in project directory (most reliable)
    local_xml = os.path.join(os.path.dirname(os.path.abspath(__file__)), "haarcascade_frontalface_default.xml")
    if os.path.exists(local_xml):
        detector = cv2.CascadeClassifier(local_xml)
        if not detector.empty():
            return detector

    # 2. Standard cv2.data path
    path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if os.path.exists(path):
        detector = cv2.CascadeClassifier(path)
        if not detector.empty():
            return detector

    # 3. Direct normalized path
    raw_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(raw_path.replace("\\", "/"))
    return detector


_DETECTOR = _build_face_detector()
_DETECTOR_TYPE = "opencv"


def _non_max_suppression(boxes: list, overlap_thresh: float = 0.3) -> list:
    """Eliminate overlapping / duplicate bounding boxes."""
    if len(boxes) <= 1:
        return boxes

    rects = [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes]
    scores = [float(b[2] * b[3]) for b in boxes]
    indices = cv2.dnn.NMSBoxes(rects, scores, score_threshold=0.0, nms_threshold=overlap_thresh)

    if len(indices) == 0:
        return boxes
    return [boxes[i] for i in indices.flatten()]


def detect_faces(img_bgr: np.ndarray, single_face: bool = False) -> list:
    """
    Detect faces in a BGR image.
    Uses tight padding (5% w, 6% h) matching UTKFace dataset alignment.
    If single_face=True, returns ONLY the primary/largest detected face.
    """
    h_img, w_img = img_bgr.shape[:2]
    min_face_dim = int(min(h_img, w_img) * 0.10)

    if _DETECTOR is None or _DETECTOR.empty():
        return [(0, 0, w_img, h_img)]

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    try:
        faces = _DETECTOR.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(min_face_dim, min_face_dim)
        )
    except Exception:
        return [(0, 0, w_img, h_img)]

    if len(faces) == 0:
        return [(0, 0, w_img, h_img)]

    padded_faces = []
    for (raw_x, raw_y, raw_w, raw_h) in faces:
        if raw_w < min_face_dim or raw_h < min_face_dim:
            continue
        # Tight padding matching UTKFace crop distribution:
        pad_x = int(raw_w * 0.05)
        pad_y = int(raw_h * 0.06)
        x = max(0, raw_x - pad_x)
        y = max(0, raw_y - pad_y)
        w = min(w_img - x, raw_w + 2 * pad_x)
        h_box = min(h_img - y, raw_h + 2 * pad_y)
        padded_faces.append((x, y, w, h_box))

    if not padded_faces:
        return [(0, 0, w_img, h_img)]

    filtered_boxes = _non_max_suppression(padded_faces, overlap_thresh=0.3)
    filtered_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)

    if single_face:
        return [filtered_boxes[0]]

    if len(filtered_boxes) > 1:
        largest_area = filtered_boxes[0][2] * filtered_boxes[0][3]
        second_area = filtered_boxes[1][2] * filtered_boxes[1][3]
        if largest_area > 3.0 * second_area:
            return [filtered_boxes[0]]

    return filtered_boxes


# ── Model loading ──────────────────────────────────────────────────────────
def detect_backbone_from_weights(state_dict: dict) -> str:
    """Inspect state_dict keys to automatically determine the model backbone."""
    keys = list(state_dict.keys())
    if any("features." in k for k in keys):
        return "efficientnet"
    elif any("conv3" in k for k in keys):
        return "resnet50"
    elif any("conv2" in k for k in keys):
        return "resnet18"
    return "efficientnet"


def load_model(path: str = "age_gender_model.pth",
               backbone: str = "auto") -> MultiTaskModel:
    """Load model weights from disk and automatically configure the correct backbone."""
    state_dict = torch.load(path, map_location=DEVICE)
    if backbone == "auto" or backbone is None:
        backbone = detect_backbone_from_weights(state_dict)

    model = MultiTaskModel(backbone_name=backbone)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


# ── Single-face prediction with Test-Time Augmentation (TTA) ───────────────
def _predict_face(model: MultiTaskModel, face_bgr: np.ndarray) -> dict:
    """
    Run EfficientNet-B0 multitask prediction on cropped face.
    Applies Test-Time Augmentation (TTA) by averaging original + flipped views.
    """
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_flip = pil_img.transpose(Image.FLIP_LEFT_RIGHT)

    tensor_orig = tfm(pil_img).unsqueeze(0).to(DEVICE, dtype=torch.float32)
    tensor_flip = tfm(pil_flip).unsqueeze(0).to(DEVICE, dtype=torch.float32)

    with torch.no_grad():
        raw_age_1, gender_logit_1 = model(tensor_orig)
        raw_age_2, gender_logit_2 = model(tensor_flip)

        # Average both orientations for maximum stability
        raw_age = (raw_age_1 + raw_age_2) / 2.0
        gender_logit = (gender_logit_1 + gender_logit_2) / 2.0

        age = raw_age.item() * MAX_AGE
        female_prob = torch.sigmoid(gender_logit).item()

        gender = "Female" if female_prob >= 0.50 else "Male"
        confidence = female_prob if gender == "Female" else 1.0 - female_prob

    return {
        "age": age,
        "gender": gender,
        "confidence": confidence,
        "female_prob": female_prob,
        "gender_source": "efficientnet"
    }


# ── Main predict function ──────────────────────────────────────────────────
def predict(model: MultiTaskModel, img_bgr: np.ndarray, single_face: bool = False) -> tuple:
    """
    Detect faces in img_bgr, predict age & gender for each.

    Returns:
        results    : list of dicts with keys age, gender, confidence, female_prob, gender_source
        output_img : annotated BGR image with bounding boxes and labels
    """
    faces      = detect_faces(img_bgr, single_face=single_face)
    output_img = img_bgr.copy()
    results    = []

    for (x, y, w, h) in faces:
        face_crop = img_bgr[y:y+h, x:x+w]
        if face_crop.size == 0:
            continue

        info = _predict_face(model, face_crop)
        results.append(info)

        # Draw bounding box
        cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 220, 0), 2)

        # Label above the box
        label = (f"{info['gender']} ({info['confidence']:.0%})  "
                 f"Age: {info['age']:.0f}")
        label_y = max(y - 10, 20)
        cv2.putText(output_img, label, (x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2,
                    lineType=cv2.LINE_AA)

    return results, output_img
