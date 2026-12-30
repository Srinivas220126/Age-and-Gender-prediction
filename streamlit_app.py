# streamlit_app.py
"""
Streamlit web app for Age & Gender prediction.

Improvements over v1:
  - @st.cache_resource — model loads once, not on every interaction
  - Multi-face support — shows results for every detected face
  - Better UI: st.metric cards, confidence progress bar, side-by-side layout
  - Backbone selector in sidebar
  - Clear error/warning states
"""

import sys
import os

# Ensure the project venv's site-packages is in sys.path
VENV_PACKAGES = r"D:\Projects\age_gender_project\venv\Lib\site-packages"
if os.path.exists(VENV_PACKAGES) and VENV_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_PACKAGES)

import streamlit as st
import cv2
import numpy as np
import importlib
import inference
importlib.reload(inference)
from inference import load_model, predict

st.set_page_config(
    page_title="Age & Gender Predictor",
    page_icon="🧠",
    layout="wide",
)

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    model_path = st.text_input("Model Path", value="age_gender_model.pth")
    st.markdown("---")
    st.markdown("**Detector**")
    try:
        from inference import _DETECTOR_TYPE
        if _DETECTOR_TYPE == "mediapipe":
            st.success("MediaPipe face detector active")
        else:
            st.info("Robust OpenCV Face Detector active")
    except Exception:
        st.info("OpenCV Face Detector active")

    st.markdown("**Engine**")
    st.success("✅ Fine-tuned MultiTask Network (TTA Enabled)")


# ── Cached model loading ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model weights…")
def get_model(path: str):
    try:
        return load_model(path, backbone="auto")
    except Exception:
        return load_model(path, backbone="efficientnet")


try:
    model = get_model(model_path)
    with st.sidebar:
        st.caption(f"🧠 Architecture: **{model.backbone_name.capitalize()}**")
        st.markdown("---")
        detection_mode = st.radio(
            "Detection Mode",
            ("👤 Single Face (Selfie)", "👥 All Faces (Group)"),
            index=0,
            help="Single Face keeps only the main person and rejects background/collar false positives."
        )
        is_single_face = detection_mode.startswith("👤")
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

# ── Main UI ────────────────────────────────────────────────────────────────
st.title("🧠 Age & Gender Prediction")
st.caption("Upload a photo or take a selfie — the model will detect all faces "
           "and predict age & gender for each one.")

option = st.radio("Select image source:", ("📁 Upload Image", "📷 Camera"),
                  horizontal=True)

import io
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

import tempfile
import os

def load_uploaded_image(file_obj):
    """
    Robust image loader that supports standard JPG, PNG, WEBP, and Apple iPhone HEIC/JPG formats.
    """
    if file_obj is None:
        return None
    raw_bytes = file_obj.getvalue()
    errors = []

    # 1. Check for Apple iPhone HEIC / HEIF format
    if b"ftypheic" in raw_bytes[:64] or b"heic" in raw_bytes[:64] or b"mif1" in raw_bytes[:64]:
        try:
            import pillow_heif
            heif_file = pillow_heif.read_heif(raw_bytes)
            # Official pillow-heif conversion to PIL Image
            if hasattr(heif_file, "to_pillow"):
                pil_img = heif_file.to_pillow()
            else:
                pil_img = Image.frombytes(
                    heif_file.mode,
                    heif_file.size,
                    heif_file.data,
                    "raw"
                )
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            errors.append(f"HEIC decode error: {e}")

    # 2. Try standard PIL with BytesIO
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        errors.append(f"PIL BytesIO error: {e}")

    # 3. Try OpenCV imdecode
    try:
        arr = np.frombuffer(raw_bytes, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            return img_bgr
        else:
            errors.append("OpenCV imdecode returned None")
    except Exception as e:
        errors.append(f"OpenCV error: {e}")

    # 4. Try writing to temporary file on disk as fallback
    suffix = os.path.splitext(file_obj.name)[1].lower() if hasattr(file_obj, "name") else ".jpg"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        try:
            pil_img = Image.open(tmp_path)
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            errors.append(f"PIL file error: {e}")

        img_bgr = cv2.imread(tmp_path)
        if img_bgr is not None:
            return img_bgr
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    raise ValueError(" | ".join(errors) if errors else "Unable to decode image.")

image = None

if option == "📁 Upload Image":
    uploaded = st.file_uploader("Upload a face image",
                                type=["jpg", "jpeg", "png", "heic", "webp"])
    if uploaded is not None:
        try:
            image = load_uploaded_image(uploaded)
        except Exception as e:
            st.error(f"Error loading image: {e}")
else:
    cam = st.camera_input("Take a photo")
    if cam is not None:
        try:
            image = load_uploaded_image(cam)
        except Exception as e:
            st.error(f"Error reading camera photo: {e}")

# ── Prediction & display ───────────────────────────────────────────────────
if image is not None:
    col_input, col_output = st.columns(2)

    with col_input:
        st.subheader("Input")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                 caption="Original image", use_container_width=True)

    with st.spinner("Detecting faces & predicting…"):
        results, annotated = predict(model, image, single_face=is_single_face)

    with col_output:
        st.subheader("Detected Faces")
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                 caption="Annotated output", use_container_width=True)

    # ── Result cards ──────────────────────────────────────────────────────
    if not results:
        st.warning("⚠️ No faces detected in the image. Try a clearer photo.")
    else:
        st.markdown(f"### Found **{len(results)}** face(s)")
        for i, r in enumerate(results):
            with st.expander(f"Face #{i+1} — {r['gender']}, ~{r['age']:.0f} yrs",
                             expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.metric("🎂 Predicted Age", f"{r['age']:.0f} yrs")
                c2.metric("🚻 Gender", r["gender"])
                c3.metric("🎯 Confidence", f"{r['confidence']:.0%}")

                gender_label = "← Male | Female →"
                st.caption(gender_label)
                st.progress(r["female_prob"],
                            text=f"Female probability: {r['female_prob']:.0%}")

else:
    st.info("👆 Upload or capture an image to get started.")
