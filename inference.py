"""Lightweight ONNX Runtime inference for PlantNet (zero PyTorch dependency)."""

import time
import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGE_SIZE = 160
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _preprocess_pil(image: Image.Image) -> np.ndarray:
    """Resize RGB image to 160x160 and apply ImageNet normalization as NCHW float32."""
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # HWC in [0, 1]
    nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)
    return (nchw - IMAGENET_MEAN) / IMAGENET_STD


def load_onnx_session(model_path: str) -> ort.InferenceSession:
    """Load an ONNX Runtime CPU inference session."""
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def predict_pil_image_onnx(
    session: ort.InferenceSession,
    image: Image.Image,
    use_tta: bool = True,
) -> dict:
    """Run moisturization and disease inference on a PIL image via ONNX Runtime."""
    rgb = image.convert("RGB")
    base = _preprocess_pil(rgb)
    if use_tta:
        flipped = _preprocess_pil(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        batch = np.concatenate([base, flipped], axis=0)
    else:
        batch = base

    input_name = session.get_inputs()[0].name
    start = time.perf_counter()
    logits = session.run(None, {input_name: batch})[0].mean(axis=0)
    probs = _sigmoid(logits)
    inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

    moisture_prob = float(probs[0])
    disease_prob = float(probs[1])

    return {
        "moisturized": moisture_prob >= 0.5,
        "moisture_prob": moisture_prob,
        "diseased": disease_prob >= 0.5,
        "disease_prob": disease_prob,
        "inference_ms": inference_ms,
    }
