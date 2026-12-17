"""FastAPI backend for plant moisturization and disease prediction (ONNX Runtime)."""

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError
import uvicorn

from inference import load_onnx_session, predict_pil_image_onnx

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "plant_model.onnx"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "data" / "images"

_session: Optional[ort.InferenceSession] = None


def get_session() -> ort.InferenceSession:
    """Return the loaded ONNX Runtime session, loading from disk if needed."""
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="ONNX model (plant_model.onnx) not found.",
            )
        _session = load_onnx_session(str(MODEL_PATH))
    return _session


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        get_session()
    yield


app = FastAPI(title="Plant Moisture & Disease Detector", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


@app.get("/")
async def index() -> FileResponse:
    """Serve the frontend single-page UI."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/health")
async def health() -> dict:
    """Health check endpoint reporting model readiness."""
    return {
        "status": "ok",
        "model": "PlantNet (MobileNetV3-Small ONNX)",
        "model_loaded": _session is not None or MODEL_PATH.exists(),
        "runtime": "onnxruntime",
    }


@app.get("/api/samples")
async def list_samples() -> dict:
    """Return up to 4 sample leaf images for quick one-click testing in the UI."""
    if not SAMPLES_DIR.exists():
        return {"samples": []}

    sample_labels = [
        "Dry + Healthy",
        "Dry + Diseased",
        "Moisturized + Healthy",
        "Moisturized + Diseased",
    ]
    samples = []
    for idx, img_path in enumerate(sorted(SAMPLES_DIR.glob("leaf_*.png"))[:4]):
        samples.append({
            "name": img_path.name,
            "label": sample_labels[idx] if idx < len(sample_labels) else img_path.stem,
            "url": f"/samples/{img_path.name}",
        })
    return {"samples": samples}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    """Predict moisturization and disease presence for an uploaded plant image."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(BytesIO(raw_bytes))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file. Please upload a PNG or JPG image.")

    session = get_session()
    result = predict_pil_image_onnx(session, image)

    return {
        "filename": file.filename or "uploaded_image",
        "moisturized": result["moisturized"],
        "moisture_label": "Moisturized" if result["moisturized"] else "Not Moisturized (Dry)",
        "moisture_probability": round(result["moisture_prob"], 4),
        "diseased": result["diseased"],
        "disease_label": "Disease Detected" if result["diseased"] else "No Disease (Healthy)",
        "disease_probability": round(result["disease_prob"], 4),
        "inference_ms": result["inference_ms"],
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
