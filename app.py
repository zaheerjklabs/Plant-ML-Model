"""FastAPI backend for plant moisturization and disease prediction."""

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
import torch
import uvicorn

from model import SimplePlantCNN, load_model, predict_pil_image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "plant_model.pth"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "data" / "images"

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model: Optional[SimplePlantCNN] = None


def get_model() -> SimplePlantCNN:
    """Return the loaded SimplePlantCNN instance, loading from disk if needed."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model weights (plant_model.pth) not found. Run 'python train.py' first.",
            )
        _model = load_model(str(MODEL_PATH), _device)
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        get_model()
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
        "model": "PlantNet (MobileNetV3-Small)",
        "model_loaded": _model is not None or MODEL_PATH.exists(),
        "device": str(_device),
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

    model = get_model()
    result = predict_pil_image(model, image, _device)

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
