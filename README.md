# Plant Moisturization & Disease Image Classifier

A fast PyTorch transfer-learning model (`PlantNet` built on `MobileNetV3-Small`) that takes a plant leaf image and predicts two binary outputs simultaneously:
1. **Moisturization present**: Yes (`1`) / No (`0`)
2. **Disease present**: Yes (`1`) / No (`0`)

## Architecture Highlights
- **Pretrained `MobileNetV3-Small` backbone** (`160x160` RGB) for fast CPU inference and strong real-world generalization
- **Dual Avg + Max pooling** (`AdaptiveAvgPool2d` + `AdaptiveMaxPool2d`) so the model captures both global leaf hydration tone and localized disease spots
- **Separate task heads** (`moisture_head` and `disease_head`) + flip test-time augmentation (TTA)
- **Data augmentation & best-checkpoint saving** (`AdamW` differential LR, `CosineAnnealingLR`, accuracy & F1 tracking)

## Files
- `app.py` & `inference.py` — FastAPI backend powered by `onnxruntime` + `plant_model.onnx` (lightweight for Vercel serverless deployment)
- `static/` — Web frontend (`index.html`, `style.css`, `app.js`)
- `model.py` — `PlantNet` (`MobileNetV3-Small` dual-head architecture) + ONNX export helper
- `dataset.py` — `PlantImageDataset` CSV loader + 160x160 realistic synthetic leaf generator
- `train.py` — Training loop with augmentation, `BCEWithLogitsLoss`, `AdamW`, F1 evaluation, and ONNX export
- `predict.py` — Single-image (or demo sample) CLI inference script
- `requirements.txt` — Lightweight runtime dependencies (`fastapi`, `onnxruntime`, `pillow`, `numpy`)
- `requirements-train.txt` — Local training dependencies (`torch`, `torchvision`, `onnx`)

## Quick Start

1. Train the model (automatically creates sample images in `data/` if none exist):
   ```powershell
   python train.py
   ```

2. Run the Web App (Backend + Frontend):
   ```powershell
   python app.py
   ```
   Then open http://127.0.0.1:8000 in your browser.

3. Or predict from the CLI:
   ```powershell
   python predict.py
   python predict.py path\to\your_plant_image.jpg
   ```

## Using Your Own Real Plant Images
Put your images inside `data/images/` and create `data/labels.csv` with columns:
```csv
filename,moisture,disease
plant_01.jpg,1,0
plant_02.jpg,0,1
```
Then delete `plant_model.pth` (if present) and run `python train.py`.
