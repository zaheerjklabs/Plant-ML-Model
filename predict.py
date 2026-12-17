"""Predict plant moisturization and disease from an image using SimplePlantCNN."""

import argparse
from pathlib import Path
from PIL import Image
import torch

from model import SimplePlantCNN, load_model, predict_pil_image


def predict_image(model: SimplePlantCNN, image_path: str, device: torch.device) -> dict:
    """Run inference on a single image path and return probabilities + Yes/No labels."""
    image = Image.open(image_path)
    result = predict_pil_image(model, image, device)
    result["image"] = image_path
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict plant moisturization & disease on an image.")
    parser.add_argument("image", nargs="?", help="Path to a plant image (optional; runs demo samples if omitted)")
    parser.add_argument("--model-path", default="plant_model.pth", help="Path to trained weights")
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        raise FileNotFoundError(
            f"Model file '{args.model_path}' not found. Run 'python train.py' first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model_path, device)

    image_paths = (
        [args.image]
        if args.image
        else [f"data/images/leaf_{i:04d}.png" for i in range(4)]
    )

    for path in image_paths:
        res = predict_image(model, path, device)
        moisture_label = "YES (Moisturized)" if res["moisturized"] else "NO (Dry)"
        disease_label = "YES (Diseased)" if res["diseased"] else "NO (Healthy)"
        print(
            f"{res['image']} -> "
            f"Moisturization: {moisture_label} ({res['moisture_prob']:.2%}) | "
            f"Disease: {disease_label} ({res['disease_prob']:.2%})"
        )


if __name__ == "__main__":
    main()
