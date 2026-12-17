"""MobileNetV3-Small dual-head CNN for plant moisturization and disease prediction."""

import time
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

IMAGE_SIZE = 160
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Backwards-compatible alias
IMAGE_TRANSFORM = EVAL_TRANSFORM


def build_train_transform() -> transforms.Compose:
    """Data-augmented transform for training on varied real-world leaf photos."""
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _make_head(in_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, 128),
        nn.Hardswish(),
        nn.Dropout(p=0.25),
        nn.Linear(128, 1),
    )


class PlantNet(nn.Module):
    """Transfer-learning MobileNetV3-Small backbone with dual avg+max pooling and task heads."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        feat_dim = backbone.classifier[0].in_features

        self.features = backbone.features
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.norm = nn.LayerNorm(feat_dim * 2)

        self.moisture_head = _make_head(feat_dim * 2)
        self.disease_head = _make_head(feat_dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.features(x)
        avg_vec = self.avg_pool(fmap).flatten(1)
        max_vec = self.max_pool(fmap).flatten(1)
        pooled = self.norm(torch.cat([avg_vec, max_vec], dim=1))
        moisture_logit = self.moisture_head(pooled)
        disease_logit = self.disease_head(pooled)
        return torch.cat([moisture_logit, disease_logit], dim=1)


# Backwards-compatible alias
SimplePlantCNN = PlantNet


def load_model(model_path: str, device: torch.device) -> PlantNet:
    """Load trained PlantNet weights onto the target device."""
    model = PlantNet(pretrained=False).to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_pil_image(
    model: PlantNet,
    image: Image.Image,
    device: torch.device,
    use_tta: bool = True,
) -> dict:
    """Run moisturization and disease inference on a PIL image (with optional flip TTA)."""
    rgb_image = image.convert("RGB")
    base_tensor = EVAL_TRANSFORM(rgb_image)
    if use_tta:
        flipped_tensor = EVAL_TRANSFORM(rgb_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        batch = torch.stack([base_tensor, flipped_tensor], dim=0).to(device)
    else:
        batch = base_tensor.unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(batch).mean(dim=0)
        probs = torch.sigmoid(logits)
    inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

    moisture_prob = probs[0].item()
    disease_prob = probs[1].item()

    return {
        "moisturized": moisture_prob >= 0.5,
        "moisture_prob": moisture_prob,
        "diseased": disease_prob >= 0.5,
        "disease_prob": disease_prob,
        "inference_ms": inference_ms,
    }


def load_image_tensor(image_path: str) -> torch.Tensor:
    """Load an image file as a normalized (1, 3, H, W) tensor."""
    image = Image.open(image_path).convert("RGB")
    return EVAL_TRANSFORM(image).unsqueeze(0)


def export_onnx(model_path: str = "plant_model.pth", onnx_path: str = "plant_model.onnx") -> None:
    """Export trained PlantNet weights to a standalone ONNX file for lightweight serving."""
    model = load_model(model_path, torch.device("cpu"))
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
