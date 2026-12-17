"""Train PlantNet (MobileNetV3-Small) with augmentation, differential LR, and best-checkpoint saving."""

import argparse
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import PlantImageDataset, ensure_sample_dataset, load_samples_from_csv
from model import EVAL_TRANSFORM, PlantNet, build_train_transform, export_onnx


def _binary_metrics(preds: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """Return (accuracy, f1_score) for a 1D binary prediction tensor."""
    acc = (preds == targets).float().mean().item()
    tp = ((preds == 1) & (targets == 1)).sum().item()
    fp = ((preds == 1) & (targets == 0)).sum().item()
    fn = ((preds == 0) & (targets == 1)).sum().item()
    denom = (2 * tp + fp + fn)
    f1 = (2 * tp / denom) if denom > 0 else 1.0
    return acc, f1


def evaluate(
    model: PlantNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate validation loss, accuracy, and F1 for both moisturization and disease."""
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += loss.item() * images.size(0)
            all_preds.append((torch.sigmoid(logits) >= 0.5).float().cpu())
            all_targets.append(targets.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    m_acc, m_f1 = _binary_metrics(preds[:, 0], targets[:, 0])
    d_acc, d_f1 = _binary_metrics(preds[:, 1], targets[:, 1])

    return {
        "loss": total_loss / len(targets),
        "moisture_acc": m_acc,
        "moisture_f1": m_f1,
        "disease_acc": d_acc,
        "disease_f1": d_f1,
        "mean_f1": (m_f1 + d_f1) / 2.0,
    }


def train(
    data_dir: str = "data",
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    model_path: str = "plant_model.pth",
    regenerate_samples: bool = False,
) -> None:
    torch.manual_seed(42)
    rng = random.Random(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images_dir, labels_csv = ensure_sample_dataset(
        data_dir=data_dir,
        force_regenerate=regenerate_samples,
    )
    samples = load_samples_from_csv(images_dir, labels_csv)
    rng.shuffle(samples)

    val_size = max(1, int(0.2 * len(samples)))
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]

    train_ds = PlantImageDataset(samples=train_samples, transform=build_train_transform())
    val_ds = PlantImageDataset(samples=val_samples, transform=EVAL_TRANSFORM)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PlantNet(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()

    # Differential LR: gently fine-tune pretrained MobileNetV3 backbone, train heads faster
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": lr * 0.2},
            {"params": model.norm.parameters(), "lr": lr},
            {"params": model.moisture_head.parameters(), "lr": lr},
            {"params": model.disease_head.parameters(), "lr": lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = (-1.0, float("inf"))  # (mean_f1, -val_loss)
    best_metrics = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = total_loss / len(train_ds)
        metrics = evaluate(model, val_loader, criterion, device)

        score = (round(metrics["mean_f1"], 4), -metrics["loss"])
        improved = score > best_score
        if improved:
            best_score = score
            best_metrics = metrics
            torch.save(model.state_dict(), model_path)

        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={metrics['loss']:.4f} | "
            f"moisture_acc={metrics['moisture_acc']:.2%} (F1={metrics['moisture_f1']:.3f}) | "
            f"disease_acc={metrics['disease_acc']:.2%} (F1={metrics['disease_f1']:.3f}){marker}"
        )

    print(
        f"Saved best model to {model_path} "
        f"(val_moisture_acc={best_metrics['moisture_acc']:.2%}, "
        f"val_disease_acc={best_metrics['disease_acc']:.2%}, "
        f"val_loss={best_metrics['loss']:.4f})"
    )

    onnx_path = model_path.rsplit(".", 1)[0] + ".onnx"
    try:
        export_onnx(model_path=model_path, onnx_path=onnx_path)
        print(f"Exported ONNX model to {onnx_path}")
    except Exception as exc:
        print(f"Skipped ONNX export ({exc})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PlantNet (MobileNetV3-Small) moisture & disease model.")
    parser.add_argument("--data-dir", default="data", help="Directory containing images/ and labels.csv")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model-path", default="plant_model.pth")
    parser.add_argument(
        "--regenerate-samples",
        action="store_true",
        help="Regenerate synthetic sample dataset before training",
    )
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        model_path=args.model_path,
        regenerate_samples=args.regenerate_samples,
    )
