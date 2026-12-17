"""Dataset loader for plant images (supports CSV datasets and realistic sample generation)."""

import csv
import math
from pathlib import Path
import random
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch.utils.data import Dataset

from model import EVAL_TRANSFORM, IMAGE_SIZE

SampleRecord = Tuple[Path, float, float]


class PlantImageDataset(Dataset):
    """PyTorch Dataset reading (image_path, [moisture, disease]) from a CSV or sample list."""

    def __init__(
        self,
        images_dir: Optional[str] = None,
        labels_csv: Optional[str] = None,
        samples: Optional[List[SampleRecord]] = None,
        transform=EVAL_TRANSFORM,
    ) -> None:
        self.transform = transform
        if samples is not None:
            self.samples = list(samples)
        elif images_dir is not None and labels_csv is not None:
            root = Path(images_dir)
            self.samples = []
            with open(labels_csv, mode="r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.samples.append((
                        root / row["filename"],
                        float(row["moisture"]),
                        float(row["disease"]),
                    ))
        else:
            raise ValueError("Provide either 'samples' or both 'images_dir' and 'labels_csv'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, moisture, disease = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        tensor = self.transform(image)
        target = torch.tensor([moisture, disease], dtype=torch.float32)
        return tensor, target


def load_samples_from_csv(images_dir: str, labels_csv: str) -> List[SampleRecord]:
    """Read (path, moisture, disease) sample records from labels.csv."""
    root = Path(images_dir)
    records: List[SampleRecord] = []
    with open(labels_csv, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append((
                root / row["filename"],
                float(row["moisture"]),
                float(row["disease"]),
            ))
    return records


def _make_synthetic_leaf(moisturized: bool, diseased: bool, rng: random.Random) -> Image.Image:
    """Generate a 160x160 synthetic leaf image with realistic veins, droplets, and lesions."""
    size = IMAGE_SIZE
    # Natural background (soil, shaded foliage, or neutral surface)
    bg_choices = [
        (rng.randint(35, 60), rng.randint(30, 50), rng.randint(25, 42)),
        (rng.randint(28, 48), rng.randint(45, 68), rng.randint(30, 48)),
        (rng.randint(55, 80), rng.randint(55, 78), rng.randint(50, 72)),
    ]
    bg_color = rng.choice(bg_choices)
    img = Image.new("RGB", (size, size), bg_color)
    draw = ImageDraw.Draw(img)

    # Subtle background blotches
    for _ in range(8):
        bx, by = rng.randint(0, size), rng.randint(0, size)
        br = rng.randint(15, 35)
        delta = rng.randint(-12, 12)
        c = tuple(max(0, min(255, ch + delta)) for ch in bg_color)
        draw.ellipse([bx - br, by - br, bx + br, by + br], fill=c)

    # Leaf base palette: hydrated lush green vs dry pale/yellow-brown
    if moisturized:
        leaf_color = (rng.randint(28, 65), rng.randint(135, 195), rng.randint(38, 78))
        vein_color = (rng.randint(55, 95), rng.randint(175, 225), rng.randint(65, 105))
    else:
        leaf_color = (rng.randint(135, 185), rng.randint(130, 168), rng.randint(58, 92))
        vein_color = (rng.randint(115, 155), rng.randint(105, 138), rng.randint(48, 75))

    # Leaf polygon (oval with pointed tip) rotated around center
    cx, cy = size // 2 + rng.randint(-8, 8), size // 2 + rng.randint(-8, 8)
    rx = rng.randint(int(size * 0.24), int(size * 0.34))
    ry = rng.randint(int(size * 0.34), int(size * 0.43))
    angle = rng.uniform(0, 2 * math.pi)
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    def rot(px: float, py: float) -> Tuple[float, float]:
        return cx + px * cos_a - py * sin_a, cy + px * sin_a + py * cos_a

    pts = []
    for k in range(28):
        t = (2 * math.pi * k) / 28
        taper = 0.78 if math.sin(t) > 0 else 1.0
        lx = rx * math.cos(t) * taper
        ly = ry * math.sin(t)
        pts.append(rot(lx, ly))
    draw.polygon(pts, fill=leaf_color)

    # Central midrib + lateral veins
    draw.line([rot(0, -ry * 0.9), rot(0, ry * 0.95)], fill=vein_color, width=2)
    for frac in (-0.5, -0.2, 0.1, 0.4):
        vy = ry * frac
        draw.line([rot(0, vy), rot(rx * 0.72, vy + ry * 0.16)], fill=vein_color, width=1)
        draw.line([rot(0, vy), rot(-rx * 0.72, vy + ry * 0.16)], fill=vein_color, width=1)

    # Disease lesions: chlorotic yellow halo + dark necrotic center + speckles
    if diseased:
        for _ in range(rng.randint(5, 11)):
            lx = rng.uniform(-rx * 0.58, rx * 0.58)
            ly = rng.uniform(-ry * 0.62, ry * 0.62)
            sx, sy = rot(lx, ly)
            r = rng.randint(4, 10)
            halo = (rng.randint(175, 215), rng.randint(165, 195), rng.randint(55, 85))
            core = (rng.randint(48, 85), rng.randint(25, 45), rng.randint(15, 30))
            draw.ellipse([sx - r - 2, sy - r - 2, sx + r + 2, sy + r + 2], fill=halo)
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=core)

    # Moisturized cues: glossy highlights + crisp water droplets with specular shine
    if moisturized:
        for _ in range(rng.randint(7, 15)):
            lx = rng.uniform(-rx * 0.55, rx * 0.55)
            ly = rng.uniform(-ry * 0.6, ry * 0.6)
            dx, dy = rot(lx, ly)
            r = rng.randint(2, 5)
            draw.ellipse([dx - r, dy - r, dx + r, dy + r], fill=(140, 215, 240))
            draw.ellipse([dx - max(1, r // 2), dy - max(1, r // 2), dx, dy], fill=(235, 250, 255))

    img = img.filter(ImageFilter.GaussianBlur(radius=0.45))

    arr = np.array(img, dtype=np.int16)
    noise = np.random.default_rng(rng.randint(0, 10**6)).integers(-7, 8, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def ensure_sample_dataset(
    data_dir: str = "data",
    num_samples: int = 360,
    seed: int = 42,
    force_regenerate: bool = False,
) -> Tuple[str, str]:
    """Create a synthetic sample dataset if missing or when force_regenerate=True."""
    root = Path(data_dir)
    images_dir = root / "images"
    labels_csv = root / "labels.csv"

    if not force_regenerate and labels_csv.exists() and images_dir.exists():
        return str(images_dir), str(labels_csv)

    if force_regenerate and images_dir.exists():
        for old_file in images_dir.glob("leaf_*.png"):
            old_file.unlink()

    images_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    combos = [(0, 0), (0, 1), (1, 0), (1, 1)]

    with open(labels_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "moisture", "disease"])

        for i in range(num_samples):
            moisture, disease = combos[i % len(combos)]
            filename = f"leaf_{i:04d}.png"
            img = _make_synthetic_leaf(bool(moisture), bool(disease), rng)
            img.save(images_dir / filename)
            writer.writerow([filename, moisture, disease])

    return str(images_dir), str(labels_csv)
