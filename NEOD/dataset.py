"""Loads images + YOLO label files (class cx cy w h, normalised)."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

import config as C

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def letterbox(img, size):
    """Resize keeping aspect ratio, pad to a square. Returns image, scale, pad."""
    w, h = img.size
    r = size / max(w, h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    pad = ((size - nw) // 2, (size - nh) // 2)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), pad)
    return canvas, (nw / w, nh / h), pad


def load_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def to_tensor(img):
    return torch.from_numpy(np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)


def read_labels(path, num_classes):
    rows = []
    if path.exists():
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            v = [float(x) for x in line.split()]
            if len(v) != 5:
                raise ValueError(f"{path}:{n}: expected 'class cx cy w h'")
            if not (v[0].is_integer() and 0 <= v[0] < num_classes):
                raise ValueError(f"{path}:{n}: class {v[0]} invalid; check CLASS_NAMES in config.py")
            if any(x < 0 or x > 1.001 for x in v[1:]):
                raise ValueError(f"{path}:{n}: coordinates must be normalised to 0-1")
            if v[3] > 0 and v[4] > 0:
                rows.append(v)
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


class YoloDataset(Dataset):
    def __init__(self, split, augment=False):
        img_dir = Path(C.DATA_DIR) / "images" / split
        lbl_dir = Path(C.DATA_DIR) / "labels" / split
        self.files = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in EXTS)
        if not self.files:
            raise FileNotFoundError(f"No images found in {img_dir}")
        paths = [lbl_dir / p.relative_to(img_dir).with_suffix(".txt") for p in self.files]
        self.labels = [read_labels(p, len(C.CLASS_NAMES)) for p in paths]
        boxes = sum(len(l) for l in self.labels)
        if boxes == 0:
            raise ValueError(f"No boxes found for '{split}'. Check {lbl_dir}")
        print(f"{split}: {len(self.files)} images, {boxes} boxes")
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = load_image(self.files[i])
        lab = self.labels[i].copy()
        w, h = img.size
        img, (sx, sy), (px, py) = letterbox(img, C.IMG_SIZE)
        # normalised original -> normalised letterboxed
        lab[:, 1] = (lab[:, 1] * w * sx + px) / C.IMG_SIZE
        lab[:, 2] = (lab[:, 2] * h * sy + py) / C.IMG_SIZE
        lab[:, 3] *= w * sx / C.IMG_SIZE
        lab[:, 4] *= h * sy / C.IMG_SIZE
        if self.augment:
            if random.random() < 0.5:
                img = ImageOps.mirror(img)
                lab[:, 1] = 1 - lab[:, 1]
            for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                img = enhancer(img).enhance(random.uniform(0.7, 1.3))
        return to_tensor(img), torch.from_numpy(lab)


def collate(batch):
    imgs, labs = zip(*batch)
    targets = [torch.cat((torch.full((len(l), 1), float(i)), l), 1) for i, l in enumerate(labs)]
    return torch.stack(imgs), torch.cat(targets)
