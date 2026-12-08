import csv
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

import config as C
from model import NEOD


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(class_names=None):
    names = class_names or C.CLASS_NAMES
    return NEOD(len(names), C.ANCHORS, C.STRIDES)


def save_checkpoint(data, path):
    """Write locally first, then copy, so a disconnect is less likely to corrupt it."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    torch.save(data, tmp)
    shutil.copy(tmp, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)
    os.remove(tmp)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt["class_names"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["class_names"]


def transfer_weights(model, path):
    """Transfer learning: copy every layer whose shape matches (class layers may differ)."""
    src = torch.load(path, map_location="cpu")["model"]
    dst = model.state_dict()
    ok = {k: v for k, v in src.items() if k in dst and v.shape == dst[k].shape}
    model.load_state_dict(ok, strict=False)
    print(f"Transferred {len(ok)}/{len(dst)} tensors from {path}")


def save_config(path):
    cfg = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    Path(path).write_text(json.dumps(cfg, indent=2))


def append_csv(path, row):
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
