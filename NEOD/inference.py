"""python inference.py --source image_or_folder [--weights neod_best.pt]"""
import argparse
from pathlib import Path

import torch
from PIL import ImageDraw

import config as C
from core.nms import non_max_suppression
from dataset import EXTS, letterbox, load_image, to_tensor
from utils import get_device, load_model


@torch.no_grad()
def detect(model, img, device, conf=C.CONF_THRES):
    boxed, (sx, sy), (px, py) = letterbox(img, C.IMG_SIZE)
    pred = model.head.decode(model(to_tensor(boxed)[None].to(device)))
    det = non_max_suppression(pred, conf, C.NMS_IOU)[0]
    det[:, [0, 2]] = ((det[:, [0, 2]] - px) / sx).clamp(0, img.width)
    det[:, [1, 3]] = ((det[:, [1, 3]] - py) / sy).clamp(0, img.height)
    return det


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default=f"{C.WEIGHTS_DIR}/neod_best.pt")
    ap.add_argument("--conf", type=float, default=C.CONF_THRES)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    device = get_device()
    model, names = load_model(args.weights, device)
    src = Path(args.source)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found at {src}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = load_image(f)
        det = detect(model, img, device, args.conf)
        draw = ImageDraw.Draw(img)
        for x1, y1, x2, y2, c, k in det.tolist():
            if x2 <= x1 or y2 <= y1:
                continue
            label = f"{names[int(k)]} {c:.2f}"
            draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=3)
            draw.text((x1 + 4, max(0, y1 - 12)), label, fill=(255, 40, 40))
            print(f"{f.name}: {label} [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
        img.save(out / f"{f.stem}_det.jpg")
        print(f"{f.name}: {len(det)} detections")
