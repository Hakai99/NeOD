"""Train NEOD.  python train.py [--resume] [--pretrained old.pt]"""
import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import config as C
from core.loss import DetectionLoss
from dataset import YoloDataset, collate
from evaluate import evaluate
from utils import (append_csv, build_model, get_device, save_checkpoint, save_config,
                   seed_everything, transfer_weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--resume", action="store_true", help="continue from neod_last.pt")
    ap.add_argument("--pretrained", help="NEOD weights for transfer learning")
    args = ap.parse_args()
    C.EPOCHS, C.BATCH_SIZE = args.epochs, args.batch

    seed_everything()
    device = get_device()
    print("Device:", device)
    weights, run = Path(C.WEIGHTS_DIR), Path(C.RUN_DIR)
    last = weights / "neod_last.pt"
    if not args.resume and last.exists():
        raise SystemExit(f"{last} already exists. Use --resume, or change WEIGHTS_DIR/RUN_DIR in config.py.")

    train_set, val_set = YoloDataset("train", augment=True), YoloDataset("val")
    train_loader = DataLoader(train_set, args.batch, shuffle=True, num_workers=C.WORKERS,
                              collate_fn=collate, pin_memory=True,
                              drop_last=len(train_set) > args.batch)
    val_loader = DataLoader(val_set, args.batch, num_workers=C.WORKERS, collate_fn=collate)

    model = build_model().to(device)
    if args.pretrained:
        transfer_weights(model, args.pretrained)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": C.WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=C.LR)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    criterion = DetectionLoss(model.head)

    start, best = 0, -1.0
    if args.resume:
        ck = torch.load(last, map_location="cpu")
        if ck["class_names"] != C.CLASS_NAMES:
            raise SystemExit("CLASS_NAMES differ from the checkpoint.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"], ck["best"]
        print(f"Resuming after epoch {start}")

    run.mkdir(parents=True, exist_ok=True)
    save_config(run / "config.json")
    steps = len(train_loader)
    warmup = max(1, C.WARMUP_EPOCHS * steps)

    for epoch in range(start, args.epochs):
        model.train()
        t0, total, parts = time.time(), 0.0, torch.zeros(3)
        for step, (imgs, targets) in enumerate(train_loader):
            it = epoch * steps + step
            cos = C.MIN_LR_FRACTION + (1 - C.MIN_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * epoch / args.epochs))
            lr = C.LR * cos * min(1.0, (it + 1) / warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(imgs)
            loss, items = criterion(outputs, targets)
            if not torch.isfinite(loss):
                raise SystemExit(f"Loss became {loss.item()} at epoch {epoch + 1}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            parts += items.cpu()

        n = epoch + 1
        parts /= steps
        row = {"epoch": n, "loss": total / steps, "box": parts[0].item(), "obj": parts[1].item(),
               "cls": parts[2].item(), "lr": lr, "precision": "", "recall": "", "map50": "", "map": ""}
        fitness = None
        if n % C.EVAL_EVERY == 0 or n == args.epochs:
            m = evaluate(model, val_loader, device)
            row.update({k: m[k] for k in ("precision", "recall", "map50", "map")})
            fitness = 0.1 * m["map50"] + 0.9 * m["map"]
        append_csv(run / "losses.csv", row)
        msg = (f"epoch {n}/{args.epochs} loss {row['loss']:.4f} "
               f"mAP50 {row['map50'] if fitness is None else round(row['map50'], 4)} "
               f"({time.time() - t0:.0f}s)")
        print(msg)
        with open(run / "training_log.txt", "a") as f:
            f.write(msg + "\n")

        improved = fitness is not None and fitness > best
        if improved:
            best = fitness
        ck = {"epoch": n, "best": best, "class_names": C.CLASS_NAMES, "model": model.state_dict(),
              "optimizer": opt.state_dict(), "scaler": scaler.state_dict()}
        save_checkpoint(ck, last)
        slim = {k: ck[k] for k in ("epoch", "class_names", "model")}
        if improved:
            save_checkpoint(slim, weights / "neod_best.pt")
        if n % C.SAVE_EVERY == 0:
            save_checkpoint(slim, weights / f"neod_epoch_{n:03d}.pt")


if __name__ == "__main__":
    main()
