# NeOD Training Guide (Google Colab)

Copy each code block into its own Colab cell and run the cells in order.
Training: **150 epochs, batch size 8, image size 416×416**.

## Before you start

Keep both items **zipped**. Do not upload the unzipped folders to Drive.

| Zip file | What is inside |
|---|---|
| `NEOD.zip` | The `NEOD` code folder, with `model/`, `core/` and the `.py` files |
| `archive.zip` | Your dataset only (YOLO format) |

1. Zip the `NEOD` code folder so the zip contains one folder named `NEOD`, and name the zip `NEOD.zip`.
2. Zip your dataset folders (`train`, `valid`/`val`, `test`, each with `images` and `labels`) and name the zip `archive.zip`. Put only the dataset in it.
3. Upload both zips to the **top level of My Drive**, not inside another folder.
4. In Colab choose **Runtime → Change runtime type → T4 GPU → Save**.
5. Don't use **Run all**. Run one cell at a time and check each output.

### How My Drive should look before training

```
My Drive/
├── NEOD.zip          # code only
└── archive.zip       # dataset only
```

Do not create a `NEOD` folder yourself. Training creates it.

### Inside the zips

```
NEOD.zip
└── NEOD/
    ├── model/    __init__.py, backbone.py, neck.py, detection_head.py
    ├── core/     __init__.py, loss.py, target.py, iou.py, nms.py
    ├── config.py, dataset.py, train.py, evaluate.py
    ├── inference.py, selftest.py, utils.py
    └── requirements.txt

archive.zip
├── train/   images/  labels/
├── valid/   images/  labels/      (or val/)
└── test/    images/  labels/      (optional)
```

### How My Drive looks after training

```
My Drive/
├── NEOD.zip
├── archive.zip
└── NEOD/                         # created by training
    ├── weights/
    │   ├── neod_best.pt          # use this one
    │   ├── neod_last.pt
    │   ├── neod_epoch_050.pt
    │   ├── neod_epoch_100.pt
    │   └── neod_epoch_150.pt
    └── runs/
        └── run_001/
            ├── losses.csv
            ├── config.json
            └── training_log.txt
```

---

## Cell 1: Connect Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

## Cell 2: Unzip the code

```python
!unzip -oq /content/drive/MyDrive/NEOD.zip -d /content
%cd /content/NEOD
```

## Cell 3: Self-test (optional, about a minute)

Trains on made-up images. Continue only if it ends with `SELF-TEST FINISHED`.

```python
!python selftest.py
```

## Cell 4: Prepare the dataset

Change `DATASET` if your zip has another name or is an unzipped folder.
Check the output: the image counts should look right, and `boxes per class id` should show only the class ids you expect.

```python
import os, random, shutil, zipfile
from collections import Counter
from pathlib import Path

DATASET = Path("/content/drive/MyDrive/archive.zip")   # <-- change if needed
if not DATASET.exists():
    raise SystemExit(f"Not found: {DATASET}. Files in My Drive: {os.listdir('/content/drive/MyDrive')}")
if DATASET.is_file():
    SRC = Path("/content/raw")
    shutil.rmtree(SRC, ignore_errors=True)
    zipfile.ZipFile(DATASET).extractall(SRC)
else:
    SRC = DATASET

OUT = Path("/content/data")
os.environ["NEOD_DATA"] = str(OUT)
shutil.rmtree(OUT, ignore_errors=True)
random.seed(42)

images = sorted(p for p in SRC.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
has_val = any({"val", "valid"} & set(p.relative_to(SRC).parts) for p in images)
ids, count, missing = Counter(), Counter(), 0

for n, img in enumerate(images):
    parts = list(img.relative_to(SRC).parts)
    split = "val" if {"val", "valid"} & set(parts) else "train"
    if "test" in parts:
        split = "test"
    elif not has_val and random.random() < 0.2:
        split = "val"

    lp = list(parts)
    if "images" in lp:
        lp[len(lp) - 1 - lp[::-1].index("images")] = "labels"
    label = SRC.joinpath(*lp).with_suffix(".txt")
    if not label.exists():
        missing += 1
        continue

    rows = []
    for line in label.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        c, xy = int(float(v[0])), [min(max(float(x), 0.0), 1.0) for x in v[1:]]
        if len(xy) > 4:  # polygon -> box
            xs, ys = xy[0::2], xy[1::2]
            xy = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
        ids[c] += 1
        rows.append(f"{c} " + " ".join(f"{x:.6f}" for x in xy))

    name = f"{n:06d}"
    for kind in ("images", "labels"):
        (OUT / kind / split).mkdir(parents=True, exist_ok=True)
    shutil.copy(img, OUT / "images" / split / (name + img.suffix.lower()))
    (OUT / "labels" / split / (name + ".txt")).write_text("\n".join(rows))
    count[split] += 1

print("images:", dict(count), "| without label file (skipped):", missing)
print("boxes per class id:", dict(ids))
for y in SRC.rglob("*.yaml"):
    print(y.read_text())
```

## Cell 5: Set your class names

Order must match the class ids in your labels (first name = id 0).

```python
import re, pathlib
CLASSES = ['pothole']   # <-- change for your dataset
p = pathlib.Path('config.py')
p.write_text(re.sub(r'(?m)^CLASS_NAMES = .*$', f'CLASS_NAMES = {CLASSES}', p.read_text()))
```

## Cell 5b: Faster validation (optional)

Scores the model every 5 epochs instead of every epoch. Run before training.

```python
!sed -i 's/^EVAL_EVERY = .*/EVAL_EVERY = 5/' config.py
```

## Cell 6: Train

Takes about 3 to 3.5 hours for 150 epochs on a T4 (about 80 s per epoch). Keep the tab open.

```python
!python train.py
```

Weights and logs are saved to `My Drive/NEOD/weights` and `My Drive/NEOD/runs/run_001`.

## Cell 6 alternate: Resume after a disconnect

1. Reconnect with the GPU.
2. Run cells **1, 2, 4 and 5** (and 5b if you used it).
3. **Don't run Cell 6.** Run this instead:

```python
!python train.py --resume
```

## Cell 7: Evaluate and detect on validation images

```python
!python evaluate.py
!python inference.py --source /content/data/images/val --out /content/outputs
```

## Cell 8: Final score on the test images

Run once, after training is finished.

```python
!python evaluate.py --split test
```

---

## Reading the results

| Best mAP50 | Meaning |
|---|---|
| Below 0.3 | Weak; check labels and data |
| 0.3 to 0.5 | Learning, but misses a lot |
| 0.5 to 0.7 | Good for a model built from scratch |
| Above 0.7 | Very good |

- mAP50 is often near zero for the first few epochs. If it is still near zero around epoch 30, stop and check the labels.
- `neod_best.pt` always keeps the best epoch.

## Training a new dataset

If you already trained once, `neod_last.pt` exists and `train.py` will refuse to start. Move or rename `My Drive/NEOD/weights` and `My Drive/NEOD/runs` first, or change `WEIGHTS_DIR` and `RUN_DIR` in `config.py`.

## Transfer learning (new project)

Set the new classes (Cell 5) and dataset (Cell 4), move the old `weights` and `runs` folders, then train with:

```python
!python train.py --pretrained /content/drive/MyDrive/NEOD_old/weights/neod_best.pt
```

## Files saved to Drive

```
My Drive/NEOD/
├── weights/   neod_best.pt, neod_last.pt, neod_epoch_050.pt, neod_epoch_100.pt, neod_epoch_150.pt
└── runs/run_001/   losses.csv, config.json, training_log.txt
```

Keep a backup copy of `neod_best.pt`.
