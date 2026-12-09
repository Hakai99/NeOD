# NeOD Training Guide (Google Colab)

Copy each code block into its own Colab cell and run the cells in order, exactly as in the NeOD notebook.
Training: **150 epochs, batch size 8, image size 416×416**.

**Parts:** A. Setup and training · B. Test on unseen images · C. Convert to TFLite · D. Transfer learning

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

# Part A: Setup and training

## Cell 1: Connect Google Drive

```python
# Cell 1

from google.colab import drive
drive.mount('/content/drive')
```

## Cell 2: Unzip the code

```python
# Cell 2

!unzip -oq /content/drive/MyDrive/NEOD.zip -d /content
%cd /content/NEOD
```

## Cell 3: Self-test (optional)

Trains on made-up images. Continue only if it ends with `SELF-TEST FINISHED`.

```python
# Cell 3

# Self-test on made-up images.
!python selftest.py
```

## Cell 4: Prepare the dataset

Change `DATASET` if your zip has another name. Check the output: image counts should look right, and `boxes per class id` should show only the ids you expect.

```python
# Cell 4

# Prepare the pothole dataset from Drive
import os, random, shutil
from collections import Counter
from pathlib import Path

import zipfile
# Your downloaded dataset in Drive: the zip file, or an unzipped folder
DATASET = Path("/content/drive/MyDrive/archive.zip")   # <-- change if your name or location differs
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

Order must match the class ids in your labels (first name = id 0). Change `['pothole']` for your dataset.

```python
# Cell 5

import re, pathlib
p = pathlib.Path('config.py')
p.write_text(re.sub(r'(?m)^CLASS_NAMES = .*$', "CLASS_NAMES = ['pothole']", p.read_text()))
```

## Cell 6: Training

About 3 to 3.5 hours for 150 epochs on a T4 (about 80 s per epoch). Keep the tab open.

```python
# Cell 6(training)

!python train.py
```

Saved to `My Drive/NEOD/weights` and `My Drive/NEOD/runs/run_001`.

## Cell 6 alternate: Resume after a disconnect

Reconnect with the GPU, run cells **1, 2, 4 and 5**, skip Cell 6, then run:

```python
!python train.py --resume
```

## Cell 7: Evaluate and detect on validation images

```python
# Cell 7

!python evaluate.py
!python inference.py --source /content/data/images/val --out /content/outputs
```

## Cell 8: Final score on the test images

Run once, after training is finished.

```python
# Cell 8

# Final score on the test images (run after training is finished)
!python evaluate.py --split test
```

### Reading the results

| Best mAP50 | Meaning |
|---|---|
| Below 0.3 | Weak; check labels and data |
| 0.3 to 0.5 | Learning, but misses a lot |
| 0.5 to 0.7 | Good for a model built from scratch |
| Above 0.7 | Very good |

mAP50 is often near zero for the first few epochs. If it is still near zero around epoch 30, stop and check the labels. `neod_best.pt` always keeps the best epoch.

---

# Part B: Test on unseen images (gallery picker)

**Step 1:** run notebook cells **1 and 2** (training is not needed).

## Gallery image picker + prediction

Opens a Gradio app with a public link. Pick a photo and it shows the detections. Anyone with the link can use it while it runs. The result text looks for the word `pothole`, so for other classes change `pothole` in the `re.findall` line and in the title.

```python
# =========================================#
# NEOD - GALLERY IMAGE PICKER + PREDICTION #
# =========================================#

!pip -q install gradio

import gradio as gr
import subprocess
import sys
from pathlib import Path
from PIL import Image
import shutil
import re

%cd /content/NEOD

WEIGHTS = "/content/drive/MyDrive/NEOD/weights/neod_best.pt"
OUTPUT_DIR = Path("/content/neod_gallery_output")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def predict(image):
    if image is None:
        return None, "Please select an image."

    # Save selected gallery image
    input_path = Path("/content/neod_gallery_input.jpg")
    Image.fromarray(image).convert("RGB").save(input_path)

    # Clear previous result
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Run your existing NEOD inference
    result = subprocess.run(
        [
            sys.executable,
            "inference.py",
            "--source", str(input_path),
            "--weights", WEIGHTS,
            "--out", str(OUTPUT_DIR)
        ],
        capture_output=True,
        text=True
    )

    output_files = list(OUTPUT_DIR.glob("*"))

    # Find generated prediction image
    prediction = None
    for f in output_files:
        if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
            prediction = Image.open(f)
            break

    # Extract detection information from inference output
    console = result.stdout + "\n" + result.stderr

    detections = re.findall(
        r"pothole\s+([0-9]*\.?[0-9]+)",
        console,
        re.IGNORECASE
    )

    if detections:
        confidences = [float(x) for x in detections]
        best = max(confidences)

        text = (
            f"NEOD detected {len(confidences)} pothole(s)\n"
            f"Highest confidence: {best:.2f} ({best*100:.1f}%)"
        )
    else:
        text = "NEOD detected no pothole."

    return prediction, text


# image picker
app = gr.Interface(
    fn=predict,
    inputs=gr.Image(
        type="numpy",
        label="Select an Unseen Image"
    ),
    outputs=[
        gr.Image(label="NEOD Prediction"),
        gr.Textbox(label="Detection Result")
    ],
    title="NEOD — Pothole Detection",
    description="Select an unseen image and run your trained NEOD detector.",
    examples=None
)

app.launch(share=True)
```

---

# Part C: Convert to TFLite

**Step 1 (Build model):** run notebook cells **1 and 2**.

## Cell 9: Install the converter

```python
# CELL 9 (CONVERTER)
!pip -q install litert-torch
```

If Colab asks you to restart the session, restart it and run cells 1 and 2 again.

## Verify the converter

```python
# VERIFY LITER TORCH COVERTER INSTALLATION
import litert_torch
print("litert_torch is ready")
```

## Cell 10: Build the model from trained weights and convert

The `# no pow` line avoids an operation the converter does not support. `Max difference` should be 0 or very close to it.

```python
# CELL 10 (MODEL BUILDING BY TRAINED WEIGHTS)

import sys, torch
sys.path.insert(0, "/content/NEOD")
import litert_torch
from utils import load_model

DIR = "/content/drive/MyDrive/NEOD/weights"
model, names = load_model(f"{DIR}/neod_best.pt", torch.device("cpu"))

class Export(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        for i, s in enumerate(m.head.strides):
            n = 416 // s
            gy, gx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            self.register_buffer(f"grid{i}", torch.stack((gx, gy), -1).float().view(1, 1, n, n, 2))
            self.register_buffer(f"anc{i}", m.head.anchors[i].clone().view(1, 3, 1, 1, 2))

    def forward(self, x):
        head = self.m.head
        results = []
        for i, p in enumerate(self.m(x)):
            s = torch.sigmoid(p)
            xy = (s[..., 0:2] * 2 - 0.5 + getattr(self, f"grid{i}")) * float(head.strides[i])
            t = s[..., 2:4] * 2
            wh = t * t * getattr(self, f"anc{i}")      # no pow
            cls = s[..., 5:] if head.nc > 1 else torch.ones_like(s[..., 5:])
            out = torch.cat((xy, wh, s[..., 4:5], cls), -1)
            results.append(out.reshape(1, -1, head.no))
        return torch.cat(results, 1)

wrapper = Export(model).eval()
dummy = torch.rand(1, 3, 416, 416)

# Check that the new version matches the original
with torch.no_grad():
    diff = (wrapper(dummy) - model.head.decode(model(dummy))).abs().max().item()
print("Max difference:", diff)

litert_torch.convert(wrapper, (dummy,)).export(f"{DIR}/neod_best.tflite")
print("Saved:", f"{DIR}/neod_best.tflite")
```

## Cell 11: Test the TFLite model on an unseen image

```python
# CELL 11 (TEST MODEL ON UNSEEN IMAGE)

import sys
sys.path.insert(0, "/content/NEOD")

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from google.colab import files
from PIL import ImageDraw, ImageFont
from IPython.display import display
from dataset import load_image, letterbox, to_tensor
from core.nms import non_max_suppression

# Settings
TFLITE = "/content/drive/MyDrive/NEOD/weights/neod_best.tflite"
names = ["pothole"]
CONF = 0.25    # lower finds more, higher gives fewer false alarms
IOU = 0.45     # for removing duplicate boxes

# Load the TFLite model
it = Interpreter(model_path=TFLITE)
it.allocate_tensors()
inp = it.get_input_details()[0]
out = it.get_output_details()[0]
print("Model loaded")

# Pick image(s) and detect
for filename in files.upload():
    img = load_image(filename)
    boxed, (sx, sy), (px, py) = letterbox(img, 416)

    x = to_tensor(boxed)[None].numpy().astype(np.float32)
    it.set_tensor(inp["index"], x)
    it.invoke()
    pred = torch.from_numpy(it.get_tensor(out["index"]).copy())
    det = non_max_suppression(pred, CONF, IOU)[0]

    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=max(16, img.width // 35))
    thick = max(3, img.width // 200)
    count = 0

    for x1, y1, x2, y2, score, cls in det.tolist():
        # Map the box back to the original image
        x1, x2 = max(0, (x1 - px) / sx), min(img.width, (x2 - px) / sx)
        y1, y2 = max(0, (y1 - py) / sy), min(img.height, (y2 - py) / sy)
        if x2 <= x1 or y2 <= y1:
            continue
        count += 1

        # Box
        draw.rectangle((x1, y1, x2, y2), outline="red", width=thick)

        # Label
        label = f"{names[int(cls)]} {score:.2f}"
        l, t, r, b = draw.textbbox((0, 0), label, font=font)
        w, h = r - l + 10, b - t + 10
        top = max(0, y1 - h)
        draw.rectangle((x1, top, x1 + w, top + h), fill="red")
        draw.text((x1 + 5 - l, top + 5 - t), label, fill="white", font=font)
        print(f"  {label}")

    print(f"{filename}: {count} pothole(s) found")
    img.thumbnail((900, 900))
    display(img)
```

TFLite file: `My Drive/NEOD/weights/neod_best.tflite`. Input `[1, 3, 416, 416]`, output `[1, 10647, 5 + classes]`. If `ai_edge_litert` is missing, run `!pip -q install ai-edge-litert`.

---

# Part D: Transfer learning

Reuse the weights of a finished NeOD model to train on a new dataset or new classes. The layers that fit are copied; layers that depend on the number of classes start fresh.

**Before you start**

1. Keep the old model safe: download `neod_best.pt`, or move it to `My Drive/NEOD_old/weights/neod_best.pt`.
2. Move or rename the old `My Drive/NEOD/weights` and `My Drive/NEOD/runs` folders. Otherwise `train.py` refuses to start because `neod_last.pt` exists.
3. Upload the new dataset as a zip (for example `archive.zip`, replacing the old one or using a new name and changing `DATASET` in Cell 4).

**Run these cells in order**

1. **Cell 1** (connect Drive) and **Cell 2** (unzip the code), as above.
2. **Cell 4** (prepare the new dataset). Check the counts and class ids.
3. **Cell 5** with the new classes, for example:

```python
import re, pathlib
CLASSES = ['pothole', 'crack', 'manhole']   # <-- your new classes, in label-id order
p = pathlib.Path('config.py')
p.write_text(re.sub(r'(?m)^CLASS_NAMES = .*$', f'CLASS_NAMES = {CLASSES}', p.read_text()))
```

4. **Train with the old weights:**

```python
!python train.py --pretrained /content/drive/MyDrive/NEOD_old/weights/neod_best.pt
```

You should see a line like `Transferred N/M tensors from ...`.

5. Then evaluate (Cell 7 and Cell 8) and test as in Parts B and C.

If Colab disconnects, run cells 1, 2, 4 and 5 again and use `!python train.py --resume`.

**Tips**

- The new dataset must label **all** the classes you want, including old ones such as `pothole`, or the model may forget them.
- Transfer learning helps most when the new task looks similar to the old one (for example other road damage).
- Compare mAP50 with a run from scratch if you can.

---

## Files saved to Drive

```
My Drive/NEOD/
├── weights/   neod_best.pt, neod_last.pt, neod_epoch_050.pt, neod_epoch_100.pt, neod_epoch_150.pt, neod_best.tflite
└── runs/run_001/   losses.csv, config.json, training_log.txt
```

Keep a backup copy of `neod_best.pt`.
