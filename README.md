<div align="center">

<img src="https://github.com/Hakai99/NeOD/blob/main/NeOD%20assets/NeOD.png" alt="NeOD logo" width="640"/>

# NeOD

**New Object Detector: a YOLO-style, single-stage object detector written in PyTorch**

Train it on any YOLO-format dataset, evaluate it, run detection on images and convert it to TFLite.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)](https://pytorch.org/)
[![Object Detection](https://img.shields.io/badge/task-Object%20Detection-8a2be2)](#what-is-neod)
[![YOLO Format](https://img.shields.io/badge/dataset-YOLO%20format-00b4d8)](#dataset-layout)
[![TFLite](https://img.shields.io/badge/export-TFLite-ff6f00)](#export-to-tflite)
[![Google Colab](https://img.shields.io/badge/Colab-ready-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Transfer Learning](https://img.shields.io/badge/Transfer-Learning-2ea44f)](#train)

</div>

---

## What is NeOD?

NeOD (**New Object Detector**) is a custom object detection model built from scratch in PyTorch. Its backbone, neck, detection head and loss are all written for this project, and it is trained from random weights without any pretrained model.

## What does it do?

Given an image, NeOD finds objects and returns a **bounding box**, a **class name** and a **confidence score** for each one.

```
Image  →  NeOD  →  pothole 0.99  [x1, y1, x2, y2]
```

The code works with any classes. The trained model released with this project detects **one class: `pothole`**.

## How it works

NeOD looks at the whole image **once** and predicts every box in a single pass (single-stage detection).

```
Image 416×416 → Backbone → Neck (FPN + PAN) → Detection head → NMS → Boxes
```

| Part | What it does |
|---|---|
| **Backbone** | CNN with residual blocks and SiLU activation; learns edges, textures and shapes |
| **Neck** | FPN + PAN; combines fine detail with broader context |
| **Detection head** | Anchor-based; 3 anchors per cell on 52×52, 26×26 and 13×13 grids (small, medium and large objects) |
| **Loss** | CIoU box loss, binary cross-entropy for objectness and class |
| **NMS** | Removes duplicate boxes |
| **Training** | AdamW, warm-up then cosine learning rate, flip and colour augmentation |

## Features

- Detection at three scales
- Works with standard YOLO-format datasets
- Training with automatic best-weights saving and **resume** after a disconnect
- **Transfer learning** from earlier NeOD weights
- Evaluation with precision, recall, mAP50 and mAP50-95
- Inference on single images or folders
- TFLite conversion for small devices
- Colab-friendly: weights and logs are saved to Google Drive

## Install

```bash
git clone https://github.com/Hakai99/NeOD
cd NeOD
pip install -r requirements.txt
```

## Dataset layout(YOLO Format)

```
dataset/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Each image has a `.txt` file with the same name, one object per line, values from 0 to 1:

```
class_id x_center y_center width height
```

## Train

Set `CLASS_NAMES` in `config.py` (for example `["pothole"]`), then run:

```bash
python train.py
```

Default settings: **150 epochs, batch size 8, image size 416×416**. They can be changed in `config.py`.

| Task | Command |
|---|---|
| Resume training | `python train.py --resume` |
| Transfer learning | `python train.py --pretrained neod_best.pt` |
| Pipeline self-test | `python selftest.py` |

Weights are saved to `weights/` (`neod_best.pt`, `neod_last.pt` and checkpoints every 50 epochs). Logs go to `runs/run_001/`.

## Evaluate

```bash
python evaluate.py --weights weights/neod_best.pt --split val
```

## Detect

```bash
python inference.py --source image.jpg --weights weights/neod_best.pt
```

Annotated images are saved to `outputs/`.

## Export to TFLite

NeOD weights can be converted with Google's [LiteRT Torch](https://developers.google.com/edge/litert/conversion/pytorch/overview) converter (`pip install litert-torch`). The converted model has:

| | Shape | Meaning |
|---|---|---|
| Input | `[1, 3, 416, 416]` | RGB, values 0 to 1, letterboxed with grey padding |
| Output | `[1, 10647, 5 + classes]` | `cx, cy, w, h, objectness, class scores` |

The output still needs confidence filtering, NMS and mapping the boxes back to the original image.

## Results

These are for the **single-class `pothole` model**, trained from scratch for 150 epochs on 3,345 images.

| Split | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Validation | 397 | 0.871 | 0.590 | 0.754 | 0.494 |
| Test | 198 | 0.847 | 0.589 | 0.726 | 0.482 |

Measured on the PyTorch model with `evaluate.py`; precision and recall at confidence 0.25.

## Limitations

- The released weights detect **potholes only**.
- Recall is about 0.59, so some potholes are missed at the default threshold. Lowering the confidence threshold finds more but adds false alarms.
- Trained from scratch on a single dataset, so accuracy on very different roads, lighting or camera angles may be lower.
- TFLite speed on phones or small boards has not been measured.

## Project structure

```
NeOD/
├── model/       <--- backbone.py, neck.py, detection_head.py
├── core/        <--- loss.py, target.py, iou.py, nms.py
├── config.py
├── dataset.py
├── train.py
├── evaluate.py
├── inference.py
├── selftest.py
├── utils.py
└── requirements.txt
```

## Credits

- Based on ideas from YOLO (box decoding and target matching follow the YOLOv5 approach; YOLOv3 default anchors), ResNet, FPN, PAN and CIoU loss.

## License

This project is licensed under the [MIT License](LICENSE).
