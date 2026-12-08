"""All NEOD settings. Edit CLASS_NAMES to match your dataset (order = class id)."""
import os

CLASS_NAMES = ["class0"]          # <-- CHANGE, e.g. ["car", "person", "dog"]

DRIVE_ROOT = os.environ.get("NEOD_ROOT", "/content/drive/MyDrive/NEOD")
DATA_DIR = os.environ.get("NEOD_DATA", f"{DRIVE_ROOT}/dataset")
WEIGHTS_DIR = f"{DRIVE_ROOT}/weights"
RUN_DIR = f"{DRIVE_ROOT}/runs/run_001"

IMG_SIZE = 416
BATCH_SIZE = 8
EPOCHS = 150
WORKERS = 2

LR = 1e-3
MIN_LR_FRACTION = 0.01
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 3
SAVE_EVERY = 50
EVAL_EVERY = 1

STRIDES = [8, 16, 32]
ANCHORS = [                       # (width, height) in pixels at 416
    [(10, 13), (16, 30), (33, 23)],
    [(30, 61), (62, 45), (59, 119)],
    [(116, 90), (156, 198), (373, 326)],
]
ANCHOR_MATCH_RATIO = 4.0
BOX_GAIN, OBJ_GAIN, CLS_GAIN = 0.05, 1.0, 0.5
OBJ_BALANCE = [4.0, 1.0, 0.4]

CONF_THRES = 0.25
EVAL_CONF_THRES = 0.001
NMS_IOU = 0.45
