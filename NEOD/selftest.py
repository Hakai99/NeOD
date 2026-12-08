"""Checks the whole pipeline on made-up images (red squares). Takes a few minutes on a GPU."""
import os
import random
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

root = tempfile.mkdtemp()
for split in ("train", "val"):
    os.makedirs(f"{root}/dataset/images/{split}")
    os.makedirs(f"{root}/dataset/labels/{split}")
    random.seed(0)
    for i in range(16):
        img = Image.new("RGB", (416, 416), (30, 30, 30))
        s = random.randint(60, 150)
        x, y = random.randint(0, 416 - s), random.randint(0, 416 - s)
        ImageDraw.Draw(img).rectangle((x, y, x + s, y + s), fill=(220, 30, 30))
        img.save(f"{root}/dataset/images/{split}/{i}.png")
        with open(f"{root}/dataset/labels/{split}/{i}.txt", "w") as f:
            f.write(f"0 {(x + s / 2) / 416} {(y + s / 2) / 416} {s / 416} {s / 416}\n")

env = dict(os.environ, NEOD_ROOT=root, NEOD_DATA=f"{root}/dataset")
# The self-test always uses a single class, whatever config.py says.
run = ("import sys, runpy, config; config.CLASS_NAMES=['square']; config.EVAL_EVERY=10; "
       "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
for cmd in (["train.py", "--epochs", "80"], ["evaluate.py"],
            ["inference.py", "--source", f"{root}/dataset/images/val/0.png", "--out", f"{root}/out"]):
    subprocess.run([sys.executable, "-c", run, *cmd], env=env, check=True)
print("\nSELF-TEST FINISHED. No errors means the pipeline runs. A mAP50 well above 0 shows it is learning.")
shutil.rmtree(root)
