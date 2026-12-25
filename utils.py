import json
from pathlib import Path
import numpy as np
import cv2

def read_rgb(path):
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Image not found at {path}.")
    image_rgb = cv2.cvtColor(image_bgr,cv2.COLOR_BGR2RGB)
    return image_rgb

def save_rgb(path, image_rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"Failed to write image to {path}.")

def save_mask(path, mask):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = np.asarray(mask).astype(np.uint8)
    if mask_u8.max(initial=0) <= 1:
        mask_u8 = mask_u8 * 255
    if not cv2.imwrite(str(path), mask_u8):
        raise IOError(f"Could not save mask: {path}")


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
