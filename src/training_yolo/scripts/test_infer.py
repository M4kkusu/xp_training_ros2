#!/usr/bin/env python3
"""Quick standalone inference check (WSL/Windows)."""
import sys
from pathlib import Path

import cv2
import numpy as np

print('step 1: imports', flush=True)
from ultralytics import YOLO
print('step 2: load', flush=True)
weights = sys.argv[1] if len(sys.argv) > 1 else str(
    Path(__file__).resolve().parent.parent / 'weights' / 'best.pt')
model = YOLO(weights)
print('step 3: predict', flush=True)
img = sys.argv[2] if len(sys.argv) > 2 else str(
    Path(__file__).resolve().parent.parent / 'data' / 'real' / 'real_0005.jpg')
frame = cv2.imread(img)
print('step 4: frame', frame.shape, flush=True)
res = model.predict(frame, conf=0.25, imgsz=640, verbose=False)[0]
print('step 5: result', [(res.names[int(b.cls[0])], round(float(b.conf[0]), 2)) for b in res.boxes], flush=True)
