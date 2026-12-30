import os
import random
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = "C:/Users/HP/Desktop/ufc_crime"
FOLDER = ROOT + "/anomaly/Fighting"
STEP = 90
MIN_HEIGHT = 30

model = YOLO("yolov8n-pose.pt")
for d in ["audit_kept", "audit_removed"]:
    os.makedirs(d, exist_ok=True)

kept = []
removed = []
total = 0
raw_ok = 0

names = sorted(f for f in os.listdir(FOLDER) if f.lower().endswith(".mp4"))
for name in names:
    cap = cv2.VideoCapture(FOLDER + "/" + name)
    k = 0
    while True:
        if not cap.grab():
            break
        if k % STEP == 0:
            ok, frame = cap.retrieve()
            if ok:
                result = model(frame, verbose=False)[0]
                if (result.boxes is not None and len(result.boxes) > 0
                        and result.keypoints is not None and result.keypoints.conf is not None):
                    boxes = result.boxes.xyxy.cpu().numpy()
                    bconf = result.boxes.conf.cpu().numpy()
                    kxy = result.keypoints.xy.cpu().numpy()
                    kconf = result.keypoints.conf.cpu().numpy()
                    for j in range(len(boxes)):
                        total += 1
                        if (kconf[j] > 0.5).sum() < 8:
                            continue
                        raw_ok += 1
                        x1, y1, x2, y2 = boxes[j]
                        torso = all(kconf[j][t] > 0.5 for t in (5, 6, 11, 12))
                        strict = torso and bconf[j] >= 0.5 and (y2 - y1) >= MIN_HEIGHT
                        h, w = frame.shape[:2]
                        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
                        cx2, cy2 = min(w, int(x2)), min(h, int(y2))
                        if cx2 - cx1 < 5 or cy2 - cy1 < 5:
                            continue
                        crop = frame[cy1:cy2, cx1:cx2].copy()
                        points = []
                        for p in range(17):
                            if kconf[j][p] > 0.5:
                                points.append((int(kxy[j][p][0]) - cx1, int(kxy[j][p][1]) - cy1))
                        item = (crop, points)
                        if strict:
                            kept.append(item)
                        else:
                            removed.append(item)
        k += 1
    cap.release()

random.seed(0)
for folder, items in [("audit_kept", kept), ("audit_removed", removed)]:
    for i, (crop, points) in enumerate(random.sample(items, min(20, len(items)))):
        big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        for (px, py) in points:
            cv2.circle(big, (px * 4, py * 4), 4, (0, 255, 0), -1)
        cv2.imwrite(folder + "/" + str(i) + ".jpg", big)

print("detections checked:", total)
print("passed the old rule (8 of 17 points):", raw_ok, "=", round(raw_ok / max(total, 1), 2))
print("kept by the strict rule:", len(kept), "=", round(len(kept) / max(raw_ok, 1), 2), "of the old-rule ones")
print("removed by the strict rule:", len(removed))