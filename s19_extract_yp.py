import os
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")
FRAMES = 40
OUT = "data/features_yp"
os.makedirs(OUT, exist_ok=True)
EMPTY = np.zeros(17 * 3)


def person_numbers(points_xy, points_conf, box):
    x1, y1, x2, y2 = box
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    numbers = []
    for (px, py), c in zip(points_xy, points_conf):
        if c < 0.3:
            numbers.extend([0.0, 0.0, float(c)])
        else:
            numbers.extend([(px - x1) / w, (py - y1) / h, float(c)])
    return np.array(numbers)


def pick_pair(boxes):
    n = len(boxes)
    if n == 0:
        return []
    if n == 1:
        return [0]
    best = (0, 1)
    best_d = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            cxi = (boxes[i][0] + boxes[i][2]) / 2
            cyi = (boxes[i][1] + boxes[i][3]) / 2
            cxj = (boxes[j][0] + boxes[j][2]) / 2
            cyj = (boxes[j][1] + boxes[j][3]) / 2
            h = ((boxes[i][3] - boxes[i][1]) + (boxes[j][3] - boxes[j][1])) / 2 + 1e-6
            d = np.sqrt((cxi - cxj) ** 2 + (cyi - cyj) ** 2) / h
            if d < best_d:
                best_d = d
                best = (i, j)
    pair = [best[0], best[1]]
    pair.sort(key=lambda k: boxes[k][0])
    return pair


def clip_features(path):
    cap = cv2.VideoCapture(path)
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    rows = []
    while len(rows) < FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        result = model(frame, verbose=False)[0]

        skeletons = [EMPTY, EMPTY]
        info = [None, None]
        if (result.boxes is not None and len(result.boxes) > 0
                and result.keypoints is not None and result.keypoints.conf is not None):
            boxes = result.boxes.xyxy.cpu().numpy()
            kxy = result.keypoints.xy.cpu().numpy()
            kconf = result.keypoints.conf.cpu().numpy()
            pair = pick_pair(boxes)
            for slot, k in enumerate(pair):
                skeletons[slot] = person_numbers(kxy[k], kconf[k], boxes[k])
                x1, y1, x2, y2 = boxes[k]
                info[slot] = ((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1)

        both = 0.0
        distance = 0.0
        extras = []
        for item in info:
            if item is None:
                extras.extend([0.0, 0.0, 0.0])
            else:
                extras.extend([item[0] / W, item[1] / H, item[2] / H])
        if info[0] is not None and info[1] is not None:
            both = 1.0
            dx = info[0][0] - info[1][0]
            dy = info[0][1] - info[1][1]
            avg_h = (info[0][2] + info[1][2]) / 2 + 1e-6
            distance = np.sqrt(dx * dx + dy * dy) / avg_h

        rows.append(np.concatenate([skeletons[0], skeletons[1], [both, distance], extras]))
    cap.release()
    return np.array(rows)


for split in ["train", "val", "test"]:
    with open("data/splits/" + split + ".csv") as f:
        lines = f.read().strip().split("\n")[1:]
    for i, line in enumerate(lines):
        path, label = line.split(",")
        name = os.path.basename(path).rsplit(".", 1)[0]
        out_path = os.path.join(OUT, name + ".npy")
        if os.path.exists(out_path):
            continue
        feats = clip_features(path)
        if len(feats) < FRAMES:
            print("skipped (too short):", path)
            continue
        np.save(out_path, feats)
        if (i + 1) % 50 == 0:
            print(split, i + 1, "/", len(lines))

print("finished")