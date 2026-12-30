import os
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")
pose = mp.solutions.pose.Pose(static_image_mode=True)
EMPTY = np.zeros(33 * 4)
FRAMES = 40
OUT = "data/features"
os.makedirs(OUT, exist_ok=True)


def skeleton_numbers(frame, box):
    x1, y1, x2, y2 = box
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return EMPTY
    res = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if res.pose_landmarks is None:
        return EMPTY
    numbers = []
    for p in res.pose_landmarks.landmark:
        numbers.extend([p.x, p.y, p.z, p.visibility])
    return np.array(numbers)


def pick_pair(boxes):
    n = len(boxes)
    if n == 0:
        return []
    if n == 1:
        return [boxes[0]]
    best = None
    best_d = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            cx_i = (boxes[i][0] + boxes[i][2]) / 2
            cy_i = (boxes[i][1] + boxes[i][3]) / 2
            cx_j = (boxes[j][0] + boxes[j][2]) / 2
            cy_j = (boxes[j][1] + boxes[j][3]) / 2
            h = ((boxes[i][3] - boxes[i][1]) + (boxes[j][3] - boxes[j][1])) / 2 + 1e-6
            d = np.sqrt((cx_i - cx_j) ** 2 + (cy_i - cy_j) ** 2) / h
            if d < best_d:
                best_d = d
                best = (i, j)
    pair = [boxes[best[0]], boxes[best[1]]]
    pair.sort(key=lambda b: b[0])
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
        results = yolo(frame, classes=[0], verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        pair = pick_pair(boxes)

        skeletons = [EMPTY, EMPTY]
        info = [None, None]
        for slot, box in enumerate(pair):
            skeletons[slot] = skeleton_numbers(frame, box)
            x1, y1, x2, y2 = box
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
        if (i + 1) % 25 == 0:
            print(split, i + 1, "/", len(lines))

print("finished")