import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = "C:/Users/HP/Desktop/ufc_crime"
FOLDER = ROOT + "/anomaly/Fighting"
LABELS = "labels_ucf_A.csv"
OUT = "features_ucf"
TEST_NAMES = {"Fighting003_x264.mp4", "Fighting018_x264.mp4", "Fighting033_x264.mp4",
              "Fighting042_x264.mp4", "Fighting047_x264.mp4"}
EVERY = 3
BEFORE = 30
AFTER = 15
MIN_HEIGHT = 30
ONLY = None

model = YOLO("yolov8n-pose.pt")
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


def is_good(kc, bc, box):
    torso = all(kc[t] > 0.5 for t in (5, 6, 11, 12))
    return (kc > 0.5).sum() >= 8 and torso and bc >= 0.5 and (box[3] - box[1]) >= MIN_HEIGHT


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


def frame_row(result, W, H):
    skeletons = [EMPTY, EMPTY]
    info = [None, None]
    if (result.boxes is not None and len(result.boxes) > 0
            and result.keypoints is not None and result.keypoints.conf is not None):
        boxes = result.boxes.xyxy.cpu().numpy()
        bconf = result.boxes.conf.cpu().numpy()
        kxy = result.keypoints.xy.cpu().numpy()
        kconf = result.keypoints.conf.cpu().numpy()
        good = [j for j in range(len(boxes)) if is_good(kconf[j], bconf[j], boxes[j])]
        if len(good) > 0:
            pair = pick_pair([boxes[j] for j in good])
            for slot, g in enumerate(pair):
                j = good[g]
                skeletons[slot] = person_numbers(kxy[j], kconf[j], boxes[j])
                x1, y1, x2, y2 = boxes[j]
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
    people = sum(1 for item in info if item is not None)
    row = np.concatenate([skeletons[0], skeletons[1], [both, distance], extras])
    return row, people


onsets = {}
with open(LABELS) as f:
    for number, line in enumerate(f.read().strip().split("\n")):
        line = line.strip()
        if line == "" or line.startswith("video,"):
            continue
        parts = line.split(",")
        if len(parts) < 5:
            print("skipping a short line", number + 1, ":", repr(line))
            continue
        try:
            onsets[parts[0]] = float(parts[4])
        except ValueError:
            print("skipping a damaged line", number + 1, ":", repr(line))
all_jobs = [n for n in sorted(onsets) if n not in TEST_NAMES and onsets[n] > 0]
jobs = [n for n in all_jobs if ONLY is None or n in ONLY]
print("usable training videos:", len(all_jobs), "| processing now:", len(jobs))

grand_start = time.time()
total_steps = 0
for name in jobs:
    out_path = OUT + "/" + name.replace(".mp4", ".npz")
    if os.path.exists(out_path):
        continue
    onset = onsets[name]
    cap = cv2.VideoCapture(FOLDER + "/" + name)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    start_frame = int(max(0, onset - BEFORE) * fps)
    end_frame = min(total - 1, int((onset + AFTER) * fps))

    rows = []
    times = []
    counts = [0, 0, 0]
    t0 = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    k = start_frame
    while k <= end_frame:
        if not cap.grab():
            break
        if (k - start_frame) % EVERY == 0:
            ok, frame = cap.retrieve()
            if ok:
                result = model(frame, verbose=False)[0]
                row, people = frame_row(result, W, H)
                rows.append(row)
                times.append(k / fps)
                counts[people] += 1
        k += 1
    cap.release()

    if len(rows) == 0:
        print(name, "| nothing read")
        continue
    np.savez(out_path, feats=np.array(rows), times=np.array(times), onset=onset, fps=fps)
    seconds = time.time() - t0
    total_steps += len(rows)
    print(name, "| onset", onset, "s | steps:", len(rows),
          "| time:", round(seconds, 1), "s | per step:", round(seconds / len(rows), 2), "s",
          "| steps with 0/1/2 people:", counts)

if total_steps > 0:
    per_step = (time.time() - grand_start) / total_steps
    worst = per_step * 450 * len(all_jobs) / 60
    print("rough upper estimate for all", len(all_jobs), "videos:", round(worst, 1), "minutes")