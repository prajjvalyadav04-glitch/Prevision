import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")
pose = mp.solutions.pose.Pose(static_image_mode=True)
EMPTY = np.zeros(33 * 4)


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


cap = cv2.VideoCapture("data/raw/test2.mp4")
W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

slot_of_id = {}
rows = []
frame_number = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = yolo.track(frame, persist=True, classes=[0], verbose=False)
    found = results[0].boxes

    skeletons = [EMPTY, EMPTY]
    info = [None, None]

    if found.id is not None:
        xyxy = found.xyxy.cpu().numpy().astype(int)
        ids = found.id.cpu().numpy().astype(int)
        for box, tid in zip(xyxy, ids):
            tid = int(tid)
            if tid not in slot_of_id and len(slot_of_id) < 2:
                slot_of_id[tid] = len(slot_of_id)
            if tid not in slot_of_id:
                continue
            slot = slot_of_id[tid]
            x1, y1, x2, y2 = box
            skeletons[slot] = skeleton_numbers(frame, box)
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
        average_height = (info[0][2] + info[1][2]) / 2
        distance = np.sqrt(dx * dx + dy * dy) / average_height

    rows.append(np.concatenate([skeletons[0], skeletons[1], [both, distance], extras]))

    frame_number += 1
    if frame_number % 20 == 0:
        print("done frames:", frame_number)

cap.release()

data = np.array(rows)
print("shape:", data.shape)
both_column = data[:, 264]
distance_column = data[:, 265]
print("frames with both people:", int(both_column.sum()))
if both_column.sum() > 0:
    print("closest distance:", distance_column[both_column == 1].min())
    print("average distance:", distance_column[both_column == 1].mean())
print("ids seen:", slot_of_id)
np.save("data/test2_features.npy", data)
print("saved")