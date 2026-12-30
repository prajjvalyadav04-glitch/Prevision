import os
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = "C:/Users/HP/Desktop/ufc_crime"
FOLDER = ROOT + "/anomaly/Fighting"
STEP = 30

annotated = {
    "Fighting003_x264.mp4": (1820, 3103),
    "Fighting018_x264.mp4": (80, 420),
    "Fighting033_x264.mp4": (570, 840),
    "Fighting042_x264.mp4": (290, 1200),
    "Fighting047_x264.mp4": (200, 1830),
}

model = YOLO("yolov8n-pose.pt")
os.makedirs("pose_check_ucf", exist_ok=True)


def new_counts():
    return {"frames": 0, "with_person": 0, "people": 0, "usable": 0}


def add(counts, result):
    counts["frames"] += 1
    if result.boxes is None or len(result.boxes) == 0:
        return
    if result.keypoints is None or result.keypoints.conf is None:
        return
    counts["with_person"] += 1
    conf = result.keypoints.conf.cpu().numpy()
    sizes = (result.boxes.xywh[:, 2] * result.boxes.xywh[:, 3]).cpu().numpy()
    for j in np.argsort(-sizes)[:2]:
        counts["people"] += 1
        if (conf[j] > 0.5).sum() >= 8:
            counts["usable"] += 1


def show(label, c):
    print(label, "| frames checked:", c["frames"],
          "| frames with a person:", round(c["with_person"] / max(c["frames"], 1), 2),
          "| people checked:", c["people"],
          "| usable skeletons:", round(c["usable"] / max(c["people"], 1), 2))


overall = new_counts()
before = new_counts()
during = new_counts()
shown = set()

names = sorted(f for f in os.listdir(FOLDER) if f.lower().endswith(".mp4"))
for i, name in enumerate(names):
    cap = cv2.VideoCapture(FOLDER + "/" + name)
    k = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if k % STEP == 0:
            ok, frame = cap.retrieve()
            if ok:
                result = model(frame, verbose=False)[0]
                add(overall, result)
                if name in annotated:
                    start, end = annotated[name]
                    if k < start:
                        add(before, result)
                    elif k <= end:
                        add(during, result)
                if len(shown) < 12 and name not in shown and result.boxes is not None and len(result.boxes) > 0:
                    picture = cv2.resize(result.plot(), None, fx=2, fy=2)
                    cv2.imwrite("pose_check_ucf/" + name.replace(".mp4", "") + "_" + str(k) + ".jpg", picture)
                    shown.add(name)
        k += 1
    cap.release()
    if (i + 1) % 10 == 0:
        print("done videos:", i + 1, "/", len(names))

show("ALL 50 Fighting videos", overall)
show("5 annotated: BEFORE the fight", before)
show("5 annotated: DURING the fight", during)