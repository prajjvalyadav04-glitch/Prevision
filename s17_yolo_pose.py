import os
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")
os.makedirs("pose_check2", exist_ok=True)
saved = 0


def sample_clips(label, n):
    out = []
    with open("data/splits/train.csv") as f:
        for line in f.read().strip().split("\n")[1:]:
            path, lab = line.split(",")
            if int(lab) == label:
                out.append(path)
            if len(out) == n:
                break
    return out


def frames_of(path):
    cap = cv2.VideoCapture(path)
    frames = []
    for k in (0, 10, 20, 30):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    return frames


for label in [1, 0]:
    people = 0
    usable = 0
    pictures = 0
    for path in sample_clips(label, 15):
        for fr in frames_of(path):
            pictures += 1
            result = model(fr, verbose=False)[0]
            if result.keypoints is None or result.keypoints.conf is None:
                continue
            conf = result.keypoints.conf.cpu().numpy()
            sizes = (result.boxes.xywh[:, 2] * result.boxes.xywh[:, 3]).cpu().numpy()
            for k in np.argsort(-sizes)[:2]:
                people += 1
                if (conf[k] > 0.5).sum() >= 8:
                    usable += 1
            if saved < 8:
                cv2.imwrite("pose_check2/example" + str(saved) + ".jpg", result.plot())
                saved += 1
    name = "fight clips" if label == 1 else "non-fight clips"
    print(name, "| pictures:", pictures, "| people found:", people,
          "| usable skeletons:", usable,
          "| fraction usable:", round(usable / max(people, 1), 2))