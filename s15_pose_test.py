import os
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")


def make_pose(conf, complexity):
    return mp.solutions.pose.Pose(static_image_mode=True,
                                  model_complexity=complexity,
                                  min_detection_confidence=conf)


settings = {
    "A original size, conf 0.5": (make_pose(0.5, 1), None),
    "B enlarged to 256 tall, conf 0.5": (make_pose(0.5, 1), 256),
    "C enlarged, conf 0.3, complexity 2": (make_pose(0.3, 2), 256),
}

os.makedirs("pose_check", exist_ok=True)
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


def try_pose(pose, crop, target_h):
    if target_h is not None:
        scale = target_h / crop.shape[0]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return res.pose_landmarks is not None, crop, res


for label in [1, 0]:
    boxes_total = 0
    found = {name: 0 for name in settings}
    for path in sample_clips(label, 15):
        for fr in frames_of(path):
            boxes = yolo(fr, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy().astype(int)
            if len(boxes) == 0:
                continue
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(-areas)][:2]
            for x1, y1, x2, y2 in boxes:
                crop = fr[max(0, y1):y2, max(0, x1):x2]
                if crop.size == 0:
                    continue
                boxes_total += 1
                for name, (pose, target_h) in settings.items():
                    ok, used, res = try_pose(pose, crop, target_h)
                    if ok:
                        found[name] += 1
                        if name.startswith("C") and saved < 8:
                            mp.solutions.drawing_utils.draw_landmarks(
                                used, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
                            cv2.imwrite("pose_check/example" + str(saved) + ".jpg", used)
                            saved += 1
    print("fight clips" if label == 1 else "non-fight clips", "| people tested:", boxes_total)
    for name in settings:
        print("   ", name, "->", round(found[name] / max(boxes_total, 1), 2))