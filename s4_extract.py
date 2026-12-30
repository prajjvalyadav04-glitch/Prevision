import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")
pose = mp.solutions.pose.Pose(static_image_mode=True)

MAX_PEOPLE = 2
EMPTY = np.zeros(33 * 4)


def skeleton_numbers(frame, box):
    x1, y1, x2, y2 = box
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return EMPTY
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)
    if res.pose_landmarks is None:
        return EMPTY
    numbers = []
    for p in res.pose_landmarks.landmark:
        numbers.extend([p.x, p.y, p.z, p.visibility])
    return np.array(numbers)


cap = cv2.VideoCapture("data/raw/test.mp4")
all_frames = []
frame_number = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = yolo(frame, classes=[0], verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

    if len(boxes) > 0:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = np.argsort(-areas)
        boxes = boxes[order][:MAX_PEOPLE]

    people = [skeleton_numbers(frame, b) for b in boxes]
    while len(people) < MAX_PEOPLE:
        people.append(EMPTY)

    all_frames.append(np.concatenate(people))

    frame_number += 1
    if frame_number % 20 == 0:
        print("done frames:", frame_number)

cap.release()

data = np.array(all_frames)
print("shape:", data.shape)
print("frames with nobody:", np.sum(np.all(data == 0, axis=1)))
np.save("data/test_keypoints.npy", data)
print("saved")