import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")
pose = mp.solutions.pose.Pose(static_image_mode=True)
CONNECTIONS = mp.solutions.pose.POSE_CONNECTIONS
COLORS = [(0, 255, 0), (0, 0, 255)]

cap = cv2.VideoCapture("data/raw/test.mp4")
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

frame_number = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    clean = frame.copy()
    results = yolo(clean, classes=[0], verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

    if len(boxes) > 0:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[np.argsort(-areas)][:2]

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1 = max(0, x1)
        y1 = max(0, y1)
        color = COLORS[i]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        crop = clean[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        res = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks is None:
            continue

        points = []
        for p in res.pose_landmarks.landmark:
            px = int(x1 + p.x * (x2 - x1))
            py = int(y1 + p.y * (y2 - y1))
            points.append((px, py))

        for a, b in CONNECTIONS:
            cv2.line(frame, points[a], points[b], color, 2)
        for pt in points:
            cv2.circle(frame, pt, 3, color, -1)

    cv2.putText(frame, "frame " + str(frame_number) + "  people " + str(len(boxes)),
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    out.write(frame)
    frame_number += 1

cap.release()
out.release()
print("saved output.mp4")