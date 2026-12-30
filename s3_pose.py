import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")
frame = cv2.imread("frame0.jpg")

results = yolo(frame, classes=[0], verbose=False)
boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

if len(boxes) == 0:
    print("No person found in this picture.")
else:
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    x1, y1, x2, y2 = boxes[np.argmax(areas)]
    crop = frame[max(0, y1):y2, max(0, x1):x2]

    pose = mp.solutions.pose.Pose(static_image_mode=True)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    if res.pose_landmarks is None:
        print("MediaPipe could not find a skeleton.")
    else:
        points = res.pose_landmarks.landmark
        print("number of points:", len(points))
        print("nose  x:", points[0].x, " y:", points[0].y, " visible:", points[0].visibility)

        mp.solutions.drawing_utils.draw_landmarks(
            crop, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
        cv2.imwrite("pose.jpg", crop)