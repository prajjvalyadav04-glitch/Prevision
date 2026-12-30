import os
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

FOLDER = "data/rwf_samples"
STEP = 5

detector = YOLO("yolov8n.pt")
pose_model = YOLO("yolov8n-pose.pt")
mp_pose = mp.solutions.pose.Pose(static_image_mode=True,
                                 model_complexity=2,
                                 min_detection_confidence=0.3)
os.makedirs("pose_check3", exist_ok=True)


def mediapipe_found(frame, box):
    x1, y1, x2, y2 = box
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return False
    scale = 256 / crop.shape[0]
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res = mp_pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return res.pose_landmarks is not None


names = sorted(f for f in os.listdir(FOLDER) if f.lower().endswith((".avi", ".mp4")))
print("videos found:", len(names))

for name in names:
    path = os.path.join(FOLDER, name)
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    mp_people = 0
    mp_ok = 0
    yp_people = 0
    yp_ok = 0
    saved = 0

    for k in range(0, total, STEP):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = cap.read()
        if not ok:
            break

        boxes = detector(frame, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy().astype(int)
        if len(boxes) > 0:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            for box in boxes[np.argsort(-areas)][:2]:
                mp_people += 1
                if mediapipe_found(frame, box):
                    mp_ok += 1

        result = pose_model(frame, verbose=False)[0]
        if result.keypoints is not None and result.keypoints.conf is not None:
            conf = result.keypoints.conf.cpu().numpy()
            sizes = (result.boxes.xywh[:, 2] * result.boxes.xywh[:, 3]).cpu().numpy()
            for j in np.argsort(-sizes)[:2]:
                yp_people += 1
                if (conf[j] > 0.5).sum() >= 8:
                    yp_ok += 1
            if saved < 3:
                out_name = name.rsplit(".", 1)[0] + "_" + str(k) + ".jpg"
                cv2.imwrite(os.path.join("pose_check3", out_name), result.plot())
                saved += 1

    cap.release()
    print(name, "|", w, "x", h, "|", round(fps, 1), "fps |", round(total / fps, 1), "seconds")
    print("    MediaPipe (recipe C): people", mp_people, "| skeleton found", round(mp_ok / max(mp_people, 1), 2))
    print("    YOLO-pose: people", yp_people, "| usable skeleton", round(yp_ok / max(yp_people, 1), 2))