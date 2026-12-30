import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
frame = cv2.imread("frame0.jpg")

results = model(frame, classes=[0], verbose=False)
boxes = results[0].boxes.xyxy.cpu().numpy()

print("people found:", len(boxes))
print(boxes)

for x1, y1, x2, y2 in boxes.astype(int):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imwrite("detected.jpg", frame)