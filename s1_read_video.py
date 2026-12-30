import cv2

cap = cv2.VideoCapture("data/raw/test.mp4")
print("fps:", cap.get(cv2.CAP_PROP_FPS))
print("frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

ret, frame = cap.read()
print("shape:", frame.shape)
cv2.imwrite("frame0.jpg", frame)
cap.release()