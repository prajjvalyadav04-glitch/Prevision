import os
import cv2

ROOT = "data/hockey"

fight = 0
nonfight = 0
other = 0
fps_values = []
frame_values = []
sizes = set()
broken = []

for folder, subfolders, files in os.walk(ROOT):
    for name in files:
        if not name.lower().endswith((".avi", ".mp4")):
            continue
        path = os.path.join(folder, name)
        lower = name.lower()
        if lower.startswith("fi"):
            fight += 1
        elif lower.startswith("no"):
            nonfight += 1
        else:
            other += 1

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            broken.append(path)
            continue
        fps_values.append(cap.get(cv2.CAP_PROP_FPS))
        frame_values.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        sizes.add((int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        cap.release()

print("fight clips:", fight)
print("non-fight clips:", nonfight)
print("other names:", other)
print("fps min/max:", min(fps_values), max(fps_values))
print("frames min/max:", min(frame_values), max(frame_values))
print("picture sizes:", list(sizes)[:10])
print("clips that would not open:", len(broken))