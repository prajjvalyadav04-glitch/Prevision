import os
import cv2

ROOT = "C:/Users/HP/Desktop/ufc_crime"

groups = {}
broken = []

for folder, subfolders, files in os.walk(ROOT):
    for name in files:
        if not name.lower().endswith((".mp4", ".avi")):
            continue
        path = os.path.join(folder, name)
        group = os.path.relpath(folder, ROOT)

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            broken.append(path)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()

        if group not in groups:
            groups[group] = {"count": 0, "seconds": 0.0, "fps": set(), "sizes": set()}
        groups[group]["count"] += 1
        groups[group]["seconds"] += frames / fps if fps > 0 else 0
        groups[group]["fps"].add(round(fps, 1))
        groups[group]["sizes"].add(size)

for group in sorted(groups):
    g = groups[group]
    print(group, "| videos:", g["count"], "| minutes:", round(g["seconds"] / 60, 1),
          "| fps:", sorted(g["fps"]), "| sizes:", sorted(g["sizes"])[:3])
print("videos that would not open:", len(broken))