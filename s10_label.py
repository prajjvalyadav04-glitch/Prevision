import cv2
import os

VIDEO = "data/raw/test2.mp4"
LABELS = "data/labels.csv"

cap = cv2.VideoCapture(VIDEO)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
current = 0
onset = None

print("d = next frame, a = previous frame, w = forward 10, s = back 10")
print("o = mark start of violence here, n = no violence in this clip, q = save and quit")

while True:
    cap.set(cv2.CAP_PROP_POS_FRAMES, current)
    ok, frame = cap.read()
    if not ok:
        break

    height, width = frame.shape[:2]
    if width > 1000:
        scale = 1000 / width
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)))

    seconds = current / fps
    text = "frame " + str(current) + "/" + str(total - 1) + "   " + str(round(seconds, 2)) + " s"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    if onset is not None:
        note = "no violence" if onset == -1 else "violence starts at frame " + str(onset)
        cv2.putText(frame, note, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("label tool", frame)
    key = cv2.waitKey(0) & 0xFF

    if key == ord("d"):
        current = min(current + 1, total - 1)
    elif key == ord("a"):
        current = max(current - 1, 0)
    elif key == ord("w"):
        current = min(current + 10, total - 1)
    elif key == ord("s"):
        current = max(current - 10, 0)
    elif key == ord("o"):
        onset = current
    elif key == ord("n"):
        onset = -1
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

if onset is None:
    print("nothing saved: you did not mark this clip")
else:
    is_new = not os.path.exists(LABELS)
    with open(LABELS, "a") as f:
        if is_new:
            f.write("clip,fps,total_frames,onset_frame\n")
        f.write(VIDEO + "," + str(fps) + "," + str(total) + "," + str(onset) + "\n")
    print("saved:", VIDEO, "onset frame", onset)