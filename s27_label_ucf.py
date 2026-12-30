import os
import cv2

ROOT = "C:/Users/HP/Desktop/ufc_crime"
FOLDER = ROOT + "/anomaly/Fighting"
ANNOTATOR = "A"
OUT = "labels_ucf_" + ANNOTATOR + ".csv"

names = sorted(f for f in os.listdir(FOLDER) if f.lower().endswith(".mp4"))

done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        for line in f.read().strip().split("\n")[1:]:
            done.add(line.split(",")[0])
else:
    with open(OUT, "w") as f:
        f.write("video,fps,total_frames,onset_frame,onset_seconds\n")

todo = [n for n in names if n not in done]
print("videos left to label:", len(todo))
print("d/a = forward/back 1 s | w/s = forward/back 10 s | f/g = forward/back 5 frames")
print("o = mark onset here | x = clear mark | n = save and next | u = unclear, next | q = quit")

stop = False
for number, name in enumerate(todo):
    if stop:
        break
    cap = cv2.VideoCapture(FOLDER + "/" + name)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    second = int(fps)
    current = 0
    onset = None

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current)
        ok, frame = cap.read()
        if not ok:
            if current == 0:
                break
            current = max(0, current - second)
            continue

        frame = cv2.resize(frame, None, fx=2, fy=2)
        text = "video " + str(number + 1) + "/" + str(len(todo)) + "   t = " + str(round(current / fps, 1)) + " s   frame " + str(current)
        cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if onset is not None:
            cv2.putText(frame, "onset marked at " + str(round(onset / fps, 1)) + " s", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("label tool", frame)
        key = cv2.waitKey(0) & 0xFF

        if key == ord("d"):
            current += second
        elif key == ord("a"):
            current -= second
        elif key == ord("w"):
            current += 10 * second
        elif key == ord("s"):
            current -= 10 * second
        elif key == ord("f"):
            current += 5
        elif key == ord("g"):
            current -= 5
        elif key == ord("o"):
            onset = current
        elif key == ord("x"):
            onset = None
        elif key == ord("n"):
            if onset is None:
                print("mark the onset first with o, or press u if you cannot tell")
            else:
                with open(OUT, "a") as f:
                    f.write(name + "," + str(fps) + "," + str(total) + "," + str(onset) + "," + str(round(onset / fps, 2)) + "\n")
                break
        elif key == ord("u"):
            with open(OUT, "a") as f:
                f.write(name + "," + str(fps) + "," + str(total) + ",-1,-1\n")
            break
        elif key == ord("m"):
            with open(OUT, "a") as f:
                f.write(name + "," + str(fps) + "," + str(total) + ",-2,-2\n")
            break
        elif key == ord("q"):
            stop = True
            break
        current = max(0, min(current, total - 1))
    cap.release()

cv2.destroyAllWindows()
print("finished or stopped")