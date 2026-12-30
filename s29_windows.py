import os
import numpy as np

FOLDER = "features_ucf"
STEPS = 40
STRIDE = 5
ESC_SECONDS = 3
INC_SECONDS = 10
NORMAL_GAP = 8
MIN_PRESENT = 0.5

X = []
y = []
vid = []
rel = []
cover = []

names = sorted(f for f in os.listdir(FOLDER) if f.endswith(".npz"))

for v, name in enumerate(names):
    d = np.load(FOLDER + "/" + name)
    feats = d["feats"]
    times = d["times"]
    onset = float(d["onset"])
    present = (np.abs(feats[:, :102]).sum(axis=1) > 0).astype(float)

    for end in range(STEPS - 1, len(feats), STRIDE):
        t_end = times[end] - onset
        if -ESC_SECONDS <= t_end < 0:
            label = 1
        elif 0 <= t_end <= INC_SECONDS:
            label = 2
        elif t_end < -NORMAL_GAP:
            label = 0
        else:
            continue
        X.append(feats[end - STEPS + 1:end + 1])
        y.append(label)
        vid.append(v)
        rel.append(t_end)
        cover.append(present[end - STEPS + 1:end + 1].mean())

X = np.array(X, dtype=np.float32)
y = np.array(y)
vid = np.array(vid)
rel = np.array(rel)
cover = np.array(cover)

np.savez("windows_ucf.npz", X=X, y=y, vid=vid, rel=rel, cover=cover, names=np.array(names))

print("videos:", len(names), "| windows:", len(y), "| window shape:", X.shape)
for c, label in [(0, "Normal"), (1, "Escalating"), (2, "Incident")]:
    mask = y == c
    usable = mask & (cover >= MIN_PRESENT)
    print(label, "| windows:", int(mask.sum()),
          "| videos:", len(set(vid[mask])),
          "| mean person coverage:", round(float(cover[mask].mean()), 2),
          "| usable windows:", int(usable.sum()),
          "| videos with usable:", len(set(vid[usable])))