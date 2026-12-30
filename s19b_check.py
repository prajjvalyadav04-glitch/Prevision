import numpy as np

for split in ["train", "val", "test"]:
    with open("data/splits/" + split + ".csv") as f:
        lines = f.read().strip().split("\n")[1:]
    stats = {0: [[], []], 1: [[], []]}
    for line in lines:
        path, label = line.split(",")
        label = int(label)
        clip = path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
        feats = np.load("data/features_yp/" + clip + ".npy")
        conf0 = feats[:, 2:51:3]
        usable = ((conf0 > 0.5).sum(axis=1) >= 8).mean()
        two = feats[:, 102].mean()
        stats[label][0].append(usable)
        stats[label][1].append(two)
    for label in [0, 1]:
        print(split, "label", label,
              "| first person usable:", round(float(np.mean(stats[label][0])), 2),
              "| two people found:", round(float(np.mean(stats[label][1])), 2))