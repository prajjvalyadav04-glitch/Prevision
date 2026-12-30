import numpy as np

for split in ["train", "val", "test"]:
    with open("data/splits/" + split + ".csv") as f:
        lines = f.read().strip().split("\n")[1:]
    stats = {0: [[], []], 1: [[], []]}
    for line in lines:
        path, label = line.split(",")
        label = int(label)
        name = path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
        feats = np.load("data/features/" + name + ".npy")
        any_skeleton = (np.abs(feats[:, :264]).sum(axis=1) > 0).mean()
        both_skeletons = feats[:, 264].mean()
        stats[label][0].append(any_skeleton)
        stats[label][1].append(both_skeletons)
    for label in [0, 1]:
        print(split, "label", label,
              "| at least one skeleton:", round(float(np.mean(stats[label][0])), 2),
              "| two skeletons:", round(float(np.mean(stats[label][1])), 2))