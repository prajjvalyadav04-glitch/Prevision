import os
import numpy as np

ROOT = "data/hockey"
rng = np.random.default_rng(42)

fights = []
nonfights = []
for folder, subfolders, files in os.walk(ROOT):
    for name in files:
        if not name.lower().endswith((".avi", ".mp4")):
            continue
        path = os.path.join(folder, name)
        if name.lower().startswith("fi"):
            fights.append(path)
        elif name.lower().startswith("no"):
            nonfights.append(path)

fights.sort()
nonfights.sort()
print("fight:", len(fights), " non-fight:", len(nonfights))

os.makedirs("data/splits", exist_ok=True)
lines = {"train": [], "val": [], "test": []}

for label, paths in [(1, fights), (0, nonfights)]:
    paths = list(paths)
    rng.shuffle(paths)
    n = len(paths)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    parts = {
        "train": paths[:n_train],
        "val": paths[n_train:n_train + n_val],
        "test": paths[n_train + n_val:],
    }
    for name, items in parts.items():
        for p in items:
            lines[name].append(p + "," + str(label))

for name, items in lines.items():
    with open("data/splits/" + name + ".csv", "w") as f:
        f.write("path,label\n")
        f.write("\n".join(items) + "\n")
    print(name, len(items))