import numpy as np
import torch
import torch.nn as nn


def load_split(name):
    with open("data/splits/" + name + ".csv") as f:
        lines = f.read().strip().split("\n")[1:]
    xs = []
    ys = []
    for line in lines:
        path, label = line.split(",")
        clip = path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
        try:
            feats = np.load("data/features_yp/" + clip + ".npy")
        except FileNotFoundError:
            continue
        xs.append(feats)
        ys.append(int(label))
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int64)


train_x, train_y = load_split("train")
val_x, val_y = load_split("val")
print("train clips:", train_x.shape, " val clips:", val_x.shape)


def positions_only(x):
    columns = []
    for start in (0, 51):
        for k in range(17):
            px = x[:, :, start + 3 * k].copy()
            py = x[:, :, start + 3 * k + 1].copy()
            conf = x[:, :, start + 3 * k + 2]
            missing = conf < 0.3
            px[missing] = 0.5
            py[missing] = 0.5
            columns.append(px)
            columns.append(py)
    return np.stack(columns, axis=2)


def shuffle_time(x):
    rng = np.random.default_rng(123)
    y = x.copy()
    for i in range(len(y)):
        y[i] = y[i][rng.permutation(y.shape[1])]
    return y


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lstm = nn.LSTM(d, 64, batch_first=True)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        out, (h, c) = self.lstm(x)
        return self.fc(h[-1])


def run(tr, va, seed):
    torch.manual_seed(seed)
    mean = tr.reshape(-1, tr.shape[2]).mean(axis=0)
    std = tr.reshape(-1, tr.shape[2]).std(axis=0) + 1e-6
    xtr = torch.tensor((tr - mean) / std)
    xva = torch.tensor((va - mean) / std)
    ytr = torch.tensor(train_y)

    model = Net(tr.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(40):
        model.train()
        order = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 32):
            idx = order[i:i + 32]
            optimizer.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(xva).argmax(dim=1).numpy()
    return float((pred == val_y).mean())


pos_tr = positions_only(train_x)
pos_va = positions_only(val_x)
skel_tr = train_x[:, :, :102]
skel_va = val_x[:, :, :102]

variants = {
    "positions only (no confidence)": (pos_tr, pos_va),
    "positions only, frames shuffled in time": (shuffle_time(pos_tr), shuffle_time(pos_va)),
    "skeleton with confidence, frames shuffled in time": (shuffle_time(skel_tr), shuffle_time(skel_va)),
}

print("for comparison, earlier: skeleton with confidence, normal order = 0.909")
for name, (tr, va) in variants.items():
    accs = [run(tr, va, seed) for seed in [0, 1, 2]]
    m = float(np.mean(accs))
    margin = 1.96 * np.sqrt(m * (1 - m) / len(val_y))
    print(name, "| seeds 0,1,2:", [round(a, 3) for a in accs],
          "| mean:", round(m, 3), "| rough +/-", round(float(margin), 3))