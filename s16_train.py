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
            feats = np.load("data/features/" + clip + ".npy")
        except FileNotFoundError:
            continue
        xs.append(feats)
        ys.append(int(label))
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int64)


train_x, train_y = load_split("train")
val_x, val_y = load_split("val")
print("train clips:", train_x.shape, " val clips:", val_x.shape)


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lstm = nn.LSTM(d, 64, batch_first=True)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        out, (h, c) = self.lstm(x)
        return self.fc(h[-1])


def run(cols, seed):
    torch.manual_seed(seed)
    tr = train_x[:, :, cols]
    mean = tr.reshape(-1, tr.shape[2]).mean(axis=0)
    std = tr.reshape(-1, tr.shape[2]).std(axis=0) + 1e-6
    xtr = torch.tensor((tr - mean) / std)
    xva = torch.tensor((val_x[:, :, cols] - mean) / std)
    ytr = torch.tensor(train_y)

    model = Net(len(cols))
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
    return (pred == val_y).mean(), pred


variants = {
    "all 272 features": list(range(272)),
    "box-only, 8 features": list(range(264, 272)),
}

for name, cols in variants.items():
    accs = []
    for seed in [0, 1, 2]:
        acc, pred = run(cols, seed)
        accs.append(float(acc))
    print(name, "| accuracy for seeds 0,1,2:", [round(a, 3) for a in accs],
          "| mean:", round(float(np.mean(accs)), 3))
    fights_caught = int(((pred == 1) & (val_y == 1)).sum())
    fights_total = int((val_y == 1).sum())
    calm_right = int(((pred == 0) & (val_y == 0)).sum())
    calm_total = int((val_y == 0).sum())
    print("    last seed: fights caught", fights_caught, "/", fights_total,
          "| non-fights correct", calm_right, "/", calm_total)