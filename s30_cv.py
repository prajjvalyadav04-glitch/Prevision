import numpy as np
import torch
import torch.nn as nn

d = np.load("windows_ucf.npz")
EXCLUDE = ["Fighting048_x264.npz"]
names_all = d["names"]
keep_base = ~np.isin(names_all[d["vid"]], EXCLUDE)
X_all = d["X"][keep_base]
y_all = d["y"][keep_base]
vid_all = d["vid"][keep_base]
cover_all = d["cover"][keep_base]

FOLDS = 5
EPOCHS = 25
MIN_PRESENT = 0.5
SEEDS = [0, 1, 2]


def present_flag(X):
    return (np.abs(X[:, :, :102]).sum(axis=2) > 0).astype(np.float32)[:, :, None]


def shuffle_time(X):
    rng = np.random.default_rng(123)
    out = X.copy()
    for i in range(len(out)):
        out[i] = out[i][rng.permutation(out.shape[1])]
    return out


variants = {
    "all 110 features": lambda X: X,
    "skeleton only (102)": lambda X: X[:, :, :102],
    "box + distance only (8)": lambda X: X[:, :, 102:],
    "person-present flag only (1)": present_flag,
    "all 110, time-shuffled": shuffle_time,
}


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lstm = nn.LSTM(d, 64, batch_first=True)
        self.fc = nn.Linear(64, 3)

    def forward(self, x):
        out, (h, c) = self.lstm(x)
        return self.fc(h[-1])


def train_predict(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed)
    mean = Xtr.reshape(-1, Xtr.shape[2]).mean(axis=0)
    std = Xtr.reshape(-1, Xtr.shape[2]).std(axis=0) + 1e-6
    xtr = torch.tensor((Xtr - mean) / std)
    xte = torch.tensor((Xte - mean) / std)
    ytr_t = torch.tensor(ytr)
    counts = np.bincount(ytr, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)))
    model = Net(Xtr.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 64):
            idx = order[i:i + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr_t[idx])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(xte).argmax(dim=1).numpy()


def scores(y_true, y_pred):
    f1s = []
    recalls = []
    for c in range(3):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        f1s.append(f1)
        recalls.append(recall)
    return float(np.mean(f1s)), recalls


def run_setting(title, keep):
    X = X_all[keep]
    y = y_all[keep]
    vid = vid_all[keep]
    videos = sorted(set(vid.tolist()))
    print(title, "| windows:", len(y), "| videos:", len(videos),
          "| per class N/E/I:", np.bincount(y, minlength=3).tolist())
    for name, make in variants.items():
        Xv = make(X).astype(np.float32)
        macro = []
        recalls = [0, 0, 0]
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            order = rng.permutation(videos)
            fold_of = {int(v): i % FOLDS for i, v in enumerate(order)}
            fold = np.array([fold_of[int(v)] for v in vid])
            pred = np.zeros(len(y), dtype=int)
            for f in range(FOLDS):
                test = fold == f
                if test.sum() == 0 or (~test).sum() == 0:
                    continue
                pred[test] = train_predict(Xv[~test], y[~test], Xv[test], seed)
            m, recalls = scores(y, pred)
            macro.append(m)
        print("   ", name, "| macro-F1 per split:", [round(m, 3) for m in macro],
              "| mean:", round(float(np.mean(macro)), 3),
              "| recall N/E/I (last split):", [round(float(r), 2) for r in recalls])


print("random guessing gives macro-F1 near 0.33; always predicting one class gives about 0.2")
run_setting("ALL windows", np.ones(len(y_all), dtype=bool))
run_setting("USABLE windows only (person in at least half the steps)", cover_all >= MIN_PRESENT)