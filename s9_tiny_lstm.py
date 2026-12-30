import numpy as np
import torch
import torch.nn as nn

windows = np.load("data/test2_windows.npy").astype(np.float32)

distance = windows[:, :, 265].mean(axis=1)
labels = (distance < np.median(distance)).astype(np.int64)

rng = np.random.default_rng(42)
order = rng.permutation(len(windows))
split = int(len(windows) * 0.7)
train_idx = order[:split]
test_idx = order[split:]

x_train = torch.tensor(windows[train_idx])
y_train = torch.tensor(labels[train_idx])
x_test = torch.tensor(windows[test_idx])
y_test = torch.tensor(labels[test_idx])


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(272, 32, batch_first=True)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        out, (h, c) = self.lstm(x)
        return self.fc(h[-1])


model = Tiny()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1, 41):
    model.train()
    optimizer.zero_grad()
    loss = loss_fn(model(x_train), y_train)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print("epoch", epoch, "loss", round(loss.item(), 4))

model.eval()
with torch.no_grad():
    guesses = model(x_test).argmax(dim=1)
accuracy = (guesses == y_test).float().mean().item()
print("test accuracy:", round(accuracy, 3))
print("windows in test:", len(y_test))