import numpy as np

data = np.load("data/test2_features.npy")

WINDOW = 30
STRIDE = 10

windows = []
for start in range(0, len(data) - WINDOW + 1, STRIDE):
    windows.append(data[start:start + WINDOW])

windows = np.array(windows)
print("windows shape:", windows.shape)
np.save("data/test2_windows.npy", windows)