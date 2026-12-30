import numpy as np

data = np.load("data/test_keypoints.npy")
print("table size:", data.shape)

empty = np.where(np.all(data == 0, axis=1))[0]
print("empty frame numbers:", empty)

print("person 1 nose in frame 100: x =", data[100, 0], " y =", data[100, 1])
print("person 2 nose in frame 100: x =", data[100, 132], " y =", data[100, 133])