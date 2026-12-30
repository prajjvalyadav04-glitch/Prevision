import os

ROOT = "C:/Users/HP/Desktop/ufc_crime"
TEST_LIST = ROOT + "/splits/Anomaly_Detection_splits/Anomaly_Test.txt"

with open(TEST_LIST) as f:
    lines = [line.strip() for line in f if line.strip()]

fight_test = [l for l in lines if l.startswith("Fighting/")]
normal_test = [l for l in lines if "Normal" in l]
print("lines in test list:", len(lines))
print("fighting in test list:", len(fight_test))
print("normal in test list:", len(normal_test))
print("example normal lines:", normal_test[:3])

files_here = set()
for folder, subfolders, files in os.walk(ROOT + "/normal_test"):
    for name in files:
        files_here.add(name)
names_in_list = set(os.path.basename(l) for l in normal_test)
print("normal files in your folder:", len(files_here))
print("official test normals present:", len(names_in_list & files_here))
print("official test normals missing:", len(names_in_list - files_here))
print("extra normal files, not in the test list:", len(files_here - names_in_list))
print("example missing:", sorted(names_in_list - files_here)[:3])
print("example extra:", sorted(files_here - names_in_list)[:3])

fight_files = set(os.listdir(ROOT + "/anomaly/Fighting"))
fight_test_names = set(os.path.basename(l) for l in fight_test)
print("fighting test videos present:", len(fight_test_names & fight_files))
print("fighting videos left for training:", len(fight_files - fight_test_names))