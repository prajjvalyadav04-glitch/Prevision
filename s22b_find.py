import os

ROOT = r"C:\Users\HP\Desktop\ufc_crime"

print("folder exists:", os.path.exists(ROOT))

if os.path.exists(ROOT):
    counts = {}
    for folder, subfolders, files in os.walk(ROOT):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            counts[ext] = counts.get(ext, 0) + 1
    print("file types found:", counts)
    for item in sorted(os.listdir(ROOT))[:30]:
        print("  inside:", item)