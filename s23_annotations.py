import os

ROOT = "C:/Users/HP/Desktop/ufc_crime"
FILE = ROOT + "/Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
FPS = 30.0

rows = []
with open(FILE) as f:
    for line in f:
        parts = line.split()
        if len(parts) < 6:
            continue
        name = parts[0]
        event = parts[1]
        numbers = [int(p) for p in parts[2:6]]
        rows.append((name, event, numbers))

print("total annotated test videos:", len(rows))

fighting = [r for r in rows if r[1] == "Fighting"]
print("fighting test videos:", len(fighting))

for name, event, n in fighting:
    start = n[0]
    end = n[1]
    path = ROOT + "/anomaly/Fighting/" + name
    print(name, "| starts at frame", start, "=", round(start / FPS, 1), "s | ends at frame", end,
          "=", round(end / FPS, 1), "s | second event:", n[2:4], "| file found:", os.path.exists(path))