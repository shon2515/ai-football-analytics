import csv
import cv2
import numpy as np
from collections import defaultdict, deque

pixels = np.float32([[94,211],[827,489],[926,335],[572,232]])
meters = np.float32([[0,0],[40.32,0],[29.32,11],[11,11]])
H = cv2.getPerspectiveTransform(pixels, meters)

# Har kadrdan maydon koordinatalariga
maps = {1: H}
with open("output/camera.csv") as f:
    for row in list(csv.reader(f))[1:]:
        a, b = map(int, row[:2])
        M = np.array(row[2:] + [0,0,1], float).reshape(3,3)
        maps[b] = maps[a] @ np.linalg.inv(M)

history = defaultdict(lambda: deque(maxlen=20))
distance = defaultdict(float)
count = 0

with open("output/v2/tracks.csv") as f, open("output/speed.csv","w",newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["frame","id","team","est_kmh","est_m","used_seconds"])
    seconds = defaultdict(float)

    for r in csv.DictReader(f):
        t = int(r["frame"])
        i, team = r["id_v2"], r["team"]
        q = history[i]
        if q and (t != q[-1][0]+1 or team != q[-1][1]):
            q.clear()

        p = maps[t] @ [float(r["x"]), float(r["feet_y"]), 1]
        q.append((t, team, p[:2]/p[2]))

        if len(q) < 20 or team == "?":
            continue

        points = np.array([item[2] for item in q])
        start = np.median(points[:5], axis=0)
        end = np.median(points[-5:], axis=0)
        d = np.linalg.norm(end - start)
        speed = d / 0.5 * 3.6

        if np.isfinite(speed) and speed <= 40:
            distance[i] += d
            seconds[i] += 0.5
            writer.writerow([t-2,i,team,round(speed,2),round(distance[i],2),seconds[i]])
            count += 1

        for _ in range(15):
            q.popleft()

print("Saved: output/speed.csv | Rows:", count)
