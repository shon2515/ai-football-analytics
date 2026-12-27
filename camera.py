import cv2 as cv
import numpy as np
import csv

cv.setNumThreads(2)
video = cv.VideoCapture("input/football.mp4")
ok, prev = video.read()
if not ok:
    raise SystemExit("Video ochilmadi")

# Har kadrdagi odamlar joylashuvi
people = {}
with open("output/full.csv") as f:
    for r in csv.DictReader(f):
        if r["id"]:
            t = int(r["frame"])
            people.setdefault(t, []).append((int(r["x_px"]), int(r["feet_y_px"])))

def motion(old, new, t):
    # Maydonni tanlab, futbolchilarni chiqaramiz
    hsv = cv.cvtColor(old, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (20, 55, 50), (90, 255, 255))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    for x, y in people.get(t, []):
        cv.rectangle(mask, (x-30, y-105), (x+30, y+10), 0, -1)

    a = cv.cvtColor(old, cv.COLOR_BGR2GRAY)
    b = cv.cvtColor(new, cv.COLOR_BGR2GRAY)
    p = cv.goodFeaturesToTrack(a, 400, 0.005, 14, mask=mask)
    if p is None or len(p) < 8:
        return None

    q, status, err = cv.calcOpticalFlowPyrLK(a, b, p, None)
    good = (status.ravel() == 1) & (err.ravel() < 12)
    if good.sum() < 8:
        return None

    M, keep = cv.estimateAffinePartial2D(p[good], q[good], ransacReprojThreshold=2)
    if M is None or keep.sum() < 8 or keep.mean() < 0.5:
        return None
    return M

t = 1
valid = 0
with open("output/camera.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["from", "to", "a", "b", "tx", "c", "d", "ty"])
    while True:
        ok, frame = video.read()
        if not ok:
            break
        M = motion(prev, frame, t)
        values = [""] * 6 if M is None else M.flatten().tolist()
        writer.writerow([t, t+1, *values])
        valid += int(M is not None)
        prev = frame
        t += 1
        if t % 100 == 0:
            print("Frame", t, flush=True)

video.release()
print("Valid:", valid, "/", t-1)
