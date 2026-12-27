import numpy as np
import csv
from collections import defaultdict
from pathlib import Path
import cv2 as cv

root = Path(__file__).resolve().parent
out = root / "output"

def rows(name):
    with (out / name).open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)

# CSV ma'lumotlarini kadr raqami bo'yicha guruhlash
tracks = defaultdict(list)
for r in rows("v2/tracks.csv"):
    tracks[int(r["frame"])].append((r["id_v2"], r["team"], int(r["x"]), int(r["feet_y"])))
balls = {int(r["frame"]): r for r in rows("v2/ball.csv")}
stats = {(int(r["frame"]), r["id"]): r for r in rows("speed.csv")}

cap = cv.VideoCapture(str(root / "input/football.mp4"))
if not cap.isOpened():
    raise SystemExit("input/football.mp4 ochilmadi")
W, H = int(cap.get(3)), int(cap.get(4))
fps = cap.get(5)
path = out / "analysis.mp4"
writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, (W,H))
if not writer.isOpened():
    raise SystemExit("analysis.mp4 yozilmadi. Fayl ochiq bo'lsa yoping.")

dark, white = (33,23,14), (250,250,250)
mint, gold = (176,246,90), (48,202,255)
colors = {"RED":(65,54,215), "BLUE":(221,97,24), "?":(83,79,74)}
aa = cv.LINE_AA

def text(s,x,y,size=.48,color=white):
    cv.putText(img,s,(x,y),0,size,color,1,aa)

def panel(x,y,w,h,color=dark):
    cv.rectangle(img,(x+4,y),(x+w-4,y+h),color,-1)
    cv.rectangle(img,(x,y+4),(x+w,y+h-4),color,-1)
    for u in (x+4,x+w-4):
        for v in (y+4,y+h-4):
            cv.circle(img,(u,v),4,color,-1,aa)

def free(box):
    x,y,w,h = box
    return (x>=0 and x+w<W and y>88 and y+h<H and
            all(x+w<a or a+c<x or y+h<b or b+d<y for a,b,c,d in occupied))

latest = {}
t = 0
while True:
    ok,img = cap.read()
    if not ok:
        break
    t += 1
    people = tracks[t]
    b = balls[t]
    occupied = [(x-15,y-int(y*.115+20),30,int(y*.115+20)) for i,c,x,y in people]
    if b["x"]:
        bx,by = int(b["x"]),int(b["y"])
        occupied.append((bx-12,by-12,24,24))

    # Birinchi navbatda ID va jamoa rangini chizish
    labels = []
    for i,c,x,y in sorted(people,key=lambda p:-p[3]):
        color = colors[c]
        radius = int(8+.035*y)
        for ink,width in [(dark,4),(color,2)]:
            cv.ellipse(img,(x,y),(radius,radius//4),0,-45,225,ink,width,aa)
        u = max(1,min(W-30,x-14))
        v = min(H-22,y+3)
        for shift in (0,-31,31,-62,62):
            if free((u+shift,v,28,18)):
                u += shift
                break
        if abs(u+14-x)>16:
            cv.line(img,(x,y),(u+14,v+8),color,1,aa)
        occupied.append((u,v,28,18))
        labels.append((i,c,u,v))
        if (t,i) in stats:
            latest[i] = stats[t,i]
    for i,c,u,v in labels:
        panel(u,v,28,18,colors[c])
        text(i,u+(5 if len(i)>1 else 9),v+14,.48)

    # Faqat yangi o'lchovlar va bo'sh joy bo'lganda
    for i,c,u,v in labels:
        s = latest.get(i)
        if not s or s["team"]!=c or t-int(s["frame"])>=15:
            continue
        x,y = u-29,v+20
        if free((x,y,86,36)):
            occupied.append((x,y,86,36))
            panel(x,y,86,36)
            text(f"{float(s['est_kmh']):.1f} km/h",x+6,y+14,.42)
            text(f"{float(s['est_m']):.1f} m",x+6,y+30,.42,mint)
    latest = {i:latest[i] for i,c,u,v in labels if i in latest and latest[i]["team"]==c}
    if b["x"]:
        col = gold if b["source"]=="INTERPOLATED" else mint
        cv.circle(img,(bx,by),10,dark,4,aa)
        cv.circle(img,(bx,by),10,col,2,aa)

    panel(18,16,306,64)
    text("FOOTBALL   /   PLAYER TRACKING",34,41,.48,mint)
    for k,(team,title) in enumerate([("RED","RED"),("BLUE","BLUE"),("?","OTHER")]):
        x = 37+86*k
        cv.circle(img,(x,61),5,colors[team],-1,aa)
        text(title,x+12,66,.44)
    panel(W-315,16,297,64)
    text("EST. SPEED  /  TRACK DISTANCE",W-301,40,.46,mint)
    state = {"UNKNOWN":"UNSEEN","INTERPOLATED":"ESTIMATED"}.get(b["source"],"CANDIDATE")
    text("BALL  "+state,W-301,66,.48)
    text(f"{(t-1)/fps:04.1f} s",W-105,66,.5)
    writer.write(img)
    if t%100==0:
        print("Frame",t,flush=True)

cap.release()
writer.release()
if t!=len(balls):
    raise SystemExit("Video va CSV uzunliklari mos emas")
print("Saved:",path)
