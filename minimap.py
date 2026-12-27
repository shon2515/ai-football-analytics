"""Step 11. Run python minimap.py beside render.py after Step 10."""
from pathlib import Path
import csv
from collections import defaultdict, deque
import numpy as np
import cv2 as cv

out = Path(__file__).resolve().parent / 'output'
def rows(name):
    with (out/name).open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)

# 1. Pixel -> metres, then account for camera motion.
src = np.float32([[94,211],[827,489],[926,335],[572,232]])
dst = np.float32([[0,0],[40.32,0],[29.32,11],[11,11]])
maps = {1: cv.getPerspectiveTransform(src, dst)}
for r in rows('camera.csv'):
    a, b = int(r['from']), int(r['to'])
    if not r['a'] or a not in maps:
        raise ValueError(f'Missing camera motion at frame {a}')
    M = np.array([[r['a'],r['b'],r['tx']], [r['c'],r['d'],r['ty']], [0,0,1]], float)
    maps[b] = maps[a] @ np.linalg.inv(M)

# 2. Assumed 105 x 68 m pitch. The visible goal is on the right.
def locate(t,x,y):
    p = maps[t] @ [float(x),float(y),1]
    if abs(p[2])<1e-8:
        return None
    u,v = p[:2]/p[2]
    X,Y = 105-16.5+v, (68-40.32)/2+u
    if 0<=X<=105 and 0<=Y<=68:
        return X,Y

tracks = defaultdict(list)
skipped = 0
for r in rows('v2/tracks.csv'):
    t = int(r['frame'])
    p = locate(t,r['x'],r['feet_y'])
    if p is None:
        skipped += 1
    else:
        tracks[t].append((r['id_v2'],r['team'],p))
balls = {int(r['frame']):r for r in rows('v2/ball.csv')}

# 3. Draw the static pitch once at double resolution.
aa = cv.LINE_AA
base = np.full((316,460,3),(33,23,14),np.uint8)
line = (167,182,146)
def xy(x,y):
    return round(20+4*x), round(28+4*y)
def box(x,y,a,b):
    cv.rectangle(base,xy(x,y),xy(a,b),line,2,aa)

cv.putText(base,'TACTICAL VIEW   /   EST.',(20,20),0,.52,(230,242,240),1,aa)
cv.rectangle(base,xy(0,0),xy(105,68),(65,78,33),-1)
box(0,0,105,68)
cv.line(base,xy(52.5,0),xy(52.5,68),line,2,aa)
cv.circle(base,xy(52.5,34),37,line,2,aa)
cv.circle(base,xy(52.5,34),3,line,-1,aa)
for goal,sign in [(0,1),(105,-1)]:
    box(goal,13.84,goal+sign*16.5,54.16)
    box(goal,24.84,goal+sign*5.5,43.16)
    cv.circle(base,xy(goal+sign*11,34),3,line,-1,aa)

# 4. Add moving dots. Reset smoothing when a track is interrupted.
cap = cv.VideoCapture(str(out/'analysis.mp4'))
if not cap.isOpened():
    raise SystemExit('Run python render.py first')
w,h = int(cap.get(3)),int(cap.get(4))
writer = cv.VideoWriter(str(out/'tactical.mp4'),cv.VideoWriter_fourcc(*'mp4v'),cap.get(5),(w,h))
if not writer.isOpened():
    raise SystemExit('Close tactical.mp4 and try again')
colors = {'RED':(60,53,249),'BLUE':(255,125,35),'?':(150,150,150)}
hist = defaultdict(lambda: deque(maxlen=4))
last = {}
t=0
while True:
    ok,frame = cap.read()
    if not ok:
        break
    t+=1
    pitch = base.copy()
    for i,team,p in tracks[t]:
        if last.get(i)!=(t-1,team):
            hist[i].clear()
        last[i]=(t,team)
        hist[i].append(p)
        center = xy(*np.mean(hist[i],axis=0))
        cv.circle(pitch,center,10,(16,22,21),-1,aa)
        cv.circle(pitch,center,8,(255,255,255),-1,aa)
        cv.circle(pitch,center,6,colors[team],-1,aa)
    b = balls[t]
    if b['x']:
        p = locate(t,b['x'],b['y'])
        if p is not None:
            color=(48,202,255) if b['source']=='INTERPOLATED' else (176,246,90)
            cv.circle(pitch,xy(*p),9,(12,20,12),-1,aa)
            cv.circle(pitch,xy(*p),6,color,-1,aa)
    left = (w-230)//2
    frame[5:163,left:left+230] = cv.resize(pitch,(230,158),interpolation=cv.INTER_AREA)
    writer.write(frame)
    if t%100==0:
        print('Frame',t,flush=True)
cap.release()
writer.release()
if t!=len(balls):
    raise ValueError('Video and CSV lengths differ')
print('Skipped player positions:',skipped)
print('Saved:',out/'tactical.mp4')
