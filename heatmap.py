"""Step 12 - Estimated occupancy for the 30 fps FootballAI clip."""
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

from collections import Counter
fps = 30
folder = out/'heatmaps'
folder.mkdir(exist_ok=True)
groups = defaultdict(list)
skipped = 0
with (folder/'positions.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['frame','id','team','x_m_est','y_m_est'])
    for r in rows('v2/tracks.csv'):
        t, i, team = int(r['frame']), int(r['id_v2']), r['team']
        p = locate(t,r['x'],r['feet_y'])
        if p is None:
            skipped+=1
            continue
        writer.writerow([t,i,team,round(p[0],3),round(p[1],3)])
        groups[i].append((t,team,*p))
        if team in ('RED','BLUE'):
            groups[team].append((t,team,*p))

# 0.5 m cells. Sum the time observed in each cell, then smooth over 1.6 m.
def density(data):
    grid=np.zeros((136,210),np.float32)
    for t,team,x,y in data:
        grid[min(135,int(y*2)),min(209,int(x*2))]+=1/fps
    return cv.GaussianBlur(grid,(0,0),3.2,borderType=cv.BORDER_CONSTANT)

grids={k:density(v) for k,v in groups.items()}
peak=max(grids[k].max() for k in ('RED','BLUE'))
aa=cv.LINE_AA
white=(242,247,245)
muted=(184,185,163)
def render(k):
    data=groups[k]
    team=isinstance(k,str)
    seconds=len(data)/fps
    grid=grids[k]
    # Team maps share a scale. Individual tracks each have their own peak.
    level=np.sqrt(np.clip(grid/(peak if team else grid.max()),0,1))
    level=cv.resize(level,(1051,681),interpolation=cv.INTER_LINEAR)
    lut=np.array([[41,53,22],[125,110,15],[158,205,32],[96,234,240],[45,128,255],[69,49,245]])
    def color(values):
        return np.stack([np.interp(values,np.linspace(0,1,len(lut)),channel)
                         for channel in lut.T],axis=-1).astype('uint8')
    img=np.full((914,1151,3),(29,23,12),np.uint8)
    img[135:816,50:1101]=color(level)
    def label(s,x,y,z=.6,c=white,b=1):
        cv.putText(img,s,(x,y),0,z,c,b,aa)
    def xy(x,y):return round(50+10*x),round(135+10*y)
    def box(x,y,u,v):cv.rectangle(img,xy(x,y),xy(u,v),muted,2,aa)
    box(0,0,105,68)
    cv.line(img,xy(52.5,0),xy(52.5,68),muted,2,aa)
    cv.circle(img,xy(52.5,34),92,muted,2,aa)
    cv.circle(img,xy(52.5,34),4,white,-1,aa)
    for goal,d in [(0,1),(105,-1)]:
        box(goal,13.84,goal+d*16.5,54.16)
        box(goal,24.84,goal+d*5.5,43.16)
        spot=xy(goal+d*11,34)
        cv.circle(img,spot,4,white,-1,aa)
        cv.ellipse(img,spot,(92,92),0 if d==1 else 180,-53,53,muted,2,aa)
    title=k.title()+' team' if team else f'Track {k:02d}'
    label('FOOTBALL    /    ESTIMATED POSITIONS                                  20 SEC CLIP    /    30 FPS',50,42,.55,(170,227,111))
    label(title+'   /   Occupancy',49,101,1.12,white,2)
    line=f'{len(data):,} observations' if team else f'{seconds:.2f} s observed'
    label(line,760,77,.72,white,2)
    label('Shared team scale' if team else ('Short track  /  under 2 s' if seconds<2 else 'Individual scale'),760,106,.56,muted)
    img[853:870,50:310]=color(np.linspace(0,1,260)[None,:])
    label('Low',50,895,.5,muted)
    label('High',276,895,.5,muted)
    label('Time observed on camera   /   Assumed pitch 105 x 68 m',464,873,.6,white)
    name='team_'+k.lower() if team else f'id_{k:02d}'
    if not cv.imwrite(str(folder/(name+'.png')),img):raise IOError(name)
    return img

with (folder/'summary.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['track_id','observed_seconds','red_frames','blue_frames','other_frames','under_2s'])
    keys=sorted(k for k in groups if isinstance(k,int))
    for i in keys:
        counts=Counter(r[1] for r in groups[i])
        duration=len(groups[i])/fps
        writer.writerow([i,round(duration,3),counts['RED'],counts['BLUE'],counts['?'],duration<2])
        render(i)
both=np.hstack([render('RED'),render('BLUE')])
cv.imwrite(str(folder/'teams.png'),both)
print('Tracks:',len(keys),'| Skipped:',skipped)
print('Saved:',folder)
