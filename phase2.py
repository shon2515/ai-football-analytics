"""Post-process the supplied FootballAI V1 outputs. No new model weights."""
from pathlib import Path
import csv, itertools, math
from collections import Counter, defaultdict
import numpy as np
import cv2 as cv

root=Path(__file__).resolve().parent
out=root/'output'/'v2'
out.mkdir(parents=True,exist_ok=True)
cv.setNumThreads(2)
D=math.dist
def save(name,headers,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(headers.split())
        w.writerows(rows)

rows=list(csv.DictReader((root/'output/full.csv').open(encoding='utf-8-sig')))
raw=defaultdict(dict)
yolo={}
ids=defaultdict(list)
for r in rows:
    t=int(r['frame'])
    if r['id']:
        i=int(r['id'])
        p=int(r['x_px']),int(r['feet_y_px'])
        raw[t][i]=p
        ids[i].append((t,p,r['team']))
    if r['ball_x']: yolo[t]=int(r['ball_x']),int(r['ball_y'])
N=max(raw)
video=str(root/'input/football.mp4')
cap=cv.VideoCapture(video)
fps=cap.get(5)
W,H=int(cap.get(3)),int(cap.get(4))
if (W,H,int(cap.get(7)),N)!=(1312,738,600,600) or abs(fps-30)>.01:
    raise SystemExit('Use the original 600-frame FootballAI input and matching full.csv.')
frames=range(1,N+1)
def gaps(points):
    for missing,group in itertools.groupby(frames,lambda t:t not in points):
        if missing:
            g=list(group)
            yield g[0],g[-1],len(g),round(len(g)/fps,3)
save('v1_gaps.csv','first last frames seconds',gaps(yolo))
save('v1_ids.csv','id first last observations observed_seconds red blue unknown',
    ([i,a[0][0],a[-1][0],len(a),round(len(a)/fps,3)]+[sum(x[2]==k for x in a) for k in ('RED','BLUE','?')] for i,a in ids.items()))

# Median common movement of persistent tracks approximates broadcast pan.
pan=np.zeros((N+1,2))
for t in frames:
    delta=[np.subtract(raw[t][i],raw[t-1][i]) for i in raw[t].keys()&raw[t-1].keys()]
    pan[t]=pan[t-1]+(np.median(delta,axis=0) if len(delta)>=5 else 0)
people=defaultdict(list)
last={}
mapping={}
for t in frames:
    todo=[]
    for i,p in raw[t].items():
        if len(ids[i])<4: continue
        seq=ids[i]
        team=Counter(k for j,_,k in seq if abs(j-t)<=10).most_common(1)[0][0]
        todo.append((i,p,team))
    # One-to-one association. Keep an existing ID unless its location or kit conflicts.
    costs=[]
    for i,p,team in todo:
        for k,(s,q,c,old) in last.items():
            dt=t-s
            if dt>18 or (team!=c and '?' not in (team,c)): continue
            dist=D(p,q+pan[t]-pan[s])
            if dist>16+4*dt: continue
            score=dist+1.6*dt+(13 if c!=team else 0)-(23 if old==i else 0)
            costs.append((score,i,k))
    chosen={};used=set()
    for _,i,k in sorted(costs):
        if i not in chosen and k not in used:
            chosen[i]=k;used.add(k)
    for i,p,team in todo:
        k=chosen.get(i,len(last)+1)
        last[k]=(t,p,team,i)
        people[t].append((k,p,team,i))
        mapping[t,i]=k
print('IDs:',len(ids),'->',len(last))

# A second, independent ball candidate detector for small bright blobs on grass.
def candidates(img,t):
    patch=img[160:]
    light=cv.inRange(patch,(127,166,157),(255,255,255))
    num,labels,stats,cent=cv.connectedComponentsWithStats(light)
    pool=[]
    for j in range(1,num):
        x,y,w,h,area=map(int,stats[j])
        if not(3<=w<=23 and 3<=h<=16 and .62<w/h<3.8 and area>=10 and area>.43*w*h):continue
        u,v=map(round,cent[j]);v+=160
        if u<12 or u>=W-12 or v>=H-12:continue
        p=(u,v)
        crop=img[v-11:v+12,u-11:u+12]
        grass=cv.inRange(crop,(0,68,45),(120,214,194))
        green=cv.countNonZero(grass)/529
        near=t in yolo and D(p,yolo[t])<10
        if not near and green<.66:continue
        if w*h<.00018*v*v and not near: continue
        score=green+min(1,area/32)*.48+near*1.2
        pool.append((score,p))
    if t in yolo and not any(D(yolo[t],p)<10 for _,p in pool):
        u,v=yolo[t]
        roi=img[max(0,v-6):v+7,max(0,u-6):u+7]
        if roi.size and cv.countNonZero(cv.inRange(roi,(130,165,155),(255,255,255)))>=7:
            pool.append((1.45,(u,v)))
    return sorted(pool,reverse=True)[:12]

# Manual search windows only, never use guides as output measurements.
guides=np.loadtxt(root/'guide.csv',delimiter=',',skiprows=1)
pools={}
for t in frames:
    ok,img=cap.read()
    if not ok: raise ValueError(t)
    j=np.searchsorted(guides[:,0],t)
    if j and guides[j,0]-guides[j-1,0]>35 and t!=guides[j,0]:
        pools[t]=[]
        continue
    center=[2*np.interp(t,guides[:,0],guides[:,col]) for col in [1,2]]
    pools[t]=[(sc+.5-D(p,center)/28,p) for sc,p in candidates(img,t)
              if D(p,center)<24 and (sc>1.42 or
              not any(abs(q[0]-p[0])<12 and -52<p[1]-q[1]<7 for q in raw[t].values()))]
cap.release()
# Link detections over short gaps. Allow a new path only with local evidence.
ball={};source={}
for t in frames:
    best=None
    for score,p in pools[t]:
        support=0
        for s in (t-2,t-1,t+1,t+2):
            if any(D(q,p)<26*abs(s-t) for _,q in pools.get(s,[])):support+=1
        if support<2 and not (t in yolo and D(p,yolo[t])<9 and score>1.25):continue
        prev=next((s for s in range(t-1,t-9,-1) if s in ball),None)
        if prev:
            dt=t-prev
            dist=D(ball[prev],p)
            if dist>26*dt+5:continue
            velocity=np.zeros(2) if prev-1 not in ball else np.subtract(ball[prev],ball[prev-1])
            error=D(p,ball[prev]+dt*velocity)
            score+=max(0,1.4-error/(12*dt))
        elif score<1.22:continue
        item=(score+.18*support,p)
        if best is None or best<item: best=item
    if best:
        ball[t]=best[1]
        source[t]='YOLO+CV' if t in yolo and D(yolo[t],ball[t])<10 else 'CV'
for a,b,n,_ in list(gaps(ball)):
    if a==1 or b==N or n>5 or D(ball[a-1],ball[b+1])>18*(n+1):continue
    for t in range(a,b+1):
        ball[t]=tuple(round(v) for v in np.add(ball[a-1],np.subtract(ball[b+1],ball[a-1])*(t-a+1)/(n+1)))
        source[t]='INTERPOLATED'
print(Counter(source.values()))
save('ball.csv','frame x y source',([t,*ball.get(t,('','')),source.get(t,'UNKNOWN')] for t in frames))
save('v2_gaps.csv','first last frames seconds',gaps(ball))
save('tracks.csv','frame id_v2 id_v1 team x feet_y',
    ([t,k,i,c,*p] for t in frames for k,p,c,i in people[t]))
# Only assign low-speed, unambiguous observations. Percentages use ALL frames.
owners={}
for t in sorted(ball):
    if source[t]=='INTERPOLATED': continue
    speed=[D(ball[t],ball[s]) for s in (t-1,t+1) if s in ball]
    if not speed or min(speed)>9: continue
    ranks=sorted((D(ball[t],p)/(.115*p[1]+18),k,c) for k,p,c,_ in people[t])
    if ranks and ranks[0][0]<.45 and ranks[0][2]!='?' and (len(ranks)==1 or ranks[1][0]-ranks[0][0]>.13):
        owners[t]=ranks[0][1:]
owners={t:v for t,v in owners.items() if v in [owners.get(t-1),owners.get(t+1)]}
save('control.csv','frame estimated_id team',([t,*owners.get(t,('','UNKNOWN'))] for t in frames))
print('Control:',Counter(v[1] for v in owners.values()))
cap=cv.VideoCapture(video)
writer=cv.VideoWriter(str(out/'Football_V2.mp4'),cv.VideoWriter_fourcc(*'mp4v'),fps,(W,H))
if not writer.isOpened(): raise RuntimeError('Close output video and try again')
white=(250,250,250);dark=(32,22,13);mint=(172,243,85);gold=(45,210,255)
colors={'RED':(76,59,224),'BLUE':(231,106,30),'?':(91,88,81)}
aa=cv.LINE_AA
def pill(x,y,w,h,color,r=6):
    cv.rectangle(img,(x+r,y),(x+w-r,y+h),color,-1)
    cv.rectangle(img,(x,y+r),(x+w,y+h-r),color,-1)
    for u,v in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
        cv.circle(img,(u,v),r,color,-1,aa)
def text(s,x,y,size=.5,color=white,b=1):
    cv.putText(img,s,(x,y),0,size,color,b,aa)
def tw(s,z):return cv.getTextSize(s,0,z,1)[0][0]
counts=Counter()
for t in frames:
    ok,img=cap.read()
    if not ok: raise RuntimeError(t)
    used=[]
    owner,team=owners.get(t,(None,'UNKNOWN'))
    counts[team]+=1
    for k,(x,y),c,i in sorted(people[t],key=lambda z:-z[1][1]):
        col=colors[c]
        r=int(.035*y+7)
        for clr,b in ((dark,4),(col,2)):
            cv.ellipse(img,(x,y),(r,max(4,r//4)),0,-57,237,clr,b,aa)
        if k==owner:
            h=max(95,y-int(.115*y+22))
            cv.fillConvexPoly(img,np.array([[x-7,h-14],[x+7,h-14],[x,h-2]]),gold,aa)
        tx=max(17,min(W-18,x));ty=min(H-12,y+12)
        for dy in (0,21,42,63):
            yy=ty+dy
            if yy<H-10 and all(abs(xx-tx)>31 or abs(y0-yy)>19 for xx,y0 in used):
                ty=yy;break
        used.append((tx,ty))
        if ty>y+17:cv.line(img,(x,y+5),(tx,ty-8),col,1,aa)
        pill(tx-14,ty-9,28,18,col,4)
        text(str(k),tx-tw(str(k),.46)//2,ty+5,.46)
    if t in ball:
        x,y=ball[t]
        col=gold if source[t]=='INTERPOLATED' else mint
        cv.circle(img,(x,y),10,dark,3,aa)
        cv.circle(img,(x,y),10,col,2,aa)
    pill(18,15,458,75,dark,10)
    text('EST. CONTROL   /   ALL FRAMES',34,40,.49,mint)
    text(f'{(t-1)/fps:04.1f} s',385,40,.49)
    left=35
    for name in ('RED','BLUE','UNKNOWN'):
        cv.circle(img,(left,65),5,colors.get(name,(175,175,175)), -1,aa)
        text(name+' '+format(counts[name]/t,'.0%'),left+13,71,.53,white,1)
        left+=132
    pill(W-245,15,225,48,dark,9)
    text('BALL',W-229,45,.54)
    state='ESTIMATED' if source.get(t)=='INTERPOLATED' else ('CANDIDATE' if t in ball else 'UNKNOWN')
    text(state,W-158,45,.54, gold if state=='ESTIMATED' else (mint if t in ball else white))
    writer.write(img)
writer.release()
cap.release()
print('Saved:',out)
