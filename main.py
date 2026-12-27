"""FootballAI | baseline for the supplied red vs blue clip."""
import argparse
import csv
from collections import Counter, defaultdict, deque
from pathlib import Path
from math import hypot
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
VIDEO = ROOT / "input" / "football.mp4"
COLORS = {"RED": (73, 64, 226), "BLUE": (230, 105, 32), "?": (85, 88, 88)}
WHITE = (250, 250, 250)
INK = (31, 23, 18)
AA = cv2.LINE_AA


def kit(frame, box):
    x, y, r, b = box
    w, h = r-x, b-y
    shirt = frame[y+h//5:y+int(h*.56), x+w//5:r-w//5]
    if not shirt.size:
        return "?"
    hue, sat, val = cv2.split(cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV))
    valid = (sat > 58) & (val > 38)
    red = np.mean(valid & ((hue < 11) | (hue > 157)))
    blue = np.mean(valid & (hue > 94) & (hue < 139))
    if max(red, blue) < .11 or abs(red-blue) < .065:
        return "?"
    return "RED" if red > blue else "BLUE"


def players(frame, result, history):
    people, balls = [], []
    boxes = result.boxes
    if boxes is None:
        return people, None
    ids = boxes.id.int().tolist() if boxes.id is not None else [-1]*len(boxes)
    for box, label, score, i in zip(boxes.xyxy.int().tolist(), boxes.cls.tolist(),
                                    boxes.conf.tolist(), ids):
        x, y, r, b = box
        cx = (x+r)//2
        if label == 32 and 2 <= r-x <= 32 and 2 <= b-y <= 32 and b > 105:
            balls.append((score, cx, (y+b)//2))
        if label != 0 or i < 0 or b-y < 18 or b < 120:
            continue
        history[i].append(kit(frame, box))
        team = Counter(history[i]).most_common(1)[0][0]
        people.append((i, team, cx, b, b-y, score))
    return people, max(balls)[1:] if balls else None


def nearest(people, ball):
    if ball is None:
        return None
    distances = sorted((hypot(x-ball[0], y-ball[1])/h, i, team)
                       for i, team, x, y, h, _ in people)
    if not distances or distances[0][0] > .46 or distances[0][2] == "?":
        return None
    if len(distances)>1 and distances[1][0]-distances[0][0] < .10:
        return None
    return distances[0][1]


def draw(frame, people, ball, owner, counts, n):
    height, width = frame.shape[:2]
    for i, team, x, y, h, _ in people:
        color = COLORS[team]
        radius = max(13, min(32, int(.4*h)))
        for c, thickness in [(INK, 4), (color, 2)]:
            cv2.ellipse(frame, (x,y), (radius, max(4,radius//4)), 0, -48, 228, c, thickness, AA)
        label = str(i)
        tw = cv2.getTextSize(label,0,.48,1)[0][0]
        cy = min(height-12, y+11)
        cv2.rectangle(frame,(x-tw//2-6,cy-9),(x+tw//2+6,cy+9),color,-1)
        cv2.putText(frame,label,(x-tw//2,cy+5),0,.48,WHITE,1,AA)
        if i == owner:
            cv2.fillConvexPoly(frame,np.array([[x-7,y-h-17],[x+7,y-h-17],[x,y-h-5]]),(0,198,255),AA)
    if ball:
        x,y = ball
        cv2.circle(frame,ball,9,INK,3,AA)
        cv2.circle(frame,ball,9,(65,255,170),2,AA)
    # Keep the panel over the crowd, away from the near touchline.
    panel = frame[12:94,16:349]
    panel[:] = cv2.addWeighted(panel,.17,np.full_like(panel,INK),.83,0)
    known = sum(counts.values())
    cv2.putText(frame,f'EST. CONTROL   |   {known/n:.0%} frames assigned',(28,35),0,.48,WHITE,1,AA)
    for k, team in enumerate(("RED","BLUE")):
        x = 29+155*k
        val = f'{counts[team]/known:.0%}' if known else '--'
        cv2.circle(frame,(x+5,64),6,COLORS[team],-1,AA)
        cv2.putText(frame,team+' '+val,(x+19,71),0,.61,WHITE,2,AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['check','test','full'], default='check')
    parser.add_argument('--model', default='yolo11s.pt')
    parser.add_argument('--size', type=int, default=1280)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    fps, total = cap.get(5), int(cap.get(7))
    ok, frame = cap.read()
    if not ok or fps <= 0:
        raise SystemExit(f"Video ochilmadi: {VIDEO}")
    h,w = frame.shape[:2]
    print(f'{w}x{h} | {fps:g} FPS | {total} frames | {total/fps:.2f} s')
    if args.mode == 'check':
        if not cv2.imwrite(str(OUT/'first_frame.jpg'),frame):
            raise SystemExit('Rasm saqlanmadi')
        n=1
        while cap.grab():
            n+=1
        cap.release()
        print('Read:', n)
        if n != total:
            raise SystemExit("Kadrlar soni mos emas")
        print('VIDEO OK')
        return
    from ultralytics import YOLO
    model = YOLO(args.model)
    limit = min(round(3*fps), total) if args.mode=='test' else total
    dest = OUT / (args.mode+'.mp4')
    writer = cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():
        raise SystemExit("MP4 yozilmadi. Output faylini boshqa oynada yopib qayta urining.")
    history = defaultdict(lambda: deque(maxlen=11))
    counts = Counter()
    seen = found = 0
    try:
        with dest.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
            rows=csv.writer(f)
            rows.writerow('frame,time_s,id,team,x_px,feet_y_px,confidence,ball_x,ball_y,estimated_owner'.split(','))
            for n in range(1,limit+1):
                if n>1:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f'Frame {n} unreadable')
                result=model.track(frame,persist=True,tracker='bytetrack.yaml',classes=[0,32],
                                   imgsz=args.size,conf=.12,verbose=False)[0]
                people, ball = players(frame,result,history)
                owner = nearest(people,ball)
                seen += bool(people)
                found += bool(ball)
                for i,team,x,y,ph,score in people:
                    if owner==i:
                        counts[team]+=1
                    rows.writerow([n,round((n-1)/fps,4),i,team,x,y,round(score,3),
                                   *(ball or ('','')),int(owner==i)])
                if not people:
                    rows.writerow([n,round((n-1)/fps,4),'','','','','',*(ball or ('','')),''])
                draw(frame,people,ball,owner,counts,n)
                writer.write(frame)
                if n%15==0 or n==1:
                    print(f'{n}/{limit} | tracks={len(people)} | ball frames={found}',flush=True)
    finally:
        cap.release()
        writer.release()
    print(dest)
    print(f'People: {seen}/{limit} | Ball: {found}/{limit} | Assigned: {sum(counts.values())}/{limit}')


if __name__=='__main__':
    main()
