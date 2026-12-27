"""FootballAI Step 13. CSV summaries first, optional template refresh in Windows Excel."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, statistics, shutil

base = Path(__file__).resolve().parent
out = base / 'output'

def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

# Group the valid half-second measurements by tracking ID.
groups = defaultdict(list)
for r in read('speed.csv'):
    groups[int(r['id'])].append(r)

tracks = []
for r in read('heatmaps/summary.csv'):
    i = int(r['track_id'])
    data = groups[i]
    speeds = [float(s['est_kmh']) for s in data]
    # est_m is cumulative. Adding rows would count distance repeatedly.
    distance = max((float(s['est_m']) for s in data), default=None)
    used = max((float(s['used_seconds']) for s in data), default=0)
    tracks.append([i, int(r['red_frames']), int(r['blue_frames']), int(r['other_frames']),
                   used, statistics.mean(speeds) if speeds else None,
                   max(speeds, default=None), distance])

# One row per video frame in each V2 file.
ball = read('v2/ball.csv')
control = read('v2/control.csv')
assert [r['frame'] for r in ball] == [r['frame'] for r in control]
sources = Counter(r['source'] for r in ball)
teams = Counter(r['team'] for r in control)
metrics = [[sources['YOLO+CV']+sources['CV']], [sources['INTERPOLATED']],
           [sources['UNKNOWN']], [teams['RED']], [teams['BLUE']], [teams['UNKNOWN']]]
assert sum(x[0] for x in metrics[:3]) == sum(x[0] for x in metrics[3:]) == len(ball)
with (out/'track_report.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow('ID Red_frames Blue_frames Other_frames Used_s Mean_kmh Peak_kmh Distance_m'.split())
    w.writerows(tracks)
print('Tracks:',len(tracks),'| Frames:',len(ball))
print('Saved:',out/'track_report.csv')

template = base/'Football_Report.xlsx'
if not template.exists():
    raise SystemExit('For Excel refresh put Football_Report.xlsx beside report.py')
if len(tracks)!=47 or len(ball)!=600:
    raise SystemExit('Excel template is for this 47-track, 600-frame clip only.')
try:
    import win32com.client
except ImportError:
    raise SystemExit('Optional Excel refresh: python -m pip install pywin32')
excel = win32com.client.DispatchEx('Excel.Application')
book = None
try:
    target = out/'Football_Updated.xlsx'
    shutil.copyfile(template,target)
    book = excel.Workbooks.Open(str(target))
    book.Worksheets('Tracks').Range('A5:H51').Value = tuple(map(tuple,tracks))
    book.Worksheets('Overview').Range('B8:B13').Value = tuple(map(tuple,metrics))
    excel.CalculateFull()
    book.Save()
    print('Saved:',target)
finally:
    if book is not None:
        book.Close(False)
    excel.Quit()
