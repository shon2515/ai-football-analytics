# Football tracking from a moving camera

I built a Python pipeline that turns a single broadcast angle into an **annotated replay, a tactical map and an Excel report**. The demo follows players through a 20-second attack and estimates how far they move as the camera pans.

![Synchronized comparison of the input clip and the same play with team markers, track IDs, movement estimates and a tactical map](examples/replay.gif)

**Full 20-second clips** · [Processed replay ↗](examples/Football_After.mp4?raw=true) · [Input clip ↗](examples/Football_Before.mp4?raw=true) · [Excel report ↓](Football_Report.xlsx?raw=true)

| 600 frames | 10,910 positions | 38 tracks | 606 intervals |
| --- | --- | --- | --- |
| 30 fps at 1312 × 738 | Foot locations mapped onto the pitch | With speed estimates | Half a second each, across tracks |

## What changes when the camera moves?

A stationary player can move across the image during a camera pan. To separate those effects, I masked the players, tracked field features with **Lucas–Kanade optical flow** and mapped each frame back to the opening view. I then used the penalty-area markings to convert pixel displacement into metres.

The replay shows team colours and track IDs at the players’ feet. When the players crowd together, the renderer hides movement labels that would overlap. The mini-map gives a second view of the same play.

## One track, from video to spreadsheet

**Track 12** appeared in all 600 frames. Its estimated speed fell below 1 km/h near the five-second mark and reached 19.18 km/h in the final measured interval. The 39 accepted intervals cover 19.5 seconds.

![Track 12 estimated speed over time, with 35.21 metres of movement, 6.50 km/h mean speed and 19.18 km/h peak speed](examples/track-12.png)

[Inspect the 0.5-second samples](examples/speed.csv) · [Compare all track summaries](examples/track_report.csv)

The distance column is cumulative. For Track 12, the last value is **35.21 m**. Adding the rows would count earlier movement more than once.

## Where the teams appeared

![Red and blue team observation heatmaps on the same scale](examples/teams.png)

The blue tracks cluster near the right penalty area. The red tracks spread across a wider area in front of it. Both maps use the same colour scale. Warm areas indicate more time on camera. Dark areas may have been outside the shot.

| Red kit | Blue kit | Unclassified |
| ---: | ---: | ---: |
| 4,492 observations | 5,713 observations | 705 observations |

## What I measured and what remains uncertain

- **Tracking continuity.** Filtering and reassociation reduced 82 initial IDs to 47. One person can receive multiple IDs, and nearby tracks can merge. [Fourteen tracks](examples/summary.csv) lasted under two seconds. Nine had no eligible speed measurement.
- **Ball visibility.** The assisted search produced 323 image candidates and 20 interpolated positions. I left 257 frames unmarked. Ball control was unknown in 511 of 600 frames, so I omitted possession percentages from the replay.
- **Measurement quality.** These figures describe coverage. The clip has no ground-truth labels for identity switches, speed or distance. Camera drift and foot placement can affect the estimates.

## Code guide

| Task | Implementation | Output |
| --- | --- | --- |
| Detect people and ball candidates | [main.py](main.py) · pretrained YOLO11s, ByteTrack, HSV shirt colours | Initial tracks and replay |
| Reconnect short tracks and review ball locations | [phase2.py](phase2.py) · NumPy and OpenCV | Revised IDs and ball candidates |
| Estimate camera motion and player movement | [camera.py](camera.py) · [speed.py](speed.py) | Frame transforms and movement samples |
| Draw overlays and map positions | [render.py](render.py) · [minimap.py](minimap.py) | Annotated MP4 with a 2D pitch |
| Summarise results | [heatmap.py](heatmap.py) · [report.py](report.py) | Heatmaps, CSV tables and Excel workbook |

<details>
<summary><strong>Technical notes and calibration assumptions</strong></summary>

- The first pass uses the person and sports-ball classes. Referees and goalkeepers have no separate model class. Shirt-colour votes assign red, blue or unknown.
- The second pass removes tracks with fewer than four observations. It links nearby tracks using elapsed time, colour and median scene motion.
- Ball search uses 40 manually selected locations in [guide.csv](guide.csv) at 656 × 369. The algorithm checks bright candidates in nearby frames and interpolates gaps of up to five frames.
- A robust partial affine transform estimates camera motion. Four corners of the penalty and goal areas define the initial homography. The tactical map assumes a 105 × 68 m pitch.
- For each 20-frame window, the code compares median foot positions from the first and last five frames. Their centres are 15 frames apart. It advances by 15 frames and rejects estimates over 40 km/h.
- Heatmaps accumulate observed time on a half-metre grid. Individual maps use their own peak, while the team maps share a scale.

</details>

<details>
<summary><strong>Run the demo locally · Windows / Python 3.12</strong></summary>

Download the [input clip](examples/Football_Before.mp4?raw=true) if you have permission to use it. Save it as `input/football.mp4` in the project folder. If you cloned the repository, the commands below copy the bundled input for you. Run them in PowerShell from the repository root.

```powershell
New-Item -ItemType Directory -Force input
if (!(Test-Path input/football.mp4)) {
    Copy-Item examples/Football_Before.mp4 input/football.mp4
}
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --mode check
python main.py --mode test
python main.py --mode full
python phase2.py
python camera.py
python speed.py
python render.py
python minimap.py
python heatmap.py
```

The first inference downloads the model weights. The test covers three seconds. The full run writes the replay to `output/tactical.mp4` and the maps to `output/heatmaps/`. Local output uses MP4V. The linked replay uses H.264.

For the optional workbook refresh, close Excel, install `pywin32` and run `python report.py`. CSV export runs first. Refreshing the workbook requires Windows desktop Excel and the original 47-track, 600-frame layout.

</details>

<details>
<summary><strong>Use a different match clip</strong></summary>

The search guide and calibration are specific to this shot. Update the frame size and duration checks in `phase2.py`, shirt thresholds, ball search guide, camera masks, frame rate and pitch reference points. Adjust the report template for the new track count. Validate the projected positions against independent markings throughout the clip before relying on movement estimates.

</details>
