# Football player tracking and tactical mapping

A 20-second broadcast clip becomes an annotated replay, a 2D pitch map and a set of track-level movement estimates. This Python project combines YOLO11s, ByteTrack, OpenCV and NumPy. It runs locally without a web server.

![Estimated positions in the 20-second clip, with both teams on a shared colour scale](examples/teams.png)

The red and blue maps use the same scale. Warmer colours indicate more observations from visible tracks. Dark areas can also reflect the broadcast camera's limited view.

## What the demo measured

| Signal | Result | Interpretation |
| --- | ---: | --- |
| Video | 600 frames at 30 fps | 1312 × 738 pixels |
| Tracking IDs | 82 initial → 47 after filtering and association | The same person can appear under multiple IDs. IDs may also merge. |
| Observations | 10,910 | 4,492 red, 5,713 blue, 705 unclassified |
| Motion estimates | 606 half-second intervals over 38 tracks | 9 IDs had no eligible measurements |
| Short tracks | 14 | Less than two seconds of observations |
| Ball locations | 323 candidates + 20 interpolated | 257 frames left blank |

These are coverage counts. There are no ground-truth accuracy or identity-switch scores for this clip.

### Inspect the outputs

- [Track-level statistics](examples/track_report.csv) include the observed team colours, measured duration, speed and distance.
- [Track durations](examples/summary.csv) flag short tracks. [Interval data](examples/speed.csv) show how estimates change over time.
- [Excel report](Football_Report.xlsx) contains the overview, charts and per-track estimates. The workbook also serves as a template for the optional Windows refresh script.

## How it works

1. **Detection and tracking.** The first pass uses pretrained YOLO11s person and sports-ball classes with ByteTrack. It votes over HSV shirt colours to assign red, blue or unknown. Referees and goalkeepers have no dedicated model class.
2. **Track association.** The second pass removes tracks with fewer than four observations and links nearby tracks using time, kit colour and median scene motion. This reduces fragmentation but can introduce incorrect associations.
3. **Ball review.** The demo uses 40 manually selected search locations in `guide.csv` at 656 × 369 resolution. OpenCV scores bright objects in the search area and checks nearby frames. Short gaps of up to five frames can be interpolated. Estimated control was unknown in 511 of 600 frames, so the portfolio replay omits possession percentages.
4. **Motion and geometry.** Sparse Lucas–Kanade optical flow follows field features outside masked player regions. A robust partial affine transform estimates motion between frames. The inverse transforms map foot positions back to the initial view. Four box corners define the initial homography.
5. **Speed and distance.** The median foot position of the first and last five samples in a 20-frame window gives a displacement across 0.5 seconds. The window advances by 15 frames. The filter rejects speeds above 40 km/h. Distance sums accepted displacements for each track. The last cumulative distance is the track total.
6. **Presentation.** The replay displays team markers, tracking IDs, ball candidates and recent estimates where space permits. The estimated tactical map assumes a 105 × 68 m pitch. The heatmaps accumulate observation time on a half-metre grid.

## Run locally

The repository excludes broadcast footage and model weights. The supplied calibration and search guide belong to the exact 20-second demo clip. Use footage you have permission to use. Reproducing the same measurements requires the same input and detection results.

On Windows with Python 3.12, open PowerShell in the repository folder. Create the input folder and place your clip at `input/football.mp4`.

```powershell
mkdir input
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

The first inference downloads YOLO weights. Open `output/tactical.mp4` for the final replay and `output/heatmaps/` for the maps. The local replay uses MP4V. The portfolio copy was transcoded to H.264 for browser playback.

Optional report refresh for the original 47-track demo requires desktop Excel on Windows. Close the workbook, install `pywin32`, then run `python report.py`. The script writes a CSV before the optional Excel step.

## Adapting the project

For a different clip, update the source dimensions and duration checks in `phase2.py`, the ball search guide, kit thresholds, camera masks, frame-rate assumptions and pitch reference points in `speed.py`, `minimap.py` and `heatmap.py`. Adjust the report template for the new number of tracks. Validate the geometry on independent pitch markings throughout the clip.

Camera drift, lens effects, occlusions, feet localisation and identity changes can affect the estimates. Full-match analysis and validated athlete performance measurement are outside the scope of this demonstration.
