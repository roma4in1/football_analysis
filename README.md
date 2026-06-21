# Football Match Analyzer

Computer-vision pipeline that turns fixed-camera football match footage into
team analytics — player tracking, movement heatmaps, distance covered, and
team shape — from a single wide-angle camera.

## Status

**Early / in progress.** Step 1 (detection + tracking) is the current focus.
Built incrementally; see Roadmap.

## What it does (target)

Given a video from a single fixed wide-angle camera, the pipeline:

1. **Detects** players and the ball in each frame (pretrained YOLO).
2. **Tracks** players across frames with stable IDs (ByteTrack).
3. **Assigns teams** by kit colour.
4. **Calibrates** the pitch once (image → real pitch coordinates via homography).
5. **Derives stats** per tracked player: distance covered, heatmaps, average
   position, possession zones, and team shape.
6. **Outputs** an annotated video and a per-match report.

It uses pretrained models as components — the project is the analysis pipeline
*around* them, not the detection model itself.

## Scope & honest limitations

- **Input must be a single fixed (non-moving) wide-angle camera.** Handheld /
  panning / zooming footage is not supported and breaks tracking + calibration.
- **Players are tracked anonymously** (e.g. "Team A #7"), not by name —
  jersey-number recognition is unreliable at wide-angle resolution.
- **ID swaps happen during occlusion** (players clustering, e.g. corners).
  Aggregate stats tolerate this; perfect per-player continuity is not guaranteed.
- **Event stats** (passes, tackles, shots) are out of scope — they're a much
  harder problem and not part of this project.
- Camera should be **elevated and roughly central** (e.g. stand at the halfway
  line) for best results — higher = less occlusion, better calibration.

## Requirements

- Python 3.10+
- macOS (Apple Silicon) or Linux. On Apple Silicon, inference uses the MPS
  backend — works, but slower than a CUDA GPU. Processing is offline/batch,
  not real-time.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install ultralytics supervision opencv-python
```

First run downloads YOLO weights automatically.

## Usage (Step 1: detection + tracking)

```bash
# short, busy clip first — verify it works and check quality
python step1_track.py clip.mp4 -o tracked.mp4 -m yolov8n

# step up the model if players are missed
python step1_track.py clip.mp4 -o tracked.mp4 -m yolov8m -c 0.25
```

**Options**
- `source` — input clip (`.mp4`, H.264 recommended)
- `-o/--output` — annotated output path (default `tracked.mp4`)
- `-m/--model` — `yolov8n/s/m/l/x` (bigger = more accurate, slower)
- `-c/--conf` — detection confidence threshold (default `0.3`)

### Input footage notes
- Use **`.mp4` (H.264)**. If a clip won't open, it may be H.265 — re-encode:
```bash
  ffmpeg -i input.mov -c:v libx264 -an output.mp4
```
- For the first quality test, use a **20–30s clip of a busy passage of play**
  (players crossing/clustering) at full resolution — that's what reveals how
  well tracking holds up.

### What to check in the output
- Are most players boxed? (console prints players-per-frame; full pitch ≈ 22 + refs)
- Do players keep the **same ID** as they move, especially when crossing?
- Frequent ID swaps or missed players → footage too distant / model too small.

## Roadmap

- [x] **Step 1** — detection + tracking, annotated output, quality check
- [ ] **Step 2** — pitch calibration / homography (one-time, fixed camera)
- [ ] **Step 3** — team assignment by kit colour
- [ ] **Step 4** — map tracks to pitch coordinates
- [ ] **Step 5** — stats: heatmaps, distance, team shape, possession zones
- [ ] **Step 6** — per-match report output

## Tech

YOLO (ultralytics) · ByteTrack (supervision) · OpenCV · NumPy# football_analysis
