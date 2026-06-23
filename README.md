# Gerbil OFT

Desktop application for automated analysis of gerbil **Open Field Test (OFT)** recordings.  
The app combines a PySide6 GUI with [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) pose estimation to extract movement metrics from video files.

---

## Pipeline overview

```
Video files
    │
    ▼
[1] Video selection      — pick one or more .mp4 / .avi / .mov / .mkv files
    │
    ▼
[2] Arena calibration    — mark the arena boundary on the first frame;
                           calibration is saved to  data/sessions/<name>/calibration.json
                           (re-opening the same video loads the saved calibration automatically)
    │
    ▼
[3] DLC inference        — DeepLabCut runs pose estimation; raw keypoint CSV
                           saved to  data/sessions/<name>/dlc/
    │
    ▼
[4] Track post-processing — low-likelihood frames filtered, gaps interpolated,
                            pixel coords converted to mm/cm using arena scale;
                            output: tracks_processed.csv + trajectory_framewise.csv
    │
    ▼
[5] Metrics              — per-session summary (total distance, zone times, velocity)
                           and frame-wise metrics written to  data/sessions/<name>/metrics/
    │
    ▼
[6] Visualisation        — heatmaps (geometric + accumulated), trajectory plot,
                           track-on-frame overlay, labeled video with keypoints;
                           saved to  data/sessions/<name>/figures/
```

All videos are processed **sequentially** (one at a time) so GPU/CPU is not overloaded.

---

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.10 + |
| DeepLabCut | 2.3 + |
| CUDA + cuDNN | optional (GPU inference) |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Stopabit/gerbil-behavior-tracking-.git
cd gerbil-behavior-tracking-
```

### 2. Create a virtual environment (recommended)

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install core dependencies

```bash
pip install -r requirements.txt
```

### 4. Install DeepLabCut

DeepLabCut has GPU and CPU variants — choose the one that matches your hardware:

```bash
# CPU only
pip install deeplabcut

# GPU (install matching CUDA toolkit + cuDNN first, then:)
pip install "deeplabcut[tf]"
```

> Tested with `deeplabcut >= 2.3`.  
> Full DLC installation guide: https://deeplabcut.github.io/DeepLabCut/docs/installation.html

---

## Configuration

### DLC project path

The app needs to know where your trained DLC project lives.  
Set the `GERBIL_DLC_PROJECT` environment variable to the project root
(the folder that contains `config.yaml`):

```bash
# macOS / Linux
export GERBIL_DLC_PROJECT="/path/to/your/DLC_project"

# Windows (Command Prompt)
set GERBIL_DLC_PROJECT=C:\path\to\your\DLC_project

# Windows (PowerShell)
$env:GERBIL_DLC_PROJECT = "C:\path\to\your\DLC_project"
```

If the variable is not set the app falls back to `models/DLC/` inside the repo.

---

## Running the app

```bash
python app.py
```

---

## Output structure

After processing, each video gets its own session folder:

```
data/sessions/<video_stem>/
├── calibration.json          # arena calibration (auto-loaded on re-run)
├── arena.json                # calibration snapshot used for this run
├── dlc/
│   ├── <video>DLC_*.csv      # raw DLC output
│   ├── tracks_processed.csv  # filtered & interpolated keypoints
│   └── labeled.mp4           # video with keypoints drawn
├── tracking/
│   ├── trajectory_framewise.csv
│   └── qc.json
├── metrics/
│   ├── metrics_summary.csv   # one row per session
│   └── metrics_framewise.csv
└── figures/
    ├── heatmap_geometric.png
    ├── heatmap_accumulated.png
    ├── track.png
    └── track_on_frame.png
```

---

## Windows notes

The `windows` branch contains additional compatibility fixes:

- DLC path resolved via `GERBIL_DLC_PROJECT` env var (no hardcoded macOS paths)
- Video encoder automatically uses `avc1` (H.264 via Media Foundation) instead of `mp4v`
- `multiprocessing.freeze_support()` added for `.exe` bundling via PyInstaller

---

## Metrics

| Metric | Description |
|---|---|
| `total_distance_cm` | Sum of frame-to-frame displacement in centimetres |
| `mean_velocity_cm_s` | Mean speed over the session |
| `zone_time_*` | Frames spent in each arena zone (centre vs. periphery) |
| `heatmap` | Spatial occupancy histogram across the arena |
