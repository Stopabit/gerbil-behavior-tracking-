# Gerbil OFT — Automated Open Field Test Analysis

Desktop application for automated behavioral analysis of Mongolian gerbil (*Meriones unguiculatus*) **Open Field Test (OFT)** recordings. The tool combines a PySide6 GUI with [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) markerless pose estimation to extract ethologically relevant movement metrics from video — replacing manual scoring with a reproducible, high-throughput pipeline.

## Biological Background

The **Open Field Test** is one of the most widely used paradigms in behavioral neuroscience and pharmacology. An animal is placed into an unfamiliar, enclosed arena and its spontaneous locomotor and exploratory activity is recorded over a fixed time window (typically 5-10 min).

The test exploits a natural conflict: the drive to explore a novel environment versus the aversion to open, exposed spaces (predation risk). This conflict produces measurable behavioral signatures:

| Behavioral readout | What it captures | Interpretation |
|---|---|---|
| **Total distance** | Locomotor activity | General arousal, motor function |
| **Time in center vs. periphery** | Thigmotaxis (wall-hugging) | Anxiety-like behavior — anxious animals avoid the center |
| **Center entries & latency** | Exploratory drive | Willingness to leave the safe peripheral zone |
| **Freezing bouts** | Immobility episodes | Fear-related behavior |
| **Mean / median velocity** | Movement dynamics | Habituation over time, drug effects on locomotion |
| **Wall distance** | Spatial preference | Quantitative thigmotaxis measure |

Mongolian gerbils are a valuable model for studies of epilepsy, stroke, hearing, and stress because they combine a rich behavioral repertoire with well-characterized seizure susceptibility and auditory physiology. The OFT in gerbils is used to assess baseline anxiety, monitor drug effects, and evaluate post-surgical behavioral recovery.

### Why automated tracking?

Manual scoring (stopwatch + observer) is subjective, slow, and limited to a few coarse metrics. DeepLabCut-based markerless tracking provides:

- **Frame-level resolution** (30 fps = 9 000-18 000 data points per session)
- **Multi-keypoint body model** — 10 anatomical landmarks tracked simultaneously
- **Reproducibility** — no inter-observer variability
- **Rich derived metrics** — heatmaps, velocity profiles, zone transitions

## DeepLabCut Model

The bundled DLC model (ResNet-50, 50 000 iterations) was trained on manually labeled gerbil video frames and tracks **10 body keypoints**:

```
nose ── head_top
            │
    paw_front_left ── paw_front_right
            │
        body_mid
            │
    paw_back_left ── paw_back_right
            │
        tail_base ── tail_mid ── tail_tip
```

A **Virtual Body Center (VBC)** is computed as a likelihood-weighted average of `body_mid`, `tail_base`, `tail_mid`, `head_top`, and `tail_tip` — this gives a robust centroid even when individual keypoints are occluded.

## Example: Single-Session Walkthrough

Below is a walkthrough of what happens when a single gerbil OFT recording (session `MAH00617`) is processed through the pipeline.

### 1. Arena calibration

The user marks four arena corners on the first video frame and enters the physical dimensions (68 x 46 cm). The app computes a pixel-to-cm scale factor and defines a center zone (48 x 26 cm):

```json
{
  "arena_size_cm": [68.0, 46.0],
  "center_zone_size_cm": [48.0, 26.0],
  "frame_rotation_deg": 4.0
}
```

### 2. DLC inference

DeepLabCut runs the trained ResNet-50 model on the video. For each frame, it outputs x/y pixel coordinates and a likelihood score for all 10 keypoints. Raw output is saved as a CSV in `data/sessions/MAH00617/dlc/`.

### 3. Post-processing

- Keypoints with likelihood < 0.6 are masked as missing
- Short gaps (up to 2 s) are linearly interpolated
- Pixel coordinates are converted to mm using the calibration scale
- Frame-by-frame speed is computed (displacement between consecutive frames x FPS)
- Each frame is flagged as `raw`, `interpolated`, or `missing`

### 4. Metrics summary

A single-row CSV is produced with the session's behavioral profile:

| Metric | Value (example) |
|---|---|
| `total_distance_mm` | ~15 000 mm |
| `mean_speed_mm_s` | ~50 mm/s |
| `center_entries` | 12 |
| `latency_first_center_entry_s` | 8.3 s |
| `time_in_center_fraction` | 0.15 |
| `time_in_periphery_fraction` | 0.85 |
| `freezing_time_s` | 22.4 s |
| `number_of_freezing_bouts` | 7 |
| `mean_wall_distance_mm` | 45 mm |

A typical anxious gerbil spends > 80% of time in the periphery with few center entries — consistent with the thigmotaxis pattern described in the OFT literature.

### 5. Visualizations

The pipeline generates four figures per session:

- **`heatmap_geometric.png`** — 2D occupancy histogram showing where the animal spent most time
- **`heatmap_accumulated.png`** — motion-weighted activity map overlaid on the video frame (highlights active zones vs. resting spots)
- **`track.png`** — full XY trajectory in arena coordinates
- **`track_on_frame.png`** — trajectory overlaid on the first video frame for spatial context

Plus a **labeled video** (`labeled.mp4`) with all 10 keypoints drawn on each frame for visual QC.

## Pipeline Overview

```
Video files (.mp4 / .avi / .mov)
        │
        ▼
  [1] Video selection        — GUI file picker, multi-video queue
        │
        ▼
  [2] Arena calibration      — interactive corner marking, rotation, center zone
        │                      saved to calibration.json (auto-loaded on re-run)
        ▼
  [3] DLC inference          — ResNet-50 pose estimation, 10 keypoints per frame
        │
        ▼
  [4] Post-processing        — likelihood filter → interpolation → px-to-mm scaling
        │                      → VBC computation → speed calculation
        ▼
  [5] Metrics                — per-session summary + frame-wise behavioral scores
        │
        ▼
  [6] Visualization          — heatmaps, trajectory, labeled video
```

All videos are processed **sequentially** (one at a time) so GPU/CPU is not overloaded. The GUI remains responsive — DLC inference runs in a background thread.

## Repository Structure

```
.
├── app.py                      # Application entry point
├── config.py                   # Path resolution and configuration
├── requirements.txt            # Python dependencies (DLC installed separately)
├── core/
│   ├── arena.py                # Arena calibration data model
│   ├── batch.py                # Batch processing over video folders
│   ├── dlc_engine.py           # DeepLabCut inference wrapper
│   ├── heatmaps.py             # Occupancy and motion-weighted heatmaps
│   ├── metrics.py              # OFT behavioral metrics (distance, zones, freezing)
│   ├── pipeline.py             # End-to-end processing coordinator
│   ├── plots.py                # Trajectory and overlay plots
│   ├── tracking.py             # VBC computation, filtering, interpolation
│   └── video_io.py             # Video reading and labeled video rendering
├── gui/
│   ├── main_window.py          # Main window, navigation, background pipeline worker
│   ├── arena_calibrator.py     # Arena calibration screen
│   ├── video_selector.py       # Video file picker
│   └── widgets.py              # Interactive arena frame widget (drag, resize, rotate)
├── models/DLC/                 # Trained DeepLabCut model (ResNet-50, 50k iterations)
├── data/sessions/              # Per-video session folders with calibrations
└── docs/
    ├── pipeline.md
    └── metrics_definition.md
```

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| DeepLabCut | 2.3+ |
| CUDA + cuDNN | optional (GPU inference) |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Stopabit/gerbil-behavior-tracking-.git
cd gerbil-behavior-tracking-
```

### 2. Create a virtual environment

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install DeepLabCut

```bash
# CPU only
pip install deeplabcut

# GPU (requires matching CUDA + cuDNN)
pip install "deeplabcut[tf]"
```

> Full DLC installation guide: https://deeplabcut.github.io/DeepLabCut/docs/installation.html

## Configuration

The app ships with a trained DLC model under `models/DLC/`. To use a different model, set the `GERBIL_DLC_PROJECT` environment variable:

```bash
export GERBIL_DLC_PROJECT="/path/to/your/DLC_project"   # macOS / Linux
set GERBIL_DLC_PROJECT=C:\path\to\DLC_project            # Windows
```

## Running

```bash
python app.py
```

## Metrics Reference

| Metric | Unit | Description |
|---|---|---|
| `total_distance_mm` | mm | Total path length (sum of inter-frame displacements) |
| `mean_speed_mm_s` | mm/s | Average locomotor speed |
| `median_speed_mm_s` | mm/s | Median speed (robust to outlier frames) |
| `center_entries` | count | Number of transitions into the center zone |
| `latency_first_center_entry_s` | s | Time until first center zone entry |
| `time_in_center_fraction` | 0-1 | Fraction of session spent in center |
| `time_in_periphery_fraction` | 0-1 | Fraction of session spent in periphery |
| `freezing_time_s` | s | Total time below freezing speed threshold (20 mm/s) |
| `number_of_freezing_bouts` | count | Discrete freezing episodes |
| `mean_wall_distance_mm` | mm | Average distance to nearest arena wall |
| `time_near_wall_fraction` | 0-1 | Fraction of session within 50 mm of a wall |

## Branches

- **`main` / `macos`** — primary development branch (macOS)
- **`windows`** — cross-platform adaptations: `GERBIL_DLC_PROJECT` env var, `avc1` video codec, `freeze_support()` for PyInstaller

## Technologies

Python | PySide6 | DeepLabCut | OpenCV | NumPy | pandas | matplotlib | SciPy

## References

1. Mathis, A. et al. DeepLabCut: markerless pose estimation of user-defined body parts with deep learning. *Nature Neuroscience* **21**, 1281-1289 (2018). [DOI:10.1038/s41593-018-0209-y](https://doi.org/10.1038/s41593-018-0209-y)
2. Seibenhener, M. L. & Wooten, M. C. Use of the Open Field Maze to measure locomotor and anxiety-like behavior in mice. *Journal of Visualized Experiments* **96**, e52434 (2015). [DOI:10.3791/52434](https://doi.org/10.3791/52434)

## License

MIT
