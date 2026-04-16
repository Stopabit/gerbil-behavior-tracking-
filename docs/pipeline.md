# Processing Pipeline (Draft)

1. **Video selection**: User picks a video; session folder created under `data/sessions/<video_stem>/`.
2. **Arena calibration**: First frame is displayed; user clicks arena corners; calibration saved to `calibration.json`.
3. **DLC inference**: `core.dlc_engine.DLCEngine` runs the trained model on the video; CSV output stored in the session folder.
4. **Tracking cleanup**: `core.tracking.TrackPostProcessor` filters by likelihood, interpolates gaps, and writes `tracks_processed.csv`.
5. **Metrics + visualization**: `core.metrics.MetricsComputer`, `core.heatmaps.HeatmapGenerator`, and `core.plots.PlotFactory` generate summary numbers and QC plots.
6. **Batch mode**: `core.batch.BatchProcessor` executes the entire flow for all videos in a directory.
