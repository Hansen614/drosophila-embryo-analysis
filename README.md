# Cell division dynamics in a Drosophila embryo

[中文说明与数据字典](docs/zh.md) · [Frame summaries](example/per_frame_summary.csv) · [Analysis code](embryo)

How does the timing of mitosis vary across an embryo, and how closely does a spindle align with its host cell? This Systems Biology project follows membrane-defined compartments in one dual-channel fluorescence movie. It combines seeded watershed segmentation, velocity-based tracking and rule-based spindle detection.

![Membrane segmentation at four points in the movie, with detected boundaries in red](docs/figures/qc_segmentation.png)

**56 frames · 28,913 cell observations · 2,769 tracks · 1,245 spindle detections**

These counts describe observations in one field of view. A spindle may appear in several frames, and a track can fragment. The detector uses image features and requires no trained weights.

## Run the analysis

Use Python 3.13 from the repository root. The default command reads the bundled [measurement tables](example) and recreates all five analyses without the original movie.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m embryo
python -m unittest discover -s tests -v
```

Look in `results/analysis/` for five plots, a table of the axis scan, and CSV and JSON summaries. Use `--output another-directory` to keep runs separate.

## What the movie shows

| Question | Observation |
| --- | --- |
| [Cell size](docs/figures/q1_area.png) | At the last observation before 645 spindle onsets, mean area was 0.68 SD above the corresponding frame mean. |
| [Local density](docs/figures/q2_density.png) | Spindle-positive compartments had fewer neighbours. At the scale of 128 × 128 px tiles, cell count and spindle-positive fraction showed little association (Spearman ρ = −0.038). |
| [Cell shape](docs/figures/q3_circularity_dynamics.png) | Mean standardized circularity increased from 0.177 around onset to 0.241 afterward across 527 paired windows. |
| [Spatial timing](docs/figures/qA_wave.png) | The strongest correlation between the two halves occurred along a 55° projection at a lag of two frames (91.1 s, r = 0.482). |
| [Spindle orientation](docs/figures/qB_hertwig.png) | Among 1,004 detections in elongated compartments, the mean acute angle to the cell's long axis was 36.9°. Uniform relative orientations would average 45°. |

![Projection angle scan, kymograph and detrended traces for the selected halves](docs/figures/qA_wave.png)

**Reading the lag.** Image coordinates increase rightward and downward. The code correlates low-projection counts at time `t + lag` with high-projection counts at `t`. The best lag of −2 places the low-projection side (toward the upper left) earlier. This corrects the reversed direction label in the original course write-up. The axis and lag were selected on the same movie, so this exploratory pattern alone cannot establish a propagating wave.

## From pixels to measurements

To regenerate the measurements and [track overlays](docs/figures/qc_tracking.png), supply the original course TIFF locally. The raw movie is excluded. The analysis expects the original 16-bit ImageJ hyperstack in **TCYX** order, shape **56 × 2 × 512 × 512**, sampled every 45.549 seconds. The thresholds, timing and QC frames are specific to this acquisition.

```bash
python -m embryo --input "data/Spider-GFP Tubulin-mCherry For System Bio Training.tif" --output results/full
```

1. **Segment.** The Spider-GFP membrane channel (C1) defines a tissue mask. Local maxima in the inverted signal seed a watershed.
2. **Detect and assign.** After background subtraction in Tubulin-mCherry (C0), shape and local contrast filters select spindle candidates. Each candidate goes to the compartment with the largest overlap.
3. **Link.** Trackpy predicts motion from nearby velocities. Tracks can bridge up to three missed frames. The onset windows use successive observations, so temporal spacing may vary.
4. **Review.** Inspect `qc/` for segmentation, candidate crops, tracking and a spot-check table. Find the label stack and measurements in `tables/` and statistical outputs in `analysis/`.

[Inspect spindle assignments](docs/figures/qc_spindle_crops.png) · [Column definitions and input checksum](docs/zh.md)

### Interpretation limits

Spindle detection is a proxy for mitotic activity. The pipeline does not reconstruct daughter lineages. Lengths use pixels because physical calibration was unavailable. Repeated observations, spatial dependence and scanning multiple axes limit inference. Treat the reported tests as descriptive for this movie. No independent annotated benchmark was available to estimate detector precision or recall.
