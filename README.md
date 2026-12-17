# Cell division dynamics in a *Drosophila* embryo

[Findings](#findings) · [Image analysis](#image-analysis) · [Quick start](#quick-start) · [Frame data](example/per_frame_summary.csv) · [中文说明与数据字典](docs/zh.md)

Do different regions of an embryo enter mitosis together? Do spindles follow the long axes of their host cells? This Systems Biology project explores both questions in a single dual-channel fluorescence movie using Python, scikit-image and Trackpy.

![Across 56 frames, the upper-left spindle count signal leads the lower-right signal by two frames at the best-fitting projection.](docs/figures/overview.png)

*Each stroke marks one spindle detection at its measured position and orientation. The dashed line separates the two regions compared on the right. The same spindle can appear in multiple frames.*

## Findings

**Timing varied across the field of view.** The upper-left signal led the lower-right signal by **two frames (91.1 s)** at the strongest cross-correlation (*r* = 0.482). The analysis selected both the axis and the lag from this movie, so the pattern alone cannot establish a propagating wave.

**Spindles tended to align with the long cell axis.** Across 1,004 detections in elongated compartments, the mean acute angle was **36.9°**, compared with 45° for uniformly random orientations. The analysis measured both axes in the same frame, when the spindle was already visible. [View the angle distribution](docs/figures/qB_hertwig.png)

<details>
<summary><strong>How the two regions were selected</strong></summary>

The [spatial analysis](embryo/spatial.py) projects spindle positions onto 36 axes in 5° steps. For each axis it splits the detections at the median projection, detrends the two count series and scans lags from −7 to +7 frames.

![Axis scan, kymograph and regional time series](docs/figures/qA_wave.png)

The best axis was 55° clockwise from image right. The code compares the low-projection signal at `t + lag` with the high-projection signal at `t`. A lag of −2 therefore places the upper-left signal earlier.

</details>

### What changed around spindle onset?

The [morphology analysis](embryo/morphology.py) defines onset as a transition from no detected spindle to a detected spindle in the same track. It standardizes area and circularity within each frame.

| Measurement | Observation |
| :--- | :--- |
| [Cell area](docs/figures/q1_area.png) | Across 645 onsets, area at the preceding observation averaged **0.68 SD** above the frame mean. |
| [Local density](docs/figures/q2_density.png) | Spindle-positive compartments had fewer neighbours within 60 px. Across 128 × 128 px tiles, cell count and spindle-positive fraction showed little association (Spearman ρ = −0.038). |
| [Circularity](docs/figures/q3_circularity_dynamics.png) | Across 527 paired windows, mean circularity rose from **0.177 to 0.241 SD** above the frame mean after onset. |

## Image analysis

![Spider-GFP membrane images with watershed boundaries in red at frames 5, 20, 35 and 50](docs/figures/qc_segmentation.png)

*The same field of view at four time points. Red contours mark the boundaries of membrane-defined compartments.*

1. **Segment membranes.** The [pipeline](embryo/pipeline.py) uses Spider-GFP to locate the tissue and seed a watershed inside each compartment. It records 28,913 compartment observations across 56 frames.
2. **Assign spindles.** Shape and local contrast filters identify candidates in the Tubulin-mCherry channel. Each candidate with a match goes to the compartment with the largest overlap. [Inspect assignments](docs/figures/qc_spindle_crops.png)
3. **Track motion.** Trackpy links observations into 2,769 tracks using nearby velocities. Links can bridge up to three missing frames, so consecutive observations may differ in time spacing. [View trajectories](docs/figures/qc_tracking.png)

**Scope.** Spindle detections serve as a proxy for mitotic activity. A track can fragment, and the pipeline does not infer daughter lineages. Measurements use pixels because the movie lacks spatial calibration. Repeated observations and spatial dependence limit statistical inference. No independent annotations were available to estimate detector precision or recall.

## Quick start

With Python 3.13, run these commands from the repository root. The [bundled measurements](example) reproduce all five analyses without the original TIFF.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m embryo
```

Open `results/analysis/` for five figures, the axis scan and CSV/JSON summaries. Use `--output another-directory` to keep runs separate.

<details>
<summary><strong>Rebuild the overview and run the tests</strong></summary>

```bash
python -m docs.overview
python -m unittest discover -s tests -v
```

The [overview script](docs/overview.py) writes `docs/figures/overview.png`. The [tests](tests/test_analysis.py) check lag direction, axial angles, spindle assignment, table consistency and reference results.

</details>

<details>
<summary><strong>Run segmentation and tracking on the original TIFF</strong></summary>

The original course movie is excluded. The thresholds and quality checks are specific to this 16-bit ImageJ stack. It uses TCYX order, shape 56 × 2 × 512 × 512, with Tubulin-mCherry in C0, Spider-GFP in C1 and 45.549 seconds between frames. [Input checksum and column definitions](docs/zh.md)

```bash
python -m embryo --input "data/Spider-GFP Tubulin-mCherry For System Bio Training.tif" --output results/full
```

Under `results/full/`, the pipeline writes the label stack and measurements to `tables/`, inspection plots and a spot-check table to `qc/`, and statistical results to `analysis/`.

</details>
