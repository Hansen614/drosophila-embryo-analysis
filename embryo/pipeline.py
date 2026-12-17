"""
Drosophila embryo time-lapse analysis pipeline  (Steps 1-4)
============================================================
Input : 2-channel ImageJ hyperstack (T=56, C=2, 512x512, uint16)
        C0 = Tubulin-mCherry  (microtubules / mitotic spindles)
        C1 = Spider-GFP        (cell membranes)

Step 1  Load & preprocess (embryo mask, photobleach note)
Step 2  Membrane segmentation (seeded watershed on GFP)
Step 3  Per-cell feature extraction (shape, intensity, local density)
Step 3.5 Cell tracking across frames (trackpy; cells drift over time)
Step 4  Spindle detection on tubulin, combined with membrane boundaries,
        -> per-cell `has_spindle` flag and division events

Outputs: gzipped cell and spindle tables, label stack, frame and run summaries.
"""
import json
import numpy as np
import pandas as pd
import tifffile
from skimage import filters, morphology, measure, segmentation, exposure
from scipy import ndimage as ndi
import trackpy as tp

from . import FRAME_INTERVAL_S, SHAPE

CH_TUB, CH_MEM = 0, 1


def load(path):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        if series.shape != SHAPE or series.axes != "TCYX" or series.dtype != np.uint16:
            raise ValueError(f"Expected a uint16 TCYX stack {SHAPE}, got "
                             f"{series.dtype} {series.axes} {series.shape}")
        data = series.asarray().astype(np.float32)
    return data[:, CH_TUB], data[:, CH_MEM]


def embryo_mask(m, thr_mult=1.0, erode=8):
    """Tissue vs dark vignette background. Heavy smoothing -> solid tissue blob.
    thr_mult<1 / smaller erode => more generous (keeps tissue near the edge)."""
    sm  = filters.gaussian(m, 18)
    thr = filters.threshold_otsu(sm)
    mask = sm > thr * thr_mult
    mask = ndi.binary_fill_holes(mask)
    lbl  = measure.label(mask)
    if lbl.max() > 0:
        sizes = np.bincount(lbl.ravel()); sizes[0] = 0
        mask  = lbl == sizes.argmax()
    mask = ndi.binary_fill_holes(mask)
    if erode > 0:
        mask = morphology.erosion(mask, morphology.disk(erode))
    return mask

# ============================================================================
# STEP 2 -- membrane segmentation (seeded watershed)
# ============================================================================
def segment_membrane(m, mask, h=0.06, smooth=1.2, min_cell=60):
    """Cells = dark interiors enclosed by bright GFP membrane ridges."""
    md = filters.gaussian(m, smooth)
    lo, hi = np.percentile(md[mask], [1, 99])
    mn = exposure.rescale_intensity(md, in_range=(lo, hi), out_range=(0, 1))
    # seeds: regional maxima of the inverted membrane (cell interiors)
    seeds = morphology.h_maxima(1 - mn, h)
    markers = measure.label(seeds)
    markers[~mask] = 0
    lbl = segmentation.watershed(mn, markers, mask=mask)
    lbl = _drop_small(lbl, min_cell)
    return lbl

def _drop_small(lbl, min_size):
    sizes = np.bincount(lbl.ravel())
    remove = np.where(sizes < min_size)[0]
    remove = remove[remove != 0]
    if len(remove):
        lbl = lbl.copy(); lbl[np.isin(lbl, remove)] = 0
    return measure.label(lbl)

# ============================================================================
# STEP 4 -- spindle detection on tubulin
# ============================================================================
def detect_spindles(s, tissue_tight, tissue_wide):
    """Bright, elongated, compact tubulin structures = mitotic spindles.
    Threshold is estimated over `tissue_tight` (robust, not dragged down by the
    dark vignette) but candidates are accepted anywhere in `tissue_wide` so that
    spindles near the embryo edge are not lost. Flat dark corners never fire
    because the top-hat `detail` there is ~0.
    Returns (label image of kept spindles, list of regionprops dicts)."""
    bg     = filters.gaussian(s, 12)            # diffuse MT network / background
    detail = np.clip(s - bg, 0, None)           # white-tophat-like enhancement
    dn     = filters.gaussian(detail, 1.0)
    # Spindles are missed mainly because of SIZE caps + the eroded mask, NOT
    # because they are dim -> keep a HIGH intensity bar (suppresses the dense
    # central MT network = false positives) but allow large objects + search to
    # the embryo edge.
    thr    = np.percentile(dn[tissue_tight], 96.5)
    cand   = (dn > thr) & tissue_wide
    cand   = morphology.remove_small_objects(cand, max_size=30)
    cand   = morphology.closing(cand, morphology.disk(2), mode="ignore")
    lbl    = measure.label(cand)
    keep   = np.zeros_like(lbl)
    recs, n = [], 0
    for p in measure.regionprops(lbl, intensity_image=s):
        # recall-favouring shape gate (elongated bright object), wide size range
        aspect = p.axis_major_length / max(p.axis_minor_length, 1e-6)
        if not (45 <= p.area <= 1600 and p.eccentricity >= 0.66
                and 11 <= p.axis_major_length <= 80 and p.solidity >= 0.58
                and aspect >= 1.6):
            continue
        # CONTRAST gate: a real spindle stands out sharply from its surround.
        # Network-embedded false positives have low core/ring contrast.
        m    = lbl == p.label
        ring = (morphology.dilation(m, morphology.disk(6))
                & ~morphology.dilation(m, morphology.disk(2)))
        contrast = dn[m].mean() / (dn[ring].mean() + 1e-6)
        if contrast < 4.5:
            continue
        n += 1; keep[m] = n
        cy, cx = p.centroid
        recs.append(dict(spindle_id=n, y=cy, x=cx, area=p.area,
                         ecc=p.eccentricity, major=p.axis_major_length,
                         minor=p.axis_minor_length, solidity=p.solidity,
                         aspect=aspect, contrast=contrast,
                         mean_int=p.intensity_mean, orient=p.orientation))
    return keep, recs

# ============================================================================
# STEP 3 -- per-cell features
# ============================================================================
def cell_features(lbl, mem, tub, frame):
    rows = []
    pm = measure.regionprops(lbl, intensity_image=mem)
    pt = {p.label: p for p in measure.regionprops(lbl, intensity_image=tub)}
    for p in pm:
        per = p.perimeter if p.perimeter > 0 else np.nan
        circ = 4*np.pi*p.area/(per**2) if per and per > 0 else np.nan
        cy, cx = p.centroid
        rows.append(dict(
            frame=frame, label=p.label, y=cy, x=cx,
            area=p.area, perimeter=per, cell_orientation=p.orientation,
            circularity=min(circ, 1.0) if circ==circ else np.nan,
            eccentricity=p.eccentricity, solidity=p.solidity,
            major=p.axis_major_length, minor=p.axis_minor_length,
            mem_mean=p.intensity_mean,
            tub_mean=pt[p.label].intensity_mean if p.label in pt else np.nan,
        ))
    df = pd.DataFrame(rows)
    if len(df):
        df = _local_density(df, lbl.shape)
    return df

def _local_density(df, shape, radius=60):
    """Neighbours within `radius` px and local cell density (cells / area)."""
    pts = df[['y', 'x']].values
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    n_within = np.array([len(tree.query_ball_point(p, radius)) - 1 for p in pts])
    df['n_neighbors_60px'] = n_within
    df['local_density'] = n_within / (np.pi * radius**2)   # cells per px^2
    return df

# ============================================================================
# assign spindles to cells (combine channels)
# ============================================================================
def assign_spindles(lbl, spindle_lbl, spindle_recs):
    """A cell is dividing if it contains a detected spindle. Assign each spindle
    to the membrane-cell that overlaps it most."""
    has = {}
    for r in spindle_recs:
        sid = r['spindle_id']
        ys, xs = np.where(spindle_lbl == sid)
        cell_ids = lbl[ys, xs]
        cell_ids = cell_ids[cell_ids > 0]
        if len(cell_ids):
            cid = np.bincount(cell_ids).argmax()
            r['cell_label'] = int(cid)
            has[cid] = has.get(cid, 0) + 1
        else:
            r['cell_label'] = 0
    return has   # {cell_label: n_spindles}

# ============================================================================
# MAIN
# ============================================================================
def run(path, out):
    out.mkdir(parents=True, exist_ok=True)
    tp.quiet()
    print("STEP 1  loading ...")
    tub, mem = load(path)
    T, H, W = tub.shape
    print(f"  shape T={T} ({(T-1)*FRAME_INTERVAL_S/60:.1f} min)  {H}x{W}")

    labels   = np.zeros((T, H, W), np.int32)
    all_feat = []
    all_spin = []

    print("STEP 2-4  per-frame segmentation / features / spindles ...")
    for t in range(T):
        mask      = embryo_mask(mem[t], thr_mult=0.95, erode=4)   # segmentation
        mask_wide = embryo_mask(mem[t], thr_mult=0.82, erode=2)   # spindle search
        lbl  = segment_membrane(mem[t], mask)
        labels[t] = lbl

        sp_lbl, sp_recs = detect_spindles(tub[t], mask, mask_wide)
        has = assign_spindles(lbl, sp_lbl, sp_recs)
        for r in sp_recs:
            r['frame'] = t
        all_spin.extend(sp_recs)

        df = cell_features(lbl, mem[t], tub[t], t)
        if len(df):
            df['n_spindles']  = df['label'].map(has).fillna(0).astype(int)
            df['has_spindle'] = df['n_spindles'] > 0
        all_feat.append(df)
        if t % 10 == 0 or t == T-1:
            ncell = lbl.max(); nsp = len(sp_recs)
            print(f"  t={t:2d}  cells={ncell:3d}  spindles={nsp:2d}")

    feat = pd.concat(all_feat, ignore_index=True)
    spin = pd.DataFrame(all_spin)

    # ---- STEP 3.5  tracking ------------------------------------------------
    print("STEP 3.5  tracking cells across frames ...")
    tp.linking.Linker.MAX_SUB_NET_SIZE = 60
    # cells drift with a locally-coherent velocity -> use a nearest-velocity
    # predictor so links survive the directional movement between frames
    pred = tp.predict.NearestVelocityPredict()
    linked = pred.link_df(feat.copy(),
                          search_range=12, memory=3,
                          pos_columns=['y', 'x'], t_column='frame',
                          adaptive_stop=3, adaptive_step=0.92)
    linked = linked.rename(columns={'particle': 'track_id'})
    # movement: displacement per track between successive observations (links may span gaps)
    linked = linked.sort_values(['track_id', 'frame'])
    linked['dx'] = linked.groupby('track_id')['x'].diff()
    linked['dy'] = linked.groupby('track_id')['y'].diff()
    linked['displacement'] = np.hypot(linked['dx'], linked['dy'])

    np.save(out / "labels.npy", labels)
    linked.to_csv(out / "cell_features.csv.gz", index=False)
    spin.to_csv(out / "spindle_detections.csv.gz", index=False)
    frames = linked.groupby("frame").agg(
        n_cells=("label", "size"), frac_dividing=("has_spindle", "mean"),
        mean_cell_area=("area", "mean"), median_cell_area=("area", "median"),
        mean_circularity=("circularity", "mean"), mean_neighbors_60px=("n_neighbors_60px", "mean"))
    frames["time_s"] = frames.index * FRAME_INTERVAL_S
    frames["time_min"] = frames.time_s / 60
    frames["n_spindles"] = spin.groupby("frame").size().reindex(frames.index, fill_value=0)
    frames.to_csv(out / "per_frame_summary.csv")
    summary = dict(T=T, frame_interval_s=FRAME_INTERVAL_S,
                   n_cells_mean=float(frames.n_cells.mean()),
                   n_tracks=int(linked.track_id.nunique()), n_cell_frames=len(linked),
                   n_spindles_total=len(spin), spindles_per_frame=frames.n_spindles.tolist())
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(linked)} cell observations, {summary['n_tracks']} tracks, {len(spin)} spindle detections")
