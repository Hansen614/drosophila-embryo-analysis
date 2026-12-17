"""
QC generation for manual verification of boundary & spindle calls.
Produces:
  qc_segmentation.png      membrane + cell boundaries, several frames
  qc_spindles_dual.png     tubulin & membrane side by side w/ spindle outlines
  qc_spindle_crops.png     zoomed crops: each spindle + its cell boundary
  qc_tracking.png          cell trajectories (drift over time)
  qc_division_examples.png  example dividing cells through time
  qc_table.csv             curated per-cell rows for spot-checking
"""
import numpy as np
import pandas as pd
from skimage import segmentation, exposure
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from . import pipeline


def norm(im, p=(2, 99.7)):
    lo, hi = np.percentile(im, p)
    return exposure.rescale_intensity(im, in_range=(lo, hi), out_range=(0, 1))

def run(path, tables, qc_dir):
    qc_dir.mkdir(exist_ok=True, parents=True)
    tub, mem = pipeline.load(path)
    labels = np.load(tables / "labels.npy")
    feat = pd.read_csv(tables / "cell_features.csv.gz")
    spin = pd.read_csv(tables / "spindle_detections.csv.gz")
    T = tub.shape[0]

    # ---------- 1. segmentation overlay ----------------------------------
    fr = [5, 20, 35, 50]
    fig, ax = plt.subplots(1, len(fr), figsize=(5*len(fr), 5))
    for a, t in zip(ax, fr):
        a.imshow(norm(mem[t]), cmap='gray')
        b = segmentation.find_boundaries(labels[t])
        a.imshow(np.ma.masked_where(~b, b), cmap='autumn', alpha=0.9)
        a.set_title(f't={t}  cells={labels[t].max()}'); a.axis('off')
    fig.suptitle('QC 1 — membrane segmentation (red = cell boundaries)', fontsize=14)
    plt.tight_layout(); plt.savefig(f'{qc_dir}/qc_segmentation.png', dpi=95, bbox_inches='tight'); plt.close()

    # ---------- 2. dual-channel spindle overlay --------------------------
    fr = [10, 20, 25, 45]
    fig, ax = plt.subplots(2, len(fr), figsize=(5*len(fr), 10))
    for j, t in enumerate(fr):
        sp = spin[spin.frame == t]
        # tubulin
        ax[0, j].imshow(norm(tub[t]), cmap='magma')
        # membrane
        ax[1, j].imshow(norm(mem[t]), cmap='gray')
        b = segmentation.find_boundaries(labels[t])
        ax[1, j].imshow(np.ma.masked_where(~b, b), cmap='cool', alpha=0.5)
        for _, r in sp.iterrows():
            for a in (ax[0, j], ax[1, j]):
                e = mpl_ellipse(r)
                a.add_patch(e)
        ax[0, j].set_title(f'Tubulin  t={t}  ({len(sp)} spindles)'); ax[0, j].axis('off')
        ax[1, j].set_title(f'Membrane t={t}'); ax[1, j].axis('off')
    fig.suptitle('QC 2 — spindle detections (cyan ellipses) on tubulin (top) & membrane (bottom)',
                 fontsize=14)
    plt.tight_layout(); plt.savefig(f'{qc_dir}/qc_spindles_dual.png', dpi=90, bbox_inches='tight'); plt.close()

    # ---------- 3. spindle crops -----------------------------------------
    t = 20
    sp = spin[spin.frame == t].head(12)
    n = len(sp); cols = 4; rows = int(np.ceil(n/cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    ax = np.atleast_1d(ax).ravel()
    half = 35
    tt, mm, ll = norm(tub[t]), norm(mem[t]), labels[t]
    for i, (_, r) in enumerate(sp.iterrows()):
        cy, cx = int(r.y), int(r.x)
        y0, y1 = max(0, cy-half), min(512, cy+half)
        x0, x1 = max(0, cx-half), min(512, cx+half)
        rgb = np.zeros((y1-y0, x1-x0, 3))
        rgb[..., 0] = tt[y0:y1, x0:x1]      # red = tubulin
        rgb[..., 1] = mm[y0:y1, x0:x1]      # green = membrane
        ax[i].imshow(rgb)
        cellb = segmentation.find_boundaries(ll[y0:y1, x0:x1] == r.cell_label)
        ax[i].contour(cellb, colors='cyan', linewidths=1.2)
        ax[i].set_title(f'cell {int(r.cell_label)}  ecc={r.ecc:.2f}\nmaj={r.major:.0f}px',
                        fontsize=8); ax[i].axis('off')
    for k in range(i+1, len(ax)): ax[k].axis('off')
    fig.suptitle('QC 3 — spindle crops  (red=tubulin, green=membrane, cyan=assigned cell)',
                 fontsize=13)
    plt.tight_layout(); plt.savefig(f'{qc_dir}/qc_spindle_crops.png', dpi=100, bbox_inches='tight'); plt.close()

    # ---------- 4. tracking ----------------------------------------------
    fig, a = plt.subplots(figsize=(8, 8))
    a.imshow(norm(mem[T//2]), cmap='gray')
    long = feat.groupby('track_id').filter(lambda g: len(g) >= 15)
    tids = long['track_id'].unique()[:120]
    cmap = plt.cm.hsv(np.linspace(0, 1, len(tids)))
    for c, tid in zip(cmap, tids):
        g = feat[feat.track_id == tid].sort_values('frame')
        a.plot(g.x, g.y, '-', color=c, lw=0.8, alpha=0.8)
    a.set_title(f'QC 4 — cell trajectories (>=15 frames, {len(tids)} shown)'); a.axis('off')
    plt.tight_layout(); plt.savefig(f'{qc_dir}/qc_tracking.png', dpi=95, bbox_inches='tight'); plt.close()

    # ---------- 5. division example tracks -------------------------------
    # tracks that ever have a spindle
    div_tracks = feat[feat.has_spindle == True]['track_id'].value_counts().head(3).index
    fig, ax = plt.subplots(len(div_tracks), 6, figsize=(18, 3*len(div_tracks)))
    ax = np.atleast_2d(ax)
    for ri, tid in enumerate(div_tracks):
        g = feat[feat.track_id == tid].sort_values('frame')
        # pick frame where spindle appears, show window around it
        sp_frames = g[g.has_spindle == True]['frame'].values
        center = int(sp_frames[len(sp_frames)//2]) if len(sp_frames) else int(g.frame.median())
        wins = [center-4, center-2, center, center+2, center+4, center+6]
        for ci, t in enumerate(wins):
            a = ax[ri, ci]
            if 0 <= t < T:
                row = g[g.frame == t]
                if len(row):
                    cy, cx = int(row.y.iloc[0]), int(row.x.iloc[0])
                else:
                    cy, cx = int(g.y.median()), int(g.x.median())
                half = 40
                y0,y1=max(0,cy-half),min(512,cy+half); x0,x1=max(0,cx-half),min(512,cx+half)
                rgb=np.zeros((y1-y0,x1-x0,3))
                rgb[...,0]=norm(tub[t])[y0:y1,x0:x1]; rgb[...,1]=norm(mem[t])[y0:y1,x0:x1]
                a.imshow(rgb)
                hs = len(row) and bool(row.has_spindle.iloc[0])
                a.set_title(f't={t}{"  ← spindle" if hs else ""}', fontsize=8,
                            color='darkorange' if hs else 'black')
            a.axis('off')
        ax[ri,0].set_ylabel(f'track {tid}', fontsize=9)
    fig.suptitle('QC 5 — example dividing cells through time (red=tubulin, green=membrane)',
                 fontsize=13)
    plt.tight_layout(); plt.savefig(f'{qc_dir}/qc_division_examples.png', dpi=95, bbox_inches='tight'); plt.close()

    # ---------- 6. QC table ----------------------------------------------
    # curated subset: all spindle-positive cells in four frames + sample of negatives
    qc_rows = []
    for t in [10, 20, 25, 45]:
        ft = feat[feat.frame == t]
        pos = ft[ft.has_spindle == True]
        neg = ft[ft.has_spindle == False].sample(min(8, (ft.has_spindle==False).sum()),
                                                 random_state=t)
        qc_rows.append(pd.concat([pos, neg]))
    qc = pd.concat(qc_rows)
    cols = ['frame','track_id','label','y','x','area','perimeter','circularity',
            'eccentricity','solidity','major','minor','mem_mean','tub_mean',
            'n_neighbors_60px','local_density','n_spindles','has_spindle','displacement']
    cols = [c for c in cols if c in qc.columns]
    qc[cols].round(3).to_csv(f'{qc_dir}/qc_table.csv', index=False)
    print('QC table rows:', len(qc))
    print('QC saved to', qc_dir)

# helper
def mpl_ellipse(r):
    # orientation in skimage: angle from row-axis; convert
    ang = np.degrees(-r.orient) + 90
    return Ellipse((r.x, r.y), width=r.major, height=r.minor, angle=ang,
                   fill=False, edgecolor='cyan', lw=1.3)
