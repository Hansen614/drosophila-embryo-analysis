"""Spatial timing of spindle detections and spindle-to-cell axis alignment."""
import json
import numpy as np
import pandas as pd
from scipy import ndimage, stats
import matplotlib.pyplot as plt
from . import FRAME_INTERVAL_S as FINT, SHAPE

T = SHAPE[0]


def detrend(counts):
    """isolate the cyclic component: subtract slow baseline (nuclei doubling)."""
    return ndimage.gaussian_filter1d(counts, 1.0) - ndimage.gaussian_filter1d(counts, 6)

def half_series(fr, mask):
    return detrend(np.bincount(fr[mask], minlength=T).astype(float))

def xcorr(a, b, maxlag=7):
    """Correlate a[t + lag] with b[t]. A negative lag means a leads b."""
    if len(a) != len(b) or maxlag >= len(a) - 1:
        raise ValueError("Use equal lengths with at least two overlapping samples")
    n = len(a)
    best, bl = -np.inf, 0
    for L in range(-maxlag, maxlag + 1):
        cc = np.corrcoef(a[L:], b[:n - L])[0, 1] if L >= 0 else np.corrcoef(a[:n + L], b[-L:])[0, 1]
        if np.isfinite(cc) and cc > best:
            best, bl = cc, L
    if not np.isfinite(best):
        raise ValueError("No finite correlation for this pair of time series")
    return bl, best


def leading_side(lag):
    if lag == 0:
        return "neither"
    return "low-projection" if lag < 0 else "high-projection"


def wave_analysis(sp, rep, plots):
    x, y, fr = sp.x.values, sp.y.values, sp.frame.values
    # scan projection angle for the axis with the strongest metachrony
    scan = []
    for deg in range(0, 180, 5):
        th = np.radians(deg); p = x * np.cos(th) + y * np.sin(th); med = np.median(p)
        lag, c = xcorr(half_series(fr, p < med), half_series(fr, p >= med))
        scan.append((deg, lag, c))
    scan = pd.DataFrame(scan, columns=['angle', 'lag', 'corr'])
    best = scan.loc[scan['corr'].idxmax()]
    th = np.radians(best.angle); p = x * np.cos(th) + y * np.sin(th); med = np.median(p)
    rep["QA_wave"] = dict(
        best_axis_deg=float(best.angle), peak_corr=float(best["corr"]),
        lag_frames=int(best.lag), lag_seconds=float(best.lag * FINT),
        leading_side=leading_side(best.lag))
    scan.to_csv(plots / "axis_scan.csv", index=False)

    # ---- figure: angle scan + kymograph along best axis + quadrant series ----
    fig = plt.figure(figsize=(16, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(scan.angle, scan['corr'], '-o', ms=3)
    ax1.axvline(best.angle, color='r', ls='--', label=f'{best.angle:.0f}°')
    ax1.set_xlabel('projection axis angle (deg)'); ax1.set_ylabel('peak cross-corr between halves')
    ax1.set_title('QA: search for wave axis'); ax1.legend(); ax1.grid(alpha=.3)

    ax2 = fig.add_subplot(1, 3, 2)
    nb = 10; edges = np.linspace(p.min(), p.max(), nb + 1)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    kymo = np.zeros((nb, T))
    for i in range(nb):
        m = (p >= edges[i]) & (p < edges[i + 1])
        kymo[i] = ndimage.gaussian_filter1d(np.bincount(fr[m], minlength=T).astype(float), 1.0)
    im = ax2.imshow(kymo, aspect='auto', origin='lower', cmap='magma',
                    extent=[0, T, 0, nb])
    ax2.set_xlabel('frame'); ax2.set_ylabel(f'position along {best.angle:.0f}° axis (bin)')
    ax2.set_title('Spindle detections along the selected axis'); plt.colorbar(im, ax=ax2, label='# spindles')

    ax3 = fig.add_subplot(1, 3, 3)
    for name, m in [("low projection", p < med), ("high projection", p >= med)]:
        ax3.plot(range(T), half_series(fr, m), label=name, lw=1.8)
    ax3.set_xlabel("frame")
    ax3.set_ylabel("detrended spindle count")
    title = "Zero lag" if not best.lag else f"{leading_side(best.lag)} side leads by {abs(best.lag):.0f} frames"
    ax3.set_title(title)
    ax3.legend()
    ax3.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f'{plots}/qA_wave.png', dpi=110); plt.close()

# ============================================================ Q-B: Hertwig
def acute_angles(spindle, cell):
    """Unsigned angle between undirected axes, in degrees."""
    delta = np.abs(spindle - cell) % np.pi
    return np.degrees(np.minimum(delta, np.pi - delta))


def hertwig_analysis(sp, cells, rep, plots, ecc_min=0.5):
    axes = cells[["frame", "label", "eccentricity", "cell_orientation"]]
    matched = sp.loc[sp.cell_label > 0].merge(
        axes, left_on=["frame", "cell_label"], right_on=["frame", "label"],
        how="left", validate="many_to_one")
    if matched.cell_orientation.isna().any():
        raise ValueError("Assigned spindle without a matching cell orientation")
    elongated = matched.loc[matched.eccentricity >= ecc_min]
    diffs = acute_angles(elongated.orient.to_numpy(), elongated.cell_orientation.to_numpy())
    # Under random orientation the acute angle is uniform on [0,90], mean=45.
    t_stat, p_vs45 = stats.ttest_1samp(diffs, 45)
    # V-test (Rayleigh with predicted direction 0) on doubled angles (axial data)
    ang2 = np.radians(diffs) * 2
    R = np.sqrt(np.mean(np.cos(ang2))**2 + np.mean(np.sin(ang2))**2)
    V = R * np.cos(np.angle(np.mean(np.exp(1j * ang2))))    # toward 0
    n = len(diffs); u = V * np.sqrt(2 * n); p_v = stats.norm.sf(u)
    rep['QB_hertwig'] = dict(n=int(n), ecc_min=ecc_min, mean_angle_deg=float(diffs.mean()),
        median_angle_deg=float(np.median(diffs)), frac_within_30deg=float((diffs < 30).mean()),
        expected_random_mean=45.0, p_vs_random_ttest=float(p_vs45),
        Vtest_p_toward_alignment=float(p_v))

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1)
    ax.hist(diffs, bins=18, range=(0, 90), color='steelblue', alpha=.85, density=True)
    ax.axhline(1 / 90, color='k', ls='--', label='uniform (random)')
    ax.axvline(diffs.mean(), color='r', lw=2, label=f'mean={diffs.mean():.1f}°')
    ax.set_xlabel('angle between spindle & cell long axis (deg)'); ax.set_ylabel('density')
    ax.set_title(f'QB Hertwig (n={n}, p={p_vs45:.1e})'); ax.legend()
    # polar
    axp = fig.add_subplot(1, 2, 2, projection='polar')
    th = np.radians(diffs)
    axp.hist(th, bins=18, range=(0, np.pi / 2), color='teal', alpha=.8)
    axp.set_thetamin(0); axp.set_thetamax(90)
    axp.set_title('QB: angle distribution (0°=aligned)')
    plt.tight_layout(); plt.savefig(f'{plots}/qB_hertwig.png', dpi=110); plt.close()

# ============================================================ main
def run(tables, plots):
    sp = pd.read_csv(tables / "spindle_detections.csv.gz")
    cells = pd.read_csv(tables / "cell_features.csv.gz")
    rep = {}
    wave_analysis(sp, rep, plots)
    hertwig_analysis(sp, cells, rep, plots)
    (plots / "spatial.json").write_text(json.dumps(rep, indent=2) + "\n")
