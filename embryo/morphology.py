"""
Part 2 — open-ended quantitative analysis
==========================================
Tests quantitative relationships between division events (spindle presence /
spindle onset) and cell features extracted in Part 1.

Q1  Do dividing cells have a larger area than non-dividing cells (before div)?
Q2  Is division frequency correlated with local cell density?
Q3  Does cell shape (circularity) change prior to spindle formation?

Confound control: cells shrink and crowd over the movie (nuclei double each
cycle) and tubulin photobleaches -> all cross-sectional comparisons use the
WITHIN-FRAME z-score so we never compare an early frame against a late one.

Outputs -> results/analysis/
  q1_area.png  q2_density.png  q3_circularity_dynamics.png
  part2_stats.csv  (effect sizes + p-values)  +  console report
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


def zwithin(df, col):
    """within-frame z-score of a column (removes per-frame global drift)."""
    return df.groupby('frame')[col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))

def load(tables):
    f = pd.read_csv(tables / "cell_features.csv.gz").sort_values(['track_id', 'frame'])
    for c in ['area', 'circularity', 'eccentricity', 'local_density', 'n_neighbors_60px']:
        f['z_' + c] = zwithin(f, c)
    return f

def q1_area(f, rep, plots):
    """Cross-sectional + pre-division area comparison (within-frame z)."""
    pos = f[f.has_spindle]; neg = f[~f.has_spindle]
    u, p = stats.mannwhitneyu(pos.z_area.dropna(), neg.z_area.dropna(), alternative='two-sided')
    d = (pos.z_area.mean() - neg.z_area.mean())  # already in SD units
    rep['Q1_snapshot'] = dict(n_pos=int(len(pos)), n_neg=int(len(neg)),
        median_z_pos=float(pos.z_area.median()), median_z_neg=float(neg.z_area.median()),
        effect_SD=float(d), p=float(p))

    # pre-division: last observed area before onset relative to its frame mean
    f = f.sort_values(['track_id', 'frame'])
    pre_z = []
    for tid, g in f.groupby('track_id'):
        g = g.sort_values('frame'); hs = g.has_spindle.values
        for i in range(1, len(g)):
            if hs[i] and not hs[i - 1]:
                pre_z.append(g.iloc[i - 1].z_area)
    pre_z = np.array([v for v in pre_z if np.isfinite(v)])
    t, p2 = stats.ttest_1samp(pre_z, 0)
    rep['Q1_predivision'] = dict(n_events=int(len(pre_z)), mean_z=float(pre_z.mean()),
                                 p_vs0=float(p2))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].boxplot([neg.z_area.dropna(), pos.z_area.dropna()], tick_labels=['non-spindle', 'spindle+'],
                  showfliers=False)
    ax[0].axhline(0, color='gray', ls='--', lw=.8)
    ax[0].set_ylabel('area (within-frame z-score)')
    ax[0].set_title(f'Q1 snapshot: spindle+ vs non\nΔ={d:+.2f} SD, p={p:.1e}')
    ax[1].hist(pre_z, bins=30, color='teal', alpha=.8)
    ax[1].axvline(0, color='k', ls='--'); ax[1].axvline(pre_z.mean(), color='r', lw=2,
                  label=f'mean={pre_z.mean():+.2f} SD')
    ax[1].set_xlabel('area z-score, observation before spindle onset')
    ax[1].set_title(f'Q1 pre-division (n={len(pre_z)})\np={p2:.1e}'); ax[1].legend()
    plt.tight_layout(); plt.savefig(f'{plots}/q1_area.png', dpi=110); plt.close()

# ---------------------------------------------------------------------------
def q2_density(f, rep, plots):
    """Division frequency vs local density. (a) density of spindle+ vs non.
    (b) per-frame: correlate a cell's neighbour count with P(will divide soon)."""
    pos = f[f.has_spindle]; neg = f[~f.has_spindle]
    u, p = stats.mannwhitneyu(pos.z_local_density.dropna(), neg.z_local_density.dropna(),
                              alternative='two-sided')
    d = pos.z_local_density.mean() - neg.z_local_density.mean()
    rep['Q2_density_of_dividing'] = dict(median_z_pos=float(pos.z_local_density.median()),
        median_z_neg=float(neg.z_local_density.median()), effect_SD=float(d), p=float(p))

    # binned: division rate (fraction spindle+) vs neighbour-count bin (raw, pooled)
    bins = [-1, 8, 11, 14, 17, 40, np.inf]
    f = f.copy(); f['nbin'] = pd.cut(f.n_neighbors_60px, bins)
    rate = f.groupby('nbin', observed=False).agg(div_rate=('has_spindle', 'mean'), n=('has_spindle', 'size'))
    rho, prho = stats.spearmanr(f.n_neighbors_60px, f.has_spindle.astype(int))
    rep['Q2_spearman_neighbors_vs_spindle'] = dict(rho=float(rho), p=float(prho))

    # --- disentangle from Q1: a big cell trivially has fewer neighbours in a
    #     fixed radius. Logistic regression spindle ~ z_area + z_density tells us
    #     whether density adds info BEYOND cell size. ---
    from sklearn.linear_model import LogisticRegression
    sub = f.dropna(subset=['z_area', 'z_local_density'])
    X = sub[['z_area', 'z_local_density']].values
    y = sub.has_spindle.astype(int).values
    lr = LogisticRegression().fit(X, y)
    rep['Q2_logit_controlling_area'] = dict(
        coef_z_area=float(lr.coef_[0][0]), coef_z_density=float(lr.coef_[0][1]),
        note='log-odds coefficients per within-frame SD')

    # --- regional (size-independent) density: 4x4 tiles per frame ---
    tiles = []
    for fr, g in f.groupby('frame'):
        ybin = np.clip((g.y // 128).astype(int), 0, 3)
        xbin = np.clip((g.x // 128).astype(int), 0, 3)
        g2 = g.assign(tile=ybin * 4 + xbin)
        for tl, gg in g2.groupby('tile'):
            if len(gg) >= 4:
                tiles.append(dict(cell_density=len(gg),                # cells per tile
                                  spindle_rate=gg.has_spindle.mean()))
    td = pd.DataFrame(tiles)
    rho_t, p_t = stats.spearmanr(td.cell_density, td.spindle_rate)
    rep['Q2_regional_density_vs_divrate'] = dict(n_tiles=int(len(td)),
        spearman_rho=float(rho_t), p=float(p_t),
        note='tile cell count vs fraction spindle-positive')

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].boxplot([neg.z_local_density.dropna(), pos.z_local_density.dropna()],
                  tick_labels=['non-spindle', 'spindle+'], showfliers=False)
    ax[0].axhline(0, color='gray', ls='--', lw=.8); ax[0].set_ylabel('local density (z)')
    ax[0].set_title(f'Q2: local density of spindle+ vs non\nΔ={d:+.2f} SD, p={p:.1e}')
    ax[1].bar(range(len(rate)), rate.div_rate.values, color='salmon')
    ax[1].set_xticks(range(len(rate))); ax[1].set_xticklabels([str(b) for b in rate.index], rotation=30, fontsize=8)
    ax[1].set_ylabel('fraction of cells with spindle'); ax[1].set_xlabel('# neighbours (60px)')
    ax[1].set_title(f'Q2: spindle rate vs density\nSpearman ρ={rho:+.3f}, p={prho:.1e}')
    plt.tight_layout(); plt.savefig(f'{plots}/q2_density.png', dpi=110); plt.close()

# ---------------------------------------------------------------------------
def q3_circularity(f, rep, plots, win=3):
    """Align circularity / area / eccentricity to spindle onset (t=0)."""
    f = f.sort_values(['track_id', 'frame'])
    feats = ['z_circularity', 'z_area', 'z_eccentricity']
    aligned = {k: {dt: [] for dt in range(-win, win + 1)} for k in feats}
    paired = []   # per-event dict of {feat_dt: value} for paired tests
    n_ev = 0
    for tid, g in f.groupby('track_id'):
        g = g.sort_values('frame').reset_index(drop=True); hs = g.has_spindle.values
        for i in range(1, len(g)):
            if hs[i] and not hs[i - 1] and i >= 2:
                n_ev += 1
                ev = {}
                for dt in range(-win, win + 1):
                    j = i + dt
                    if 0 <= j < len(g):
                        for k in feats:
                            aligned[k][dt].append(g.iloc[j][k])
                            ev[f'{k}_{dt}'] = g.iloc[j][k]
                paired.append(ev)
    pdf = pd.DataFrame(paired)
    # PAIRED tests (same division event) -> proper power
    def paired_t(a, b):
        s = pdf[[a, b]].dropna()
        t, p = stats.ttest_rel(s[a], s[b])
        return float(s[a].mean()), float(s[b].mean()), float(p), int(len(s))
    cb_m2, cb_0, p_cbefore, n1 = paired_t('z_circularity_-2', 'z_circularity_0')   # shape change before?
    ab_m2, ab_0, p_agrow, n3  = paired_t('z_area_-2', 'z_area_0')                   # growth before?
    # mitotic rounding: pre-window mean (t-2..t0) vs post-window mean (t+1..t+3)
    pre_cols  = ['z_circularity_-2', 'z_circularity_-1', 'z_circularity_0']
    post_cols = ['z_circularity_1', 'z_circularity_2', 'z_circularity_3']
    rr = pdf.assign(pre=pdf[pre_cols].mean(axis=1), post=pdf[post_cols].mean(axis=1)).dropna(subset=['pre', 'post'])
    t_r, p_round = stats.ttest_rel(rr['pre'], rr['post'])
    rep['Q3_circularity'] = dict(n_events=int(n_ev),
        circ_before_t_m2=cb_m2, circ_t0=cb_0, p_shape_change_BEFORE_onset=p_cbefore, n_paired_before=n1,
        circ_pre_window=float(rr['pre'].mean()), circ_post_window=float(rr['post'].mean()),
        p_mitotic_rounding_pre_vs_post=float(p_round), n_paired_rounding=int(len(rr)),
        area_t_m2=ab_m2, area_t0=ab_0, p_growth_before_onset=p_agrow)

    fig, ax = plt.subplots(1, len(feats), figsize=(5 * len(feats), 4.5))
    dts = list(range(-win, win + 1))
    for a, k in zip(ax, feats):
        means = [np.nanmean(aligned[k][dt]) for dt in dts]
        sems  = [np.nanstd(aligned[k][dt]) / np.sqrt(max(len(aligned[k][dt]), 1)) for dt in dts]
        a.errorbar(dts, means, yerr=sems, marker='o', capsize=3)
        a.axvline(0, color='r', ls='--', label='spindle onset'); a.axhline(0, color='gray', lw=.6)
        a.set_xlabel('observations relative to spindle onset'); a.set_ylabel(k + ' (within-frame z)')
        a.set_title(k.replace('z_', '')); a.legend(fontsize=8)
    fig.suptitle(f'Q3 — feature dynamics aligned to spindle onset (n={n_ev} events)')
    plt.tight_layout(); plt.savefig(f'{plots}/q3_circularity_dynamics.png', dpi=110); plt.close()

# ---------------------------------------------------------------------------
def run(tables, plots):
    f = load(tables)
    rep = {}
    q1_area(f, rep, plots)
    q2_density(f, rep, plots)
    q3_circularity(f, rep, plots)
    with open(f'{plots}/part2_report.json', 'w') as fh:
        json.dump(rep, fh, indent=2)
    # flat stats table
    rows = []
    for q, d in rep.items():
        for k, v in d.items():
            rows.append(dict(analysis=q, metric=k, value=v))
    pd.DataFrame(rows).to_csv(f'{plots}/part2_stats.csv', index=False)
