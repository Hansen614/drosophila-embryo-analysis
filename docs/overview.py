"""Rebuild the README figure from the bundled measurements with python -m docs.overview."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

from embryo import FRAME_INTERVAL_S, SHAPE
from embryo.spatial import half_series, xcorr

DOCS = Path(__file__).resolve().parent
NAVY, INK, MUTED = "#0B1929", "#F5F8FC", "#AEBFD2"
TEAL, GOLD = "#51E4CC", "#FFB972"


def main():
    sp = pd.read_csv(DOCS.parent / "example/spindle_detections.csv.gz")
    xy = sp[["x", "y"]].to_numpy()
    frames = sp.frame.to_numpy()
    # Use the same median split and axis search as the quantitative analysis.
    scans = []
    for angle in range(0, 180, 5):
        theta = np.deg2rad(angle)
        projection = xy[:, 0] * np.cos(theta) + xy[:, 1] * np.sin(theta)
        low = projection < np.median(projection)
        signals = (half_series(frames, low), half_series(frames, ~low))
        lag, corr = xcorr(*signals)
        scans.append((corr, lag, angle, low, signals, np.median(projection)))
    corr, lag, angle, low, signals, median = max(scans, key=lambda row: row[0])
    theta = np.deg2rad(angle)

    fig = plt.figure(figsize=(12, 4.55), facecolor=NAVY)
    fig.text(.035, .888, "Spindle positions", weight="bold", size=17, color=INK)
    fig.text(.405, .888, "Spindle counts over time", weight="bold", size=17, color=INK)
    fig.text(.035, .818, f"{len(sp):,} detections across {SHAPE[0]} frames", size=11.5, color=MUTED)
    fig.text(.405, .818, f"Detrended counts by region  ·  {angle}° projection", size=11.5, color=MUTED)

    field = fig.add_axes([.035, .072, .308, .69], facecolor="#071321")
    field.set(xlim=(0, SHAPE[3]), ylim=(SHAPE[2], 0), aspect="equal", xticks=[], yticks=[])
    for edge in field.spines.values():
        edge.set_color("#385069")
    # Each stroke uses the fitted major axis. Image y increases downward.
    delta = np.column_stack((np.sin(sp.orient), np.cos(sp.orient))) * sp.major.to_numpy()[:, None] / 2
    segments = np.stack((xy - delta, xy + delta), axis=1)
    for mask, color in [(low, TEAL), (~low, GOLD)]:
        field.add_collection(LineCollection(segments[mask], colors=color, linewidths=1.12,
                                            alpha=.81, capstyle="round"))
    x = np.array([0, SHAPE[3]])
    field.plot(x, (median - x * np.cos(theta)) / np.sin(theta), color=INK, lw=1.2, ls=(0, (4, 4)))

    ax = fig.add_axes([.41, .251, .55, .416], facecolor=NAVY)
    for signal, label, color in zip(signals, ["Upper left", "Lower right"], [TEAL, GOLD]):
        ax.plot(np.arange(len(signal)), signal, label=label, color=color, lw=2.15)
    ax.set(xlim=(0, SHAPE[0] - 1), ylim=(-3.8, 4.45), yticks=[-2, 0, 2, 4])
    ax.set_xticks([0, 10, 20, 30, 40, 50, 55])
    ax.tick_params(colors=MUTED, length=0, labelsize=10.5, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#34465A", lw=.7)
    ax.axhline(0, color="#718398", lw=.8, zorder=1)
    ax.legend(loc="lower left", bbox_to_anchor=(-.008, 1.026), ncol=2, frameon=False,
              fontsize=11.5, labelcolor=INK, borderaxespad=0, handlelength=1.8)
    fig.text(.96, .118, "Frame", ha="right", color=MUTED, size=10.5)
    lead = "Upper left" if lag < 0 else "Lower right"
    result = f"{lead} leads by {abs(lag)} frames ({abs(lag) * FRAME_INTERVAL_S:.1f} s)" if lag else "Zero lag"
    fig.text(.405, .066, result, color=INK, weight="bold", size=13)
    fig.text(.875, .066, f"r = {corr:.3f}", color=MUTED, size=12, ha="right")
    fig.savefig(DOCS / "figures" / "overview.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
