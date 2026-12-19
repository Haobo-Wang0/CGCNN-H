"""Plot the independent SR and SR+LR models in the original APS layout."""


import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np


WIDTH_MM = 468 * 25.4 / 72.27
HEIGHT_MM = 92
ML_BLUE, DFT_RED = "#147AC0", "#DC2429"
ML_WIDTH = 0.72
RING_DIAMETER, RING_STROKE = 1.50, 0.32  # outer diameter and stroke in points


def draw_bands(ax, x, reference, model, window, stride, tag):
    low, high = window
    # Keep both endpoints when the line enters or exits the energy window.
    crossing = (model.min(axis=0) <= high) & (model.max(axis=0) >= low)
    y = model[:, crossing].T
    lines = np.stack((np.broadcast_to(x, y.shape), y), axis=-1)
    ax.add_collection(LineCollection(lines, colors=ML_BLUE, linewidths=ML_WIDTH,
                                     zorder=2, gid=f"{tag}-ML"))

    keep = (reference >= low) & (reference <= high)
    if stride > 1:
        k, band = np.ogrid[:len(x), :reference.shape[1]]
        keep &= k % stride == band % stride
    k, band = np.nonzero(keep)
    ax.scatter(x[k], reference[k, band], s=(RING_DIAMETER - RING_STROKE)**2,
               facecolors="none", edgecolors=DFT_RED, linewidths=RING_STROKE,
               zorder=3, gid=f"{tag}-DFT")


def build_figure(data):
    assert str(data["SR_weights"]) == "scalar_SR.pt" and str(data["SR_LR_weights"]) == "scalar_SR_LR.pt"
    zero = data["reference_vbm_eV"].item()
    reference, sr, sr_lr = (data[key] - zero for key in
                            ("wannier90_eV", "SR_eV", "SR_LR_eV"))
    distances = data["distance_inv_A"]
    assert distances.shape == (4, 121) and reference.shape == sr.shape == sr_lr.shape == (4, 121, 312)
    # Present each independent ray at equal width. Never connect different rays.
    segment_starts = np.arange(len(distances))[:, None] * 1.24
    x_paths = segment_starts + distances / distances[:, -1:]
    ticks = x_paths[:, [0, -1]].ravel()
    labels = [label for end in "ABCD" for label in ("Γ", end)]
    windows = ((0.90, 2.75), (-1.00, 0.25))
    levels = ((1.0, 1.5, 2.0, 2.5), (-1.0, -0.5, 0.0))
    tick_format = "{x:.1f}"
    stride, left_mm = 5, 14.9
    stem = "FigS6"
    title = "288-atom MAPbI3 at 20.0 ps | DFT-Wannier, independent SR and SR+LR"

    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    right = 1 - 3.2 / WIDTH_MM
    header_y = 1 - 4.25 / HEIGHT_MM
    grid = fig.add_gridspec(2, 2, left=left_mm / WIDTH_MM, right=right,
                            top=1 - 8.2 / HEIGHT_MM, bottom=7.1 / HEIGHT_MM,
                            height_ratios=[hi - lo for lo, hi in windows],
                            wspace=0.085, hspace=0.078)
    for column, (letter, name, model) in enumerate((("a", "SR", sr), ("b", "SR+LR", sr_lr))):
        upper, lower = (fig.add_subplot(grid[row, column]) for row in (0, 1))
        for ax, window, yticks, region in zip((upper, lower), windows, levels, ("conduction", "valence")):
            ax.set_gid(f"{letter}-{region}")
            ax.set_xlim(ticks[0], ticks[-1])
            ax.set_ylim(*window)
            ax.set_yticks(yticks)
            ax.yaxis.set_major_formatter(StrMethodFormatter(tick_format))
            ax.tick_params(axis="y", left=True, labelleft=column == 0, pad=4.8)
            for boundary in ticks[1:-1]:
                ax.axvline(boundary, color="#B9BFC2", linewidth=0.48,
                           linestyle=(0, (2.2, 2.4)), zorder=0)
            interior_ticks = [v for v in yticks if window[0] < v < window[1]]
            for cut, (x, ref, pred) in enumerate(zip(x_paths, reference, model)):
                ax.hlines(interior_ticks, x[0], x[-1], color="#E0E3E5",
                          linewidth=0.38, linestyles=(0, (2, 2.5)), zorder=0)
                draw_bands(ax, x, ref, pred, window, stride, f"{letter}-{region}-{cut + 1}")

        upper.set_xticks([])
        upper.spines["bottom"].set_visible(False)
        lower.spines["top"].set_visible(False)
        lower.set_xticks(ticks, labels)
        lower.tick_params(axis="x", pad=2.6)
        for ax, edge in ((upper, 0), (lower, 1)):
            ax.plot((0, 1), (edge, edge), transform=ax.transAxes, linestyle="none",
                    marker=[(-1, -0.55), (1, 0.55)], markersize=5.0, markeredgewidth=0.70,
                    color=mpl.rcParams["axes.edgecolor"], clip_on=False, zorder=5)

        left = upper.get_position().x0
        fig.text(left, header_y, letter, ha="left", va="center", fontsize=10, weight="bold")
        fig.text(left + 4.5 / WIDTH_MM, header_y, name, ha="left", va="center", fontsize=10)

    fig.text(2.75 / WIDTH_MM, 0.50, r"$E-E_{\mathrm{VBM}}$ (eV)",
             rotation=90, ha="center", va="center", fontsize=10)
    key = [
        Line2D([], [], linestyle="none", marker="o", markersize=2.8, markeredgewidth=0.55,
               markeredgecolor=DFT_RED, markerfacecolor="none", label="DFT"),
        Line2D([], [], color=ML_BLUE, lw=ML_WIDTH, label="ML"),
    ]
    # Use the whitespace between the two energy windows of panel a.
    upper_box, lower_box = (fig.axes[i].get_position() for i in (0, 1))
    anchor = ((upper_box.x0 + upper_box.x1) / 2, (upper_box.y0 + lower_box.y1) / 2)
    location = "center"
    fig.legend(handles=key, loc=location, bbox_to_anchor=anchor, ncols=2,
               borderpad=0, borderaxespad=0, handlelength=1.35, columnspacing=0.9,
               handletextpad=0.35)
    return fig, stem, title
