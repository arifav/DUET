"""Plots used in the paper-style figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as tck  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

PALETTE = ["mediumturquoise", "mediumvioletred", "darkolivegreen", "darkorange", "navy", "teal"]


def style_axes(ax, labelsize=12):
    """Inward ticks on all sides with minor ticks."""
    for side in ax.spines:
        ax.spines[side].set_linewidth(1.0)
        ax.spines[side].set_color("k")
    ax.tick_params(direction="in", which="both", labelsize=labelsize, width=0.5)
    ax.yaxis.set_ticks_position("both")
    ax.xaxis.set_ticks_position("both")
    ax.xaxis.set_minor_locator(tck.AutoMinorLocator())
    ax.yaxis.set_minor_locator(tck.AutoMinorLocator())
    return ax


def _yerr(summary):
    return np.vstack([summary["err_lo"], summary["err_hi"]])


def plot_gp(sn, gp_curve, bao_z=None, label="", path=None):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    style_axes(ax)
    ax.errorbar(sn.z, sn.m, sn.sigma, ls="", marker=".", ms=2, lw=0.5, color="0.6", label=sn.name)
    ax.plot(gp_curve.z, gp_curve.mean, color="k", lw=1, label="GP mean")
    ax.fill_between(gp_curve.z, gp_curve.mean - gp_curve.sigma, gp_curve.mean + gp_curve.sigma,
                    color="C0", alpha=0.4, label=r"GP $1\sigma$")
    if bao_z is not None:
        for z in bao_z:
            ax.axvline(z, color="C3", lw=0.5, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("$z$", fontsize=13)
    ax.set_ylabel("$m(z)$", fontsize=13)
    ax.legend(loc=4, fontsize=9, frameon=False)
    ax.set_title(label, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_eta_boxes(z_lo, z_hi, summary, label="", color="mediumturquoise", path=None):
    """eta_i/eta_j shown as boxes spanning [z_j, z_i]."""
    fig, ax = plt.subplots(figsize=(6, 2.8))
    style_axes(ax, 11)
    y, yerr = summary["mode"], _yerr(summary)
    boxes = [Rectangle((x0, yy - e0), x1 - x0, e0 + e1)
             for x0, x1, yy, e0, e1 in zip(z_lo, z_hi, y, yerr[0], yerr[1])]
    ax.add_collection(PatchCollection(boxes, facecolor=color, alpha=0.4, edgecolor="k", lw=1.2))
    ax.errorbar(z_lo, y, fmt="none", ecolor="none")
    ax.axhline(1, ls="-.", lw=1.0, color="k")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(tck.NullLocator())
    ticks = np.unique(np.concatenate([z_lo, z_hi]))
    labelled, last = [], -np.inf
    for t in ticks:                       # skip labels that would overlap on the log axis
        if np.log10(t) - last > 0.1 or t == ticks[-1]:
            labelled.append(t)
            last = np.log10(t)
    ax.set_xticks(labelled)
    ax.set_xticklabels([f"{t:g}" for t in labelled], fontsize=9)
    ax.set_xlim(ticks.min() * 0.9, ticks.max() * 1.1)
    ax.set_ylim(min(0.5, np.min(y - yerr[0]) * 0.95), max(1.5, np.max(y + yerr[1]) * 1.05))
    ax.set_xlabel("$z$", fontsize=13)
    ax.set_ylabel(r"$\eta(z_i)/\eta(z_j)$", fontsize=13)
    ax.set_title(label, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_eta_pairs(z_lo, z_hi, summary, label="", color="mediumturquoise", path=None):
    fig, ax = plt.subplots(figsize=(max(5, 0.45 * len(z_lo) + 2), 3.6))
    style_axes(ax)
    x = np.arange(len(z_lo))
    ax.errorbar(x, summary["mode"], _yerr(summary), capsize=4, lw=1.8, fmt="o", ms=4, color=color)
    ax.axhline(1, ls="-.", lw=1.1, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels([f"({a:g},{b:g})" for a, b in zip(z_hi, z_lo)], rotation=60, fontsize=8)
    ax.set_ylabel(r"$\eta(z_i)/\eta(z_j)$", fontsize=13)
    ax.set_title(label, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_rd10M5(results, path=None, title=""):
    """Q(z) = r_d 10^{M/5} per BAO data set.  ``results`` = list of (name, z, summary, gls)."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    style_axes(ax)
    for k, (name, z, s, gls) in enumerate(results):
        c = PALETTE[k % len(PALETTE)]
        dz = 0.006 * k
        ax.errorbar(z + dz, s["mode"], _yerr(s), fmt="o", ms=3.5, elinewidth=1.5, color=c, label=name)
        if gls is not None:
            ax.fill_between([z.min(), z.max()], gls[0] - gls[1], gls[0] + gls[1], color=c, alpha=0.25)
    ax.set_xlabel("$z$", fontsize=14)
    ax.set_ylabel(r"$\bar r_d \times 10^{M/5}$", fontsize=14)
    ax.legend(loc=0, fontsize=9, frameon=False)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_tension(result, path=None):
    """Split-model posterior with the joint-model line a = b (getdist if available)."""
    na, nb = result.names
    split, joint = result.split.chain, result.joint.chain[:, 0]
    try:
        from getdist import MCSamples, plots as gdplt

        labels = [rf"\bar r_d 10^{{M/5}}|_{{\rm {na}}}", rf"\bar r_d 10^{{M/5}}|_{{\rm {nb}}}"]
        gd = MCSamples(samples=split, names=["a", "b"], labels=labels,
                       settings={"ignore_rows": 0}, label=f"{na} vs {nb}")
        g = gdplt.get_subplot_plotter(width_inch=5)
        g.settings.alpha_filled_add = 0.6
        g.settings.figure_legend_frame = False
        g.triangle_plot([gd], filled=True, contour_colors=["lightseagreen"], title_limit=1)
        ax = g.subplots[1, 0]
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.8, ls="--", label="joint: a = b")
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        if path:
            g.export(str(path), dpi=200)
        plt.close("all")
    except ImportError:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        style_axes(ax)
        ax.plot(split[:, 0], split[:, 1], ",", alpha=0.3, color="lightseagreen")
        lo, hi = np.percentile(split, [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        ax.set_xlabel(na)
        ax.set_ylabel(nb)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=200)
        plt.close(fig)


def plot_chi2(result, path=None):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    style_axes(ax)
    na, nb = result.names
    ax.hist(result.split.chi2.ravel(), bins=80, alpha=0.6, label=rf"$\chi^2$ split ({na}, {nb})")
    ax.hist(result.joint.chi2.ravel(), bins=80, alpha=0.5, label=rf"$\chi^2$ joint ({na}+{nb})")
    ax.axvline(result.joint.chi2.min(), color="red", ls="-.", lw=1.2, label=r"$\chi^2_{\rm min}$ joint")
    ax.set_xlabel(r"$\chi^2$")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)
