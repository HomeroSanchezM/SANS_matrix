#!/usr/bin/env python3
"""
Figures UMAP pour exposition labo (6HWM, MBP, ...).
Lit la projection umap_2d (cache) + colonnes de couleur du HDF5 compact.
Pour chaque coloriage : versions CLEAN (sans titre/legende/axes) et LABEL
(titre + colorbar + axes), chacune sur fond BLANC et sur fond NOIR.
Normalisation fitness : log10 + clip percentiles 1-99 (voir note colormaps).

Usage :
  python make_6hwm_expo.py [--h5 FICHIER.h5] [--out DOSSIER] [--prefix NOM]
"""
import os
import argparse
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description="Figures UMAP exposition (clean/label x blanc/noir).")
ap.add_argument("--h5", default="/home/homero/Documents/Phd/Projects/SANS_matrix/6HWM_18_aa_21_d2o_b-spline_18.h5",
                help="HDF5 compact avec umap_2d en cache + colonnes de couleur")
ap.add_argument("--out", default="/home/homero/Documents/Phd/Projects/SANS_matrix/plots/6HWM_expo",
                help="dossier de sortie des PNG")
ap.add_argument("--prefix", default="6HWM", help="prefixe des noms de fichiers et du titre")
a = ap.parse_args()
H5, OUT, PREFIX = a.h5, a.out, a.prefix
os.makedirs(OUT, exist_ok=True)

# ---------------- chargement ----------------
with h5py.File(H5, "r") as f:
    xy = np.asarray(f["umap_2d"], dtype=np.float64)
    fit0 = np.asarray(f["fitness_gamma_0"], dtype=np.float64)
    fit1 = np.asarray(f["fitness_gamma_1"], dtype=np.float64)
    d2o = np.asarray(f["d2o_pct"], dtype=np.float64)
    deut = np.asarray(f["deuterium_pct"], dtype=np.float64)

n = xy.shape[0]
print(f"points: {n}")

# ---------------- coloriages ----------------
def log_fit(fit, tag):
    lf = np.log10(np.maximum(fit, np.finfo(float).tiny))
    p1, p99 = np.percentile(lf, [1, 99])
    print(f"  {tag}: log10 range [{lf.min():.2f},{lf.max():.2f}]  clip [{p1:.2f},{p99:.2f}]")
    return lf, p1, p99, f"log10(fitness), gamma = {tag.split('_')[-1]}"

scales = []
scales.append(("logfit_gamma1", *log_fit(fit1, "gamma_1"), "inferno"))
scales.append(("logfit_gamma0", *log_fit(fit0, "gamma_0"), "inferno"))
scales.append(("d2o", d2o, 0.0, 100.0, "% D2O", "viridis"))
scales.append(("deut", deut, 0.0, 100.0, "% D deutere (total)", "plasma"))

F, A = 9.0, 7.2  # inches
DPI = 300


def draw(ax, vals, vmin, vmax, cmap, dark):
    order = np.argsort(vals)
    s = 0.18 if dark else 0.16
    ax.scatter(xy[order, 0], xy[order, 1], c=vals[order], s=s, alpha=0.42,
               cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0, edgecolors="none",
               rasterized=True)


def render(tag, vals, vmin, vmax, clabel, cmap, dark=False, axes=True):
    bg = "#0c0c11" if dark else "#ffffff"
    fg = "#ededed" if dark else "#222222"      # texte principal
    muted = "#9a9a9a" if dark else "#505050"   # ticks / spines
    fig = plt.figure(figsize=(F, A))
    fig.patch.set_facecolor(bg)
    ax = fig.add_subplot(111) if axes else fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(bg)
    draw(ax, vals, vmin, vmax, cmap, dark)
    if not axes:
        ax.set_axis_off()
    else:
        ax.set_xlabel("UMAP 1", color=fg)
        ax.set_ylabel("UMAP 2", color=fg)
        ax.tick_params(colors=muted)
        for s in ax.spines.values():
            s.set_color(muted)
        ax.set_title(f"{PREFIX} · UMAP · {clabel}", fontsize=15, pad=12, color=fg)
        cbar = plt.colorbar(
            plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(vmin, vmax)),
            ax=ax, orientation="horizontal", fraction=0.045, pad=0.15)
        cbar.set_label(clabel, fontsize=12, color=fg)
        cbar.ax.tick_params(colors=muted, labelsize=9)
    style = ("dark_" if dark else "") + ("label" if axes else "clean")
    fname = f"{PREFIX}_UMAP_{tag}_{cmap}_{style}.png"
    out = os.path.join(OUT, fname)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor=bg)
    plt.close(fig)
    print("  ->", out)


print("\n-- rendu --")
for tag, vals, vmin, vmax, clabel, cmap in scales:
    for dark in (False, True):
        render(tag, vals, vmin, vmax, clabel, cmap, dark=dark, axes=True)
        render(tag, vals, vmin, vmax, clabel, cmap, dark=dark, axes=False)
print("\nOK")