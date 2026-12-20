"""Four-panel figure: true colour, clay ratio, iron ratio, prospectivity."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _rgb(b):
    rgb = np.dstack([b["B04"], b["B03"], b["B02"]]).astype(float)
    lo, hi = np.nanpercentile(rgb, [2, 98])
    return np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1)


def _show(ax, img, title, cmap=None, mask=None, extent=None):
    if mask is not None:
        img = np.where(mask, img, np.nan)
        lo, hi = np.nanpercentile(img, [2, 98])
        im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, extent=extent)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    else:
        ax.imshow(img, extent=extent)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]), ax.set_yticks([])


def plot_map(bands, r, score, mask, transform, path, title=""):
    h, w = score.shape
    km = (0, w * transform.a / 1000, 0, h * abs(transform.e) / 1000)
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    _show(axes[0, 0], _rgb(bands), "True colour (B4 B3 B2)", extent=km)
    _show(axes[0, 1], r["clay"], "Clay / hydroxyl  B11/B12", "magma", mask, km)
    _show(axes[1, 0], r["ferric"], "Ferric iron  B4/B2", "inferno", mask, km)
    _show(axes[1, 1], score, "Prospectivity score (weighted robust z)", "viridis", mask, km)
    axes[1, 1].set_xticks(np.arange(0, km[1], 5)); axes[1, 1].set_xlabel("km")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
