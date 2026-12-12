"""Optional matplotlib helpers for inspecting results."""
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import cmasher as cmr

from .Image2Phase import phase_index

__all__ = ["plot_phase_diagram", "plot_image_with_mask"]



def plot_phase_diagram(phase, r_bins, phi_bins, r_min=0.0, arms=None, ax=None, percentiles=(10, 98), **imshow_kw):
    """Show a phase diagram (log radius vs. azimuth), optionally overlaying arm masks.

    Only radii of at least ``r_min`` (pixels) are shown.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    r_min_index = phase_index(r_min, 0.0, r_bins, phi_bins)[0]
    phase = phase[r_min_index:]
    extent = [phi_bins[0], phi_bins[-1], np.log(r_bins[r_min_index]), np.log(r_bins[-1])]

    vmin, vmax = np.nanpercentile(phase, percentiles)
    imshow_kw.setdefault("norm", mcolors.PowerNorm(gamma=0.5, vmin=vmin, vmax=vmax))
    imshow_kw.setdefault("cmap", cmr.bubblegum)
    ax.imshow(phase, origin="lower", aspect="auto", extent=extent, **imshow_kw)

    if arms is not None:
        overlay = np.where(np.any(arms, axis=0), 1.0, np.nan)[r_min_index:]
        ax.imshow(overlay, origin="lower", aspect="auto", extent=extent, cmap="winter", vmin=-1, vmax=1.)

    ax.set_xlabel(r"Azimuth $\Phi$ (deg)")
    ax.set_ylabel(r"log$_e$(Radius / pix)")
    return ax


def plot_image_with_mask(image, mask=None, ax=None, **imshow_kw):
    """Show an image, optionally overlaying a boolean arm mask."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    vmin, vmax = np.nanpercentile(image, (1, 99.5))
    imshow_kw.setdefault("cmap", "gray")
    imshow_kw.setdefault("norm", mcolors.PowerNorm(gamma=0.5, vmin=max(vmin, 0), vmax=vmax))
    ax.imshow(image, origin="lower", **imshow_kw)
    if mask is not None:
        ax.imshow(np.where(mask, 1.0, np.nan), origin="lower", cmap="winter_r", vmin=0, vmax=1)
    return ax
