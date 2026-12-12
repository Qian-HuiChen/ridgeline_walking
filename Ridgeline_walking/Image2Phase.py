"""Image -> phase diagram.

Helpers that deproject a galaxy image into (radius, azimuth) maps, remove the
smooth axisymmetric component, and bin the residual into a phase diagram
(azimuth on the x axis, log-spaced radius on the y axis).

Conventions
-----------
* Images are 2D arrays indexed ``image[y, x]`` (FITS / matplotlib ``origin='lower'``).
* ``pa`` is the position angle in degrees, measured counter-clockwise from the +x axis.
* ``incl`` is the inclination in degrees (0 = face-on).
* Azimuth is in degrees in [0, 360).
"""
import numpy as np
from scipy.stats import binned_statistic_2d

__all__ = [
    "inclination_from_axis_ratio",
    "brightest_pixel",
    "crop_image",
    "deproject",
    "sersic_2d",
    "subtract_radial_mean",
    "img2phase",
    "phase_index",
]


def inclination_from_axis_ratio(q, q0=0.2):
    """Inclination (degrees) of a disc with observed axis ratio ``q``.

    ``q0`` is the intrinsic thickness (0.2 is typical for spiral galaxies).
    Axis ratios below ``q0`` are treated as edge-on (90 deg).
    """
    cos_i = np.sqrt(np.clip((q**2 - q0**2) / (1.0 - q0**2), 0.0, 1.0))
    return float(np.degrees(np.arccos(cos_i)))


def brightest_pixel(image):
    """Return ``(xc, yc)`` of the brightest pixel; handy as a galaxy centre guess."""
    yc, xc = np.unravel_index(np.nanargmax(image), image.shape)
    return int(xc), int(yc)


def crop_image(image, center, half_size):
    """Crop a square box of ``2 * half_size`` pixels around ``center = (xc, yc)``.

    The box is clipped to the image. Returns ``(cropped, (x0, y0))`` where
    ``(x0, y0)`` is the position of the crop's corner in the original image,
    which is what :func:`Phase2Image.embed_in_full_image` needs to undo the crop.
    """
    xc, yc = center
    ny, nx = image.shape
    x0 = max(int(np.floor(xc - half_size)), 0)
    x1 = min(int(np.ceil(xc + half_size)), nx)
    y0 = max(int(np.floor(yc - half_size)), 0)
    y1 = min(int(np.ceil(yc + half_size)), ny)
    return image[y0:y1, x0:x1], (x0, y0)


def deproject(shape, center, pa, incl):
    """Deprojected radius and azimuth of every pixel.

    Parameters
    ----------
    shape : (ny, nx)
        Shape of the image.
    center : (xc, yc)
        Galaxy centre in pixel coordinates.
    pa, incl : float
        Position angle and inclination in degrees.

    Returns
    -------
    radius : 2D array
        Deprojected distance to the centre, in pixels.
    phi : 2D array
        Azimuth in degrees, in [0, 360).
    """
    xc, yc = center
    pa = np.deg2rad(pa)
    cos_incl = np.cos(np.deg2rad(incl))

    y, x = np.indices(shape)
    dx = x - xc
    dy = y - yc
    # rotate onto the major axis, then stretch the minor axis to undo inclination
    x_dp = dx * np.cos(pa) + dy * np.sin(pa)
    y_dp = (-dx * np.sin(pa) + dy * np.cos(pa)) / cos_incl

    radius = np.hypot(x_dp, y_dp)
    phi = np.mod(np.degrees(np.arctan2(y_dp, x_dp)), 360.0)
    return radius, phi


def sersic_2d(shape, center, re, n, q, pa, Ie):
    """Sersic profile evaluated on an image grid.

    ``re`` is the effective radius in pixels, ``n`` the Sersic index, ``q`` the
    axis ratio, ``pa`` the position angle (degrees) and ``Ie`` the intensity at
    ``re``. Uses the ``b_n ~ 2n - 1/3`` approximation.
    """
    xc, yc = center
    theta = np.deg2rad(pa)
    y, x = np.indices(shape)
    x_rot = (x - xc) * np.cos(theta) + (y - yc) * np.sin(theta)
    y_rot = -(x - xc) * np.sin(theta) + (y - yc) * np.cos(theta)
    r_ell = np.sqrt(x_rot**2 + (y_rot / q) ** 2)
    bn = 2 * n - 1 / 3
    return Ie * np.exp(-bn * ((r_ell / re) ** (1 / n) - 1))


def subtract_radial_mean(image, radius, bin_width=1.0):
    """Subtract the azimuthally averaged profile, leaving the non-axisymmetric residual.

    ``radius`` is the deprojected radius map from :func:`deproject`.
    """
    edges = np.arange(0, np.nanmax(radius) + bin_width, bin_width)
    idx = np.digitize(radius, edges) - 1
    valid = np.isfinite(image) & np.isfinite(radius)

    n_bins = len(edges)
    counts = np.bincount(idx[valid], minlength=n_bins)
    sums = np.bincount(idx[valid], weights=image[valid], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums / counts

    out = np.full(image.shape, np.nan)
    out[valid] = image[valid] - means[idx[valid]]
    return out


def img2phase(image, radius, phi, num_r_bins=61, phi_bin_width=4, r_bin_width=None):
    """Bin an image into a phase diagram (radius vs. azimuth).

    Parameters
    ----------
    image : 2D array
        Image to bin (typically the residual after removing the smooth disc).
    radius, phi : 2D arrays
        Maps from :func:`deproject`.
    num_r_bins : int
        Number of radial bin *edges* (so ``num_r_bins - 1`` rows). Edges are log-spaced.
    phi_bin_width : float
        Azimuthal bin width in degrees.
    r_bin_width : float, optional
        Radial bin width in pixels. Because the bins are log-spaced their width grows
        with radius, so this is the width of the *outermost* bin (inner bins are finer).
        When given, it overrides ``num_r_bins``.

    Returns
    -------
    phase : 2D array, shape ``(num_r_bins - 1, n_phi)``
        Mean of ``image`` per bin; NaN for empty bins. Axis 0 is radius, axis 1 azimuth.
    r_bins, phi_bins : 1D arrays
        Bin edges.
    """
    r_bins = np.geomspace(np.nanmin(radius[radius > 0]), np.nanmax(radius), num_r_bins)
    phi_bins = np.arange(0, 360 + phi_bin_width, phi_bin_width)

    valid = np.isfinite(radius) & np.isfinite(phi) & np.isfinite(image)
    phase, _, _, _ = binned_statistic_2d(
        radius[valid], phi[valid], image[valid], statistic="mean", bins=[r_bins, phi_bins]
    )
    return phase, r_bins, phi_bins


def phase_index(radius, azimuth, r_bins, phi_bins):
    """Convert a physical ``(radius [pix], azimuth [deg])`` into a phase-diagram ``(row, col)``.

    Radial bins are log-spaced, so the row is looked up from ``r_bins`` rather than
    computed from a bin width. Values outside the diagram are clipped to the nearest bin.
    """
    row = int(np.searchsorted(r_bins, radius, side="right") - 1)
    col = int(np.searchsorted(phi_bins, azimuth % 360, side="right") - 1)
    n_r, n_phi = len(r_bins) - 1, len(phi_bins) - 1
    return min(max(row, 0), n_r - 1), min(max(col, 0), n_phi - 1)
