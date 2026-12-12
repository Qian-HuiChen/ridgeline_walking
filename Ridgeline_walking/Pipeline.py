"""End-to-end pipeline: image in, spiral-arm mask out."""
from dataclasses import dataclass

import numpy as np
import warnings

from . import Image2Phase, Phase2Image, Ridgewalk

__all__ = ["SpiralArmResult", "find_spiral_arms"]


@dataclass
class SpiralArmResult:
    """Output of :func:`find_spiral_arms`."""

    phase: np.ndarray          # phase diagram, (radius, azimuth)
    r_bins: np.ndarray         # radial bin edges (pixels)
    phi_bins: np.ndarray       # azimuthal bin edges (degrees)
    arms: list                 # one boolean phase-diagram mask per arm
    image_mask: np.ndarray     # boolean arm mask on the image plane
    residual: np.ndarray       # image after removing the axisymmetric component
    radius: np.ndarray         # deprojected radius map (pixels)
    phi: np.ndarray            # azimuth map (degrees)


def find_spiral_arms(
    image,
    center,
    pa=0.0,
    incl=0.0,
    n_arms=2,
    detrend="radial_mean",
    num_r_bins=61,
    phi_bin_width=4,
    r_bin_width=None,
    r_min=0.0,
    start=None,
    search_half_width=3,
    prominence=None,
    smooth_sigma=1.0,
    closing_size=3,
    arm_width=1.0,
    fill_arm_gap=False,
):
    """Locate spiral-arm pixels in a galaxy image.

    Parameters
    ----------
    image : 2D array
        Galaxy image, indexed ``image[y, x]``.
    center : (xc, yc)
        Galaxy centre in pixels.
    pa, incl : float
        Position angle (deg, counter-clockwise from +x) and inclination (deg).
    n_arms : int
        Number of arms to trace.
    detrend : {"radial_mean",  None}
        ``"radial_mean"`` subtracts the azimuthal average at each radius. Use
        ``None`` if ``image`` is already a residual (e.g. after subtracting a Sersic model).
    num_r_bins, phi_bin_width, r_bin_width :
        Phase-diagram binning, see :func:`Image2Phase.img2phase`. ``r_bin_width`` (pixels,
        width of the outermost bin) overrides ``num_r_bins``.
    r_min :
        Ignore deprojected radii below this value, in pixels (e.g. to skip the bulge).
    start :
        Optional list of ``(radius in pixels, azimuth in degrees)`` starting points, one per arm
        (``None`` entries use the default), see :func:`Ridgewalk.find_arms`.
    search_half_width, prominence, smooth_sigma :
        Ridge-walking settings, see :func:`Ridgewalk.find_arms`.
    closing_size, arm_width :
        Image-plane mask clean-up, see :func:`Phase2Image.clean_arm_mask`.
    fill_arm_gap: bool
        If ``True``, fill gaps in the arms by fitting a spline to the arm pixels. Default is disabled.

    Returns
    -------
    SpiralArmResult
    """
    image = np.asarray(image, dtype=float)
    radius, phi = Image2Phase.deproject(image.shape, center, pa, incl)

    if detrend == "radial_mean":
        residual = Image2Phase.subtract_radial_mean(image, radius)
    else:
        warnings.warn(f"I currently only support detrend='radial_mean', got {detrend}. Assuming no detrending.")
        residual = image.copy()

    phase, r_bins, phi_bins = Image2Phase.img2phase(
        residual, radius, phi, num_r_bins=num_r_bins, phi_bin_width=phi_bin_width,
        r_bin_width=r_bin_width,
    )
    arms = Ridgewalk.find_arms(
        phase,
        r_bins,
        phi_bins,
        n_arms=n_arms,
        search_half_width=search_half_width,
        prominence=prominence,
        smooth_sigma=smooth_sigma,
        r_min=r_min,
        start=start,
    )

    if fill_arm_gap:
        for i in range(len(arms)):
            arms[i] = Ridgewalk.fill_arm_gap(arms[i], r_bins, phi_bins)

    raw_mask = Phase2Image.phase_mask_to_image(np.any(arms, axis=0), radius, phi, r_bins, phi_bins)
    image_mask = Phase2Image.clean_arm_mask(raw_mask, closing_size, arm_width)

    return SpiralArmResult(phase, r_bins, phi_bins, arms, image_mask, residual, radius, phi)
