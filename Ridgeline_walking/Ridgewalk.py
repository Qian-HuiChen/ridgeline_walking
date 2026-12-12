"""Ridge-walking on a phase diagram.

An "ant" is dropped on a bright pixel of the phase diagram (axis 0 = radius,
axis 1 = azimuth) and walks column by column, at each step jumping to the first
significant local peak inside a small radial window around its current radius.
Because azimuth is periodic, the ant wraps around from 360 deg to 0 deg.
"""
import numpy as np
from scipy import ndimage, signal
from scipy.interpolate import UnivariateSpline
import warnings

from .Image2Phase import phase_index

__all__ = ["trace_ridge", "path_to_mask", "find_arms", "fill_arm_gap"]


def _find_first_peak(strip, prominences):
    """Index of the first peak in strip, trying each prominence threshold in turn.
    Returns ``None`` if no threshold yields a peak.
    """
    for prominence in prominences:
        peaks, _ = signal.find_peaks(strip, prominence=prominence)
        if peaks.size:
            return int(peaks[0])
    return None


def _walk(phase2d, start, direction, half_width, prominences, max_steps):
    """Walk from start_point towards increasing (+1) or decreasing (-1) azimuth.

    Returns the list of (row, col) pixels visited, excluding start_point.
    The walk ends when the search window would leave the radial range.
    """
    n_r, n_phi = phase2d.shape
    row, col = start
    path = []
    for _ in range(max_steps):
        col = (col + direction) % n_phi
        if row - half_width < 0 or row + half_width > n_r:
            break
        strip = phase2d[row - half_width : row + half_width, col]
        peak = _find_first_peak(strip, prominences)
        if peak is not None:
            row = row - half_width + peak
            path.append((row, col))
    return path


def _brightest_in_middle(phase2d, half_width):
    """Return the coordinates of the brightest pixel in the rows around the middle radius."""
    mid = phase2d.shape[0] // 2
    lo = max(mid - half_width, 0)
    band = np.nan_to_num(phase2d[lo : mid + half_width], nan=-np.inf)
    r, c = np.unravel_index(np.argmax(band), band.shape)
    return lo + int(r), int(c)


def trace_ridge(phase2d, search_half_width, prominence, start=None, max_turns=1.5):
    """Trace one ridge through a phase diagram.

    Parameters
    ----------
    phase2d : 2D array
        Phase diagram, radius (y) vs azimuth (x). Empty bins should be 0 (or NaN, which is treated as 0).
    search_half_width : int
        Half of the radial window searched at each step.
    prominence : float or sequence of float
        Minimum peak prominence. 
    start : (row, col), optional
        Where to drop the ant (row = radial index, col = azimuth index). Defaults to the
        brightest pixel in the rows around the middle radius.
    max_turns : float
        Maximum number of azimuthal turns walked in each direction.

    Returns
    -------
    path : (N, 2) int array
        ``(row, col)`` pixels ordered along the ridge, in increasing azimuth.
    """
    phase2d = np.nan_to_num(np.asarray(phase2d, dtype=float), nan=0.0)
    prominences = np.atleast_1d(prominence)
    if start is None:
        start = _brightest_in_middle(phase2d, search_half_width)
    start = (int(start[0]), int(start[1]))
    if not (0 <= start[0] < phase2d.shape[0] and 0 <= start[1] < phase2d.shape[1]):
        raise ValueError(f"start {start} is outside the phase diagram of shape {phase2d.shape}.")
    max_steps = int(max_turns * phase2d.shape[1])

    forward = _walk(phase2d, start, +1, search_half_width, prominences, max_steps)
    backward = _walk(phase2d, start, -1, search_half_width, prominences, max_steps)
    return np.array(backward[::-1] + [start] + forward, dtype=int)


def path_to_mask(path, shape):
    """Convert a (N, 2) array of (row, col) pixels into a boolean mask."""
    mask = np.zeros(shape, dtype=bool)
    mask[path[:, 0], path[:, 1]] = True
    return mask


def _dilate(mask, half_size):
    """Dilate a phase-space mask by ``(d_row, d_col)`` pixels, wrapping in azimuth."""
    d_row, d_col = half_size
    padded = np.pad(mask, ((0, 0), (d_col, d_col)), mode="wrap")
    structure = np.ones((2 * d_row + 1, 2 * d_col + 1), dtype=bool)
    out = ndimage.binary_dilation(padded, structure=structure)
    return out[:, d_col : out.shape[1] - d_col]


def find_arms(
    phase2d,
    r_bins,
    phi_bins,
    n_arms=2,
    search_half_width=3,
    prominence=None,
    smooth_sigma=1.0,
    r_min=0.0,
    start=None,
    exclusion=(2, 2),
    min_separation=(4, 4),
    max_turns=1.5,
):
    """Find the ``n_arms`` brightest spiral arms in a phase diagram.

    The phase diagram is smoothed, the brightest ridge is traced, its
    neighbourhood is masked out, and the procedure repeats for the next arm.

    Parameters
    ----------
    phase2d : 2D array
        Phase diagram array from :func:`Image2Phase.img2phase`.
    r_bins, phi_bins : 1D arrays
        Bin edges returned by :func:`Image2Phase.img2phase`.
    n_arms : int
        Number of arms to find. Default 2.
    search_half_width : int
        Half-height (rows) of the radial search window, default 3 units.
    prominence : float or (float, float), optional
        Peak-prominence thresholds (see :func:`trace_ridge`). By default these are
        half the 10th and 5th percentiles of the positive phase values.
    smooth_sigma : float
        Gaussian smoothing (bins) applied before tracing. Default 1.0.
    r_min : float
        Ignore deprojected radii below this value, in pixels (e.g. to skip the bulge).
    start : sequence of (radius, azimuth) or None, optional
        Starting point of each arm as ``(radius in pixels, azimuth in degrees)``.
        Entries may be ``None``, and the sequence may be <= ``n_arms``; arms
        without a given start use the brightest pixel around the middle radius.
    exclusion : (int, int)
        ``(rows, cols)`` around each found arm that are blanked before searching for the next.
    min_separation : (int, int)
        Pixels of a new arm within this ``(rows, cols)`` distance of earlier arms are dropped.
    max_turns : float
        See :func:`trace_ridge`.

    Returns
    -------
    arms : list of boolean 2D arrays
        One mask per arm, each the same shape as ``phase2d``.
    """
    phase2d = np.asarray(phase2d, dtype=float)
    r_min_index = phase_index(r_min, 0.0, r_bins, phi_bins)[0]
    work = phase2d[r_min_index:]

    if prominence is None:
        positive = work[work > 0]
        prominence = (np.percentile(positive, 10) / 2.0, np.percentile(positive, 5) / 2.0)

    smoothed = ndimage.gaussian_filter(
        np.where(work > 0, work, 0.0), sigma=smooth_sigma, mode=("nearest", "wrap")
    )

    found = np.zeros(work.shape, dtype=bool)
    arms = []
    starts = list(start) if start is not None else []
    for i in range(n_arms):
        arm_start = starts[i] if i < len(starts) else None
        if arm_start is not None:
            row, col = phase_index(arm_start[0], arm_start[1], r_bins, phi_bins)
            if row < r_min_index:
                raise ValueError(f"start {starts[i]} lies inside r_min={r_min} pixels.")
            arm_start = (row - r_min_index, col)
        path = trace_ridge(smoothed, search_half_width, prominence, start=arm_start, max_turns=max_turns)
        arm = path_to_mask(path, work.shape)
        arm &= ~_dilate(found, min_separation)
        found |= arm
        smoothed[_dilate(arm, exclusion)] = 0.0

        full = np.zeros(phase2d.shape, dtype=bool)
        full[r_min_index:] = arm
        arms.append(full)
    return arms


def fill_arm_gap(arm_mask, r_bins, phi_bins, phi_range=None, smoothing=2.0):
    """Fill a gap in an arm by fitting a spline ``r(phi)`` to its pixels, given that some spiral arms are segmented.

    The spline is fitted to the arm pixels inside ``phi_range = (phi_min, phi_max)``
    (degrees) and evaluated in every azimuth column of that range.

    Returns a new mask; ``arm_mask`` is not modified.
    """
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    phi_centers = 0.5 * (phi_bins[:-1] + phi_bins[1:])
    if phi_range is None:
        phi_range = (0, 360)
    phi_min, phi_max = phi_range

    rows, cols = np.nonzero(arm_mask)
    in_range = (phi_centers[cols] >= phi_min) & (phi_centers[cols] <= phi_max)
    if in_range.sum() < 4:
        warnings.warn(
            f"Need at least 4 arm pixels in phi range {phi_range}, found {in_range.sum()}."
        )
        return arm_mask.copy()


    phi_fit = phi_centers[cols[in_range]]
    r_fit = r_centers[rows[in_range]]
    order = np.argsort(phi_fit, kind="stable")
    spline = UnivariateSpline(phi_fit[order], r_fit[order], s=smoothing)

    target_cols = np.nonzero((phi_centers >= phi_min) & (phi_centers <= phi_max))[0]
    r_target = spline(phi_centers[target_cols])
    target_rows = np.abs(r_centers[None, :] - r_target[:, None]).argmin(axis=1)

    filled = arm_mask.copy()
    filled[target_rows, target_cols] = True
    return filled
