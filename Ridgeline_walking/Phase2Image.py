"""Phase diagram -> image.

Map ridges found in the phase diagram back onto the image plane.
"""
import numpy as np
from scipy import ndimage

__all__ = ["phase_mask_to_image", "clean_arm_mask", "embed_in_full_image"]


def phase_mask_to_image(mask, radius, phi, r_bins, phi_bins):
    """Paint a phase-diagram mask onto the image plane.

    Parameters
    ----------
    mask : 2D bool array, shape ``(len(r_bins) - 1, len(phi_bins) - 1)``
        Selected phase-diagram bins (e.g. the union of the arms from
        :func:`Ridgewalk.find_arms`).
    radius, phi : 2D arrays
        Deprojected radius and azimuth maps (:func:`Image2Phase.deproject`).
    r_bins, phi_bins : 1D arrays
        Bin edges returned by :func:`Image2Phase.img2phase`.

    Returns
    -------
    2D bool array
        True where the pixel falls in a selected bin.
    """
    r_idx = np.searchsorted(r_bins, radius, side="right") - 1
    phi_idx = np.searchsorted(phi_bins, phi, side="right") - 1
    inside = (r_idx >= 0) & (r_idx < mask.shape[0]) & (phi_idx >= 0) & (phi_idx < mask.shape[1])

    out = np.zeros(radius.shape, dtype=bool)
    out[inside] = mask[r_idx[inside], phi_idx[inside]]
    return out


def clean_arm_mask(mask, closing_size=3, width=1.0):
    """Close small gaps in an image-plane arm mask and set its width.

    Parameters
    ----------
    mask : 2D bool array
        Raw mask from :func:`phase_mask_to_image`.
    closing_size : int
        Side of the square structuring element for morphological closing.
    width : float
        Pixels within this distance of the closed mask are included. ``0`` keeps
        the closed mask as is.
    """
    closed = ndimage.binary_closing(mask, structure=np.ones((closing_size, closing_size)))
    if width <= 0:
        return closed
    return ndimage.distance_transform_edt(~closed) <= width


def embed_in_full_image(mask, full_shape, origin):
    """Paste a cropped mask back into an array of the original image's shape.

    ``origin = (x0, y0)`` is the crop corner returned by :func:`Image2Phase.crop_image`.
    """
    x0, y0 = origin
    ny, nx = mask.shape
    full = np.zeros(full_shape, dtype=mask.dtype)
    full[y0 : y0 + ny, x0 : x0 + nx] = mask
    return full
