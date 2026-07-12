#!/usr/bin/env python
# coding: utf-8

#import package
import math
import numpy as np
from scipy.stats import binned_statistic_2d

def get_ellipse(e_x, e_y, a, b, e_angle):                        
    """ A function to draw a ellipse. 
    e_angle is from the x-axis counter-clockwise, in degree."""
    angles_circle = np.arange(0, 2 * np.pi, 0.01)
    x = []
    y = []
    for angles in angles_circle:
        or_x = a * math.cos(angles)
        or_y = b * math.sin(angles)
        length_or = np.sqrt(or_x * or_x + or_y * or_y)
        or_theta = math.atan2(or_y, or_x)
        new_theta = or_theta + (e_angle)/180.*math.pi
        new_x = e_x + length_or * math.cos(new_theta)
        new_y = e_y + length_or * math.sin(new_theta)
        x.append(new_x)
        y.append(new_y)
    return x, y

def get_dedist(image, xc, yc, pa, incl):
    """Calculate deprojected distance of each pixel to the center of the galaxy.
    image: 2D array, the image of the galaxy
    xc, yc: float, the center of the galaxy in pixel coordinates
    pa: float, position angle of the galaxy in degrees
    incl: float, inclination of the galaxy in degrees
    Return: 2D array, the deprojected distance in unit of pixel"""
    Pi = math.pi
    dedist = np.full(image.shape,np.nan)
    pa = np.deg2rad(pa)
    incl = np.deg2rad(incl)

    # Rotate the center coordinates
    xcrot = xc * math.cos(pa) + yc * math.sin(pa)
    ycrot = -xc * math.sin(pa) + yc * math.cos(pa)

    # Deproject the center coordinates
    xc = xcrot
    yc = ycrot/math.cos(incl)

    # Calculate the deprojected distance for each pixel
    for i in range(0,image.shape[0]):
        for j in range(0,image.shape[1]):
            xrot = j * math.cos(pa) + i * math.sin(pa)
            yrot = -j * math.sin(pa) + i * math.cos(pa)
            xdpj = xrot
            ydpj = yrot/math.cos(incl)
            dedist[i][j] = np.sqrt(np.square(xdpj-xc) + np.square(ydpj-yc))
    return dedist


def cal_phi_map(im, xc, yc, pa, incl):
    """
    Calculate the azimuth (phi) map for the image.
    im: 2D numpy array of the image data
    xc: x-coordinate of the center
    yc: y-coordinate of the center
    pa: position angle in degrees
    incl: inclination in degrees
    Return: 2D numpy array of azimuth in degrees
    """
    Pi = math.pi

    # Convert pa and incl from degrees to radians and prepare trigonometric values
    pa = np.deg2rad(pa)
    incl = np.deg2rad(incl)
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)
    cos_incl = np.cos(incl)

    # Rotate and deproject the center coordinates
    xcrot = xc * cos_pa + yc * sin_pa
    ycrot = (-xc * sin_pa + yc * cos_pa) / cos_incl

    # Compute azimuth
    y, x = np.indices(im.shape)
    x_rot = x * cos_pa + y * sin_pa
    y_rot = (-x * sin_pa + y * cos_pa) / cos_incl
    phi = np.degrees(np.arctan2(y_rot - ycrot, x_rot - xcrot))
    phi = np.mod(phi, 360.0)

    return phi


def img2phase(img, dedist, phi, num_r_bins=60+1, phi_bin_width = 4):
    """ Convert the 2D image to a phase diagram (azimuth vs. radius). 
    img: 2D numpy array of the image data
    dedist: 2D numpy array of deprojected distances
    phi: 2D numpy array of azimuthal angles in degrees
    num_r_bins: int, number of radial bins (default: 61)
    phi_bin_width: int, width of azimuthal bins in degrees (default: 4)
    Return: 2D numpy array of the phase diagram, radial bin edges, and azimuth bin edges
    """
    # Radial bins
    r_min = np.nanmin(dedist[dedist > 0])
    r_max = np.nanmax(dedist)

    r_bins = np.geomspace(r_min, r_max, num_r_bins)
    phi_bins = np.arange(0, 360 + phi_bin_width, phi_bin_width)

    # Flatten arrays
    phase_dig = np.full((len(r_bins)-1, len(phi_bins)-1), np.nan)

    # Flatten arrays for easier indexing
    dedist_flat = dedist.flatten()
    phi_flat = phi.flatten()
    values = img.flatten()

    # Keep only valid (non-NaN) values
    valid_mask = np.isfinite(dedist_flat) & np.isfinite(phi_flat) & np.isfinite(values)

    # Bin and calculate mean for each (r, phi) bin
    phase_dig, _, _ = binned_statistic_2d(
                dedist_flat[valid_mask], 
                phi_flat[valid_mask], 
                values[valid_mask], 
                statistic='mean', bins=[r_bins, phi_bins])

    return phase_dig, r_bins, phi_bins
