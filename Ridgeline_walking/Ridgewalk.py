#!/usr/bin/env python
# coding: utf-8

#import package
import os,math
import numpy as np
from scipy import signal
import warnings

def _find_peak(strip, promin1, promin2):
    """A helper function to find the peak in a strip (1xN array) with two levels of prominence."""
    try:
        peak, _ = signal.find_peaks(strip, prominence=promin1)
        1/len(peak)  # Check if any peaks were found
        return peak[0]
    except:
        peak, _ = signal.find_peaks(strip, prominence=promin2)
        return peak[0] if len(peak) > 0 else None
    
def _walk(marker, phase2d, known_peak, search_cols,
          search_half_width, promin1, promin2):
    """
    Walk in one direction through the phase2d following the brightest local peak.
    phase2d: 2D array, azimuth vs. radius
    """
    for col in search_cols:
        r0 = known_peak[0]

        # Stop searching once the search window leave the image boundary
        if r0-search_half_width < 0 or r0+search_half_width >= phase2d.shape[0]:
            break

        strip = phase2d[r0-search_half_width:r0+search_half_width, col]
        peak = _find_peak(strip, promin1, promin2)

        if peak:
            known_peak = (peak + r0 - search_half_width, col)
            marker[known_peak] = np.nanmax(marker) + 1
        
        else:
            warnings.warn(f"No peak found at column {col} within the radius range: {r0-search_half_width}:{r0+search_half_width}.")
    
    return known_peak, marker
    

def mark_ridgewalk_in_phase(phase2d, search_half_width, promin1=100, promin2=10):
    """Trace all spiral arms in the phase2d image using a ridge-walking algorithm."""
    marker = np.full(phase2d.shape, np.nan)
    height, width = phase2d.shape
    mid = height // 2

    # Find the initial peak in the middle column
    ini_strip = phase2d[mid-search_half_width:mid+search_half_width, width//2]
    first_peak = (_find_peak(ini_strip, promin1, promin2), width//2)
    marker[first_peak] = 1

    # TODO: Add a check to stop when radius exceeds the image boundary
    # Walk towards increasing azimuth till 360 degrees
    known_peak, marker = _walk(marker, phase2d, first_peak, range(width//2 + 1, width),
                       search_half_width, promin1, promin2)
    
    # Wrap around to 0deg azimuth and continue walking
    known_peak, marker = _walk(marker, phase2d, known_peak, range(width),
          search_half_width, promin1, promin2)
    
    return marker