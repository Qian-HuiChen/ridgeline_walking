"""Browser GUI for Ridgeline_walking.

Run from the repository root with::

    streamlit run app.py

Upload a FITS image in the sidebar, set the parameters, and press "Find spiral arms".
"""
import io

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from astropy.io import fits

from Ridgeline_walking import Image2Phase, find_spiral_arms
from Ridgeline_walking.Plotting import plot_image_with_mask, plot_phase_diagram

st.set_page_config(page_title="Ridgeline walking", layout="wide")
st.markdown(
    """
    <style>
    button[data-baseweb="tab"] p { font-size: 1.5rem; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Spiral-arm finder (ridge walking)")


@st.cache_data(show_spinner=False)
def load_images(data: bytes):
    """Return ``{label: 2D float array}`` for every 2D image HDU in a FITS file."""
    images = {}
    with fits.open(io.BytesIO(data)) as hdul:
        for i, hdu in enumerate(hdul):
            values = getattr(hdu, "data", None)
            if values is not None and values.ndim == 2:
                label = f"HDU {i} ({hdu.name}, {values.shape[1]} x {values.shape[0]} pix)"
                images[label] = np.array(values, dtype=float)
    return images


def mask_to_fits_bytes(mask):
    buffer = io.BytesIO()
    fits.PrimaryHDU(mask.astype(np.uint8)).writeto(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------- sidebar: input
with st.sidebar:
    st.header("1. Image")
    uploaded = st.file_uploader("FITS file", type=["fits", "fit", "fts", "gz"])

if uploaded is None:
    st.info("Upload a FITS image in the sidebar to get started "
            "(e.g. `smassmap_63.fits` from this repository).")
    st.stop()

try:
    images = load_images(uploaded.getvalue())
except Exception as err:
    st.error(f"Could not read this file as FITS: {err}")
    st.stop()
if not images:
    st.error("No 2D image found in this FITS file.")
    st.stop()

with st.sidebar:
    hdu_label = st.selectbox("Image extension", list(images), disabled=len(images) == 1)
    n_arms = st.number_input("Number of arms", min_value=1, max_value=8, value=2, step=1)

img = images[hdu_label]
ny, nx = img.shape
source_key = (uploaded.name, uploaded.size, hdu_label)

# ------------------------------------------------------------ sidebar: parameters
with st.sidebar.form("parameters"):
    st.header("2. Parameters")

    st.subheader("Galaxy geometry")
    centre_mode = st.radio("Centre", ["Brightest pixel", "Manual"], horizontal=True)
    bright_x, bright_y = Image2Phase.brightest_pixel(img)
    xc = st.number_input("Centre x (pix)", 0.0, float(nx - 1), float(bright_x), step=1.0)
    yc = st.number_input("Centre y (pix)", 0.0, float(ny - 1), float(bright_y), step=1.0)
    pa = st.number_input("Position angle (deg, counter-clockwise from +x)", value=0.0, step=1.0)
    incl = st.number_input("Inclination (deg, 0 = face-on)", 0.0, 89.0, 0.0, step=1.0)

    st.subheader("Phase diagram")
    detrend_label = st.selectbox(
        "Remove smooth disc", ["Subtract radial mean", "None (image is already a residual)"]
    )
    r_bin_width = st.number_input(
        "Radial bin width (pix, outermost bin; inner bins are finer)", 0.5, 50.0, 2.0, step=0.5
    )
    phi_bin_width = st.number_input("Azimuthal bin width (deg)", 0.5, 30.0, 2.0, step=0.5)

    st.subheader("Ridge walking")
    r_min = st.number_input("Minimum radius, r_min (pix; excludes the bulge)", 0.0, float(max(nx, ny)), 20.0, step=1.0)
    search_half_width = st.number_input("Radial search half-width (bins)", 1, 20, 3, step=1)
    smooth_sigma = st.number_input("Smoothing sigma (bins)", 0.0, 10.0, 1.0, step=0.5)
    fill_gap = st.checkbox("Fill gaps in arm segments with a spline", value=False)

    st.markdown("**Starting points** (leave unticked to start from the brightest pixel)")
    default_r = float(round(0.25 * min(nx, ny)))
    default_starts = [(100.0, 270.0), (110.0, 0.0)]    # (r_pix, azimuth_deg) for arms 1, 2, ...
    starts = []
    for i in range(int(n_arms)):
        r0, phi0 = default_starts[i] if i < len(default_starts) else (default_r, 90.0 * i)
        use = st.checkbox(f"Arm {i + 1}: set starting point", value=i < len(default_starts),
                          key=f"use_start_{i}")
        c1, c2 = st.columns(2)
        r_pix = c1.number_input("r (pix)", 1.0, float(max(nx, ny)), r0, key=f"start_r_{i}")
        phi_deg = c2.number_input("azimuth (deg)", 0.0, 360.0, phi0, key=f"start_phi_{i}")
        starts.append((r_pix, phi_deg) if use else None)

    st.subheader("Mask clean-up")
    closing_size = st.number_input("Closing size (pix)", 1, 15, 3, step=1)
    arm_width = st.number_input("Arm half-width (pix)", 0.0, 10.0, 1.0, step=0.5)

    run = st.form_submit_button("Find spiral arms", type="primary", use_container_width=True)

# ------------------------------------------------------------------------ run
if run:
    center = (xc, yc) if centre_mode == "Manual" else (bright_x, bright_y)
    with st.spinner("Tracing spiral arms..."):
        try:
            result = find_spiral_arms(
                img,
                center,
                pa=pa,
                incl=incl,
                n_arms=int(n_arms),
                detrend="radial_mean" if detrend_label.startswith("Subtract") else None,
                r_bin_width=float(r_bin_width),
                phi_bin_width=float(phi_bin_width),
                r_min=float(r_min),
                start=starts,
                search_half_width=int(search_half_width),
                smooth_sigma=float(smooth_sigma),
                closing_size=int(closing_size),
                arm_width=float(arm_width),
                fill_arm_gap=fill_gap,
            )
        except Exception as err:
            st.session_state.pop("output", None)
            st.error(f"Arm finding failed: {err}")
        else:
            st.session_state["output"] = dict(
                key=source_key, result=result, starts=starts, r_min=float(r_min), center=center
            )

# ---------------------------------------------------------------------- output
output = st.session_state.get("output")
if output is None or output["key"] != source_key:
    st.subheader("Uploaded image")
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_image_with_mask(img, ax=ax)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)
    st.caption("Set the parameters in the sidebar, then press **Find spiral arms**.")
else:
    result = output["result"]
    tab_image, tab_phase = st.tabs(["Arms on image", "Phase diagram"])

    with tab_image:
        fig, ax = plt.subplots(figsize=(7, 7))
        plot_image_with_mask(img, result.image_mask, ax=ax)
        ax.plot(*output["center"], "r+", markersize=12)
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)
        st.caption(f"{int(result.image_mask.sum())} arm pixels. The red cross marks the galaxy centre.")
        st.download_button(
            "Download mask (FITS)",
            mask_to_fits_bytes(result.image_mask),
            file_name=f"{uploaded.name.split('.')[0]}_spiral_mask.fits",
            mime="application/fits",
        )

    with tab_phase:
        fig, ax = plt.subplots(figsize=(12, 5))
        plot_phase_diagram(result.phase, result.r_bins, result.phi_bins, 
                           output["r_min"],
                           arms=result.arms, ax=ax)
        for i, point in enumerate(output["starts"], start=1):
            if point is None:
                continue
            r_pix, phi_deg = point
            ax.scatter(phi_deg, np.log(r_pix), marker="*", s=250, color="white",
                       edgecolor="black", zorder=3)
            ax.annotate(str(i), (phi_deg, np.log(r_pix)), xytext=(8, 8),
                        textcoords="offset points", color="white", fontweight="bold")
        st.pyplot(fig)
        plt.close(fig)
