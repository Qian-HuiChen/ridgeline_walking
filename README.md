This is an automatic algorithm to find pixels on spiral arms, developed on Auriga simulation.
Please refer to [**How Mergers and Flybys Shape Azimuthal Age Patterns in Spiral Galaxies (Chen et al. 2025)**](https://doi.org/10.1093/mnras/stag013) for more details.

An example image (young star mass map of Auriga Halo~23 L3 at z = 0) is given in `smassmap_63.fits`, and walked through in `example.ipynb`.

## Install

You can clone this repository to your local and then run the following commands to install:

```bash
git clone https://github.com/Qian-HuiChen/ridgeline_walking.git
cd ridgeline_walking
pip install .
```

To install optional dependencies for plotting and graphic interface, please call:

```bash
pip install ".[plot]"
pip install ".[gui]"
```

## Launch the graphical interface

To launch the application:

```bash
cd ridgeline_walking
streamlit run app.py
```

A browser tab opens where you can upload a FITS image, enter the parameters (centre, position angle, inclination, bin sizes, `r_min`, starting points, ...), and view the arm mask on the image and in the phase diagram. The mask can be downloaded as a FITS file.

## Quick start (python)

```python
from Ridgeline_walking import find_spiral_arms

# image: 2D array indexed image[y, x]; centre in pixels; pa/incl in degrees
result = find_spiral_arms(image, center=(xc, yc), pa=pa, incl=incl, n_arms=2)
result.image_mask   # boolean spiral-arm mask, same shape as image
result.phase        # phase diagram (log radius vs. azimuth)
result.arms         # per-arm masks in the phase diagram
```

If your image is already a residual (disc model subtracted), pass `detrend=None`.
Otherwise this program subtracts the azimuthal average at each radius and detects the spiral arms on the residual.

## Step by step

The pipeline is built from three small modules that can be used on their own:

| Module | Purpose |
| --- | --- |
| `Image2Phase` | `deproject`, `subtract_radial_mean`, `sersic_2d`, `img2phase`, and helpers (`crop_image`, `brightest_pixel`, `inclination_from_axis_ratio`) |
| `Ridgewalk` | `find_arms`, `trace_ridge`, `fill_arm_gap` |
| `Phase2Image` | `phase_mask_to_image`, `clean_arm_mask`, `embed_in_full_image` |

Optional plotting helpers are in `Ridgeline_walking.Plotting`.

Conventions: images are `image[y, x]`; `pa` is measured counter-clockwise from the +x axis; phase diagrams have radius on axis 0 and azimuth on axis 1.

Please see the example.ipynb for more detailed instructions. 

For any feedback or questions, please contact the author (Qianhui Chen).

## Citation

If you use this software in your research, please cite:

[**How Mergers and Flybys Shape Azimuthal Age Patterns in Spiral Galaxies (Chen et al. 2025)**](https://doi.org/10.1093/mnras/stag013)