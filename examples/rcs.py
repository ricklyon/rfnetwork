"""
Conducting Sphere RCS
=====================

Compute the monostatic RCS of a conducting sphere.
"""

# sphinx_gallery_thumbnail_number = 3

import pyvista as pv
import vtk
from np_struct import ldarray
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
import rfnetwork as rfn
from rfnetwork import antennas

from pathlib import Path

dir_ = Path(__file__).parent

# set matplotlib style
plt.style.use(rfn.DEFAULT_STYLE)
pv.set_jupyter_backend("trame")

# %%
# User defined Parameters [meters]
# ------------------------


# radius of sphere in meters
radius_list = np.array([0.02, 0.08, 0.18, 1])

tx_ant = rfn.pos.TXAntenna(
    ldarray.load(dir_ / "data/vivaldi_antenna_patt.npy"), 
    position = (0, 0, 0),
    power = 1
)


rx_ant = rfn.pos.RXAntenna(
    ldarray.load(dir_ / "data/vivaldi_antenna_patt.npy"), 
    position = (0, 0, 0),
)

frequency = tx_ant.frequency[0]
lam0 = rfn.const.c0 / frequency
# xyz location of sphere in meters
sphere_loc = (0, 0, 200)

rcs = np.zeros((len(radius_list), 3, 3))
rE = [None] * len(radius_list)

theta = np.arange(-180, 181, 1)
phi = 0

radius = radius_list[0]


for i, radius in enumerate(radius_list):

    obj = rfn.pos.Scatterer(
        pv.Sphere(radius=radius),
        spherical=True,
        small = False,
        max_edge_len=lam0 / 5,
        position = sphere_loc
    )

    scene = rfn.pos.Scene(rx_antenna=rx_ant, tx_antenna=tx_ant, objects=[obj], frequency=frequency)

    # %%
    #  Build Models
    # ------------

    rcs[i] = scene.rcs(obj, pol_basis="rectangular").squeeze()

    rE[i] = obj.get_scattering_rE(theta=theta, phi=phi)


# %%
# Plot Scattering Pattern
# -----------------------
fig, ax = plt.subplots(subplot_kw=dict(projection="polar"))
for rE_i in rE:
    rE_i.plot("theta", xfmt=np.deg2rad, yfmt="db20", polarization="phipol", ymin=-100, ymax=-20)

plt.show()

# %%
# Compare with Analytical Values
# ------------------------------

r_lam = np.logspace(-2, 1, 241)
ref_rcs = np.array([rfn.utils.sphere_mie_monostatic(r * lam0, frequency) for r in r_lam])

fig, ax = plt.subplots()
ax.plot(2 * np.pi * r_lam, ref_rcs / (np.pi * (r_lam * lam0)**2), alpha=0.3, color="k")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(f"$2\pi r / \lambda$")
ax.set_ylabel("RCS / $\pi r^2$")

ax.plot([2 * np.pi * radius_list / lam0], [rcs[:, 1, 1] / (np.pi * (radius_list)**2)], marker=".")
