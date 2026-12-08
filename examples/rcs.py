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
radius_list = np.array([0.02, 0.08, 0.2])

tx_ant = rfn.pos.TXAntenna(
    ldarray.load(dir_ / "data/rhcp_patch.npy"), 
    pos = (0, 0, 0),
    pwr = 1
)


rx_ant = rfn.pos.RXAntenna(
    ldarray.load(dir_ / "data/rhcp_patch.npy"), 
    pos = (0, 0, 0),
)

frequency = tx_ant.frequency[0]
lam0 = rfn.const.c0 / frequency
# xyz location of sphere in meters
sphere_loc = (0, 0, 2)


scene = rfn.pos.Scene(rx_antenna=rx_ant, tx_antenna=tx_ant, frequency=frequency)

radius = 0.1

# %%
#  Build Models
# ------------
rcs = [0] * len(radius_list)
rE = [None] * len(radius_list)

theta = np.arange(-180, 181, 1)
phi = 0

for i, radius in enumerate(radius_list):
    # set theta/phi resolution of sphere object to around 1/5 of a wavelength
    # res = np.clip(int(2 * np.pi * radius / lam0 * 5), 60, 500)
    obj = pv.Sphere(radius=radius)

    obj = rfn.pos.Scatterer(
        pv.Sphere(radius=radius),
        spherical=True,
        small = False,
        max_edge_len=lam0 / 10,
        pos = sphere_loc
    )

    rcs[i] = scene.rcs(obj).sel(polarization="y")

    rE[i] = obj.get_scattering_rE(theta=theta, phi=phi)


    # # %%
    # #  Plot Scene
    # # ------------
    # plotter = pv.Plotter()
    # obj.cell_data["Js"] = np.linalg.norm(Js, axis=-1) 
    # obj.cell_data["Ms"] = np.linalg.norm(Ms, axis=-1) 

    # # add antenna rendering, scale to roughly 5x3in
    # antenna = pv.read(dir_ / "data/horn_antenna.stl")
    # antenna.points *= (rfn.conv.m_in(5) / np.max(antenna.points[:, 0]))
    # # move to desired location
    # antenna.points += src_pos

    # plotter.add_mesh(antenna, color="tan")
    # plotter.add_mesh(obj, cmap="jet", scalars="Ms")
    # plotter.add_axes()
    # plotter.show_bounds(bounds=(-0.5, 0.5, -0.5, 0.5, 0, 2), show_zlabels=False, show_xlabels=False, show_ylabels=False, xtitle=" ", ytitle=" ", ztitle=" ")
    # plotter.add_bounding_box()

    # cpos = pv.CameraPosition(position=(-1.9900, 1.0525, -2.1575), focal_point=(-0.1086, -0.0931, 0.7756), viewup=(0, 1, 0))
    # plotter.camera_position = cpos
    # plotter.show()

    # # get scattering pattern
    # theta = np.arange(-180, 182, 2)
    # phi = np.zeros_like(theta)

    # rE_local = rfn.antennas.get_scattering_rE(obj, Js, Ms, theta, phi, frequency)
    # rE_local = rE_local.rename(phitheta="theta")
    # rE_local.coords["theta"] = theta
    # rE[i] = rE_local

# %%
# Plot Scattering Pattern
# -----------------------
fig, ax = plt.subplots(subplot_kw=dict(projection="polar"))
for rE_i in rE:
    rE_i.plot("theta", xfmt=np.deg2rad, yfmt="db20", polarization="phipol")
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

ax.plot([2 * np.pi * radius_list / lam0], [rcs / (np.pi * (radius_list)**2)], marker=".")
