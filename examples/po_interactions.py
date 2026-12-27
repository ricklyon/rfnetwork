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

tx_ant = rfn.pos.TXAntenna(
    ldarray.load(dir_ / "data/vivaldi_antenna_patt.npy"), 
    position = (0, 0, 0),
    power = 1e3
)


rx_ant = rfn.pos.RXAntenna(
    ldarray.load(dir_ / "data/vivaldi_antenna_patt.npy"), 
    position = (0, 0, 0),
)

frequency = tx_ant.frequency[0]
lam0 = rfn.const.c0 / frequency
# xyz location of sphere in meters

radius = 0.2
rot = Rotation.from_euler("z", -45, degrees=True)

obj1 = rfn.pos.Scatterer(
    pv.Sphere(radius=radius * 3, phi_resolution=100, theta_resolution=100),
    spherical=True,
    small = False,
    max_edge_len=lam0 / 5,
    rotation=None,
    position = (0, 50, 100),
    use_as_source=True,
    name='obj1'
)

plate_w, plate_len = 0.6, 0.7
plate = pv.Rectangle((
    (-plate_w / 2, 0, -plate_len/2),
    (-plate_w / 2, 0, plate_len/2),
    (plate_w / 2, 0, plate_len/2)
))

rot = Rotation.from_euler("x", -45, degrees=True)
# plate.points = np.einsum("ij,...j->...i", rot.as_matrix(), plate.points)

# plate.plot()

# obj = plate
# max_edge_len=lam0 / 4
# position = (0, 0, 250)
# rotation=rot
# use_as_source=True
# name="obj2"

obj2 = rfn.pos.Scatterer(
    plate,
    max_edge_len=lam0 / 5,
    position = (0, 0, 100),
    rotation=rot, 
    use_as_source=True,
    name="obj2"
)

objects = (obj1, obj2)
scene = rfn.pos.Scene(rx_antenna=rx_ant, tx_antenna=tx_ant, objects=objects, frequency=frequency)
self = scene
n_interactions = 2
time = 0




scene.illuminate(time=0, n_interactions=2)
model = scene.receive()
model.plot("td_ns", yfmt="db20", marker=".", ymin=-200)


scene.render(interaction=2, scalars="Js")

sphere = scene.objects["obj1"]

# Create arrows representing the cell normals
normal_arrows = sphere.glyph(
    orient="Normals",
    scale=False,
    factor=radius * 0.2
)

plotter = pv.Plotter()
plotter.add_mesh(sphere, color="lightblue", opacity=0.4)
plotter.add_mesh(normal_arrows, color="red")
plotter.add_axes()

# plotter.show()


# todo:
# use dot product to mask fasces that are behind other objects
# 


