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

frequency = tx_ant.frequency[0]
lam0 = rfn.const.c0 / frequency

rx_patt = ldarray.load(dir_ / "data/vivaldi_antenna_patt.npy")

pos = ldarray([(lam0 / 2, 0, 0), (0, 0, 0), (-lam0/2, 0, 0)], coords=dict(ele=(0, 1, 2), axis=("x", "y", "z")))

rx_ant = rfn.pos.RXAntenna(
    rfn.antennas.translate(rx_patt, pos), 
    position = pos,
)


# xyz location of sphere in meters

radius = 0.1

obj1 = rfn.pos.Scatterer(
    pv.Sphere(radius=radius),
    spherical=True,
    small = False,
    max_edge_len=lam0 / 5,
    position = (0, 0, 100),
    use_as_source=True,
    name='obj1'
)

obj2 = rfn.pos.Scatterer(
    pv.Sphere(radius=radius),
    spherical=True,
    small = False,
    max_edge_len=lam0 / 5,
    position = (400, 0, 250),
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

model.plot("td_ns", yfmt="deg", marker=".", polarization="y")
plt.legend()

scene.render(interaction=1, scalars="Ms")


# todo:
# use dot product to mask fasces that are behind other objects
# add surface current plots with selectable time delay
# 


