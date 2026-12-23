import pyvista as pv
import unittest
from parameterized import parameterized

from np_struct import ldarray
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
import rfnetwork as rfn

from rfnetwork import const, conv, antennas, utils, pos

class TestSphereRCS(unittest.TestCase):

    @parameterized.expand(
        list(np.logspace(-2, 1, 21))
    )
    def test_plate_rcs(self, r_lam: float):
        """
        Test RCS of a metallic sphere.

        Parameters
        ----------
        r_lam: float
            radius of sphere normalized by the wavelength

        """
        frequency = 3e9
        lam0 = const.c0 / frequency

        # isotropic source antenna at the origin
        az, el = np.arange(-90, 92, 2), np.arange(-90, 92, 2)
        iso_patt = ldarray(
            np.zeros((3, 1, len(az), len(el))),
            coords=dict(polarization=("x", "y", "z"), frequency=frequency, az=az, el=el)
        )
        iso_patt[dict(polarization="y")] = 1

        tx_patt = pos.TXAntenna(iso_patt, position=(0, 0, 0), power=1)

        rx_patt = pos.RXAntenna(iso_patt, position=(0, 0, 0))

        # reset sphere to unit size
        res = np.clip(int(2 * np.pi * r_lam * 4), 60, 500)
        obj = pv.Sphere(radius=r_lam * lam0, theta_resolution=res, phi_resolution=res)

        # move to desired location
        obj = pos.Scatterer(obj, position=(0, 0, 500), spherical=True)

        scene = pos.Scene(rx_antenna=rx_patt, tx_antenna=tx_patt, frequency=frequency)

        rcs_actual = scene.rcs(obj, pol_basis="rectangular").sel(tx_polarization="y", rx_polarization="y").item()

        # theta = np.arange(-180, 182, 2)
        # rE_local_phi0 = antennas.get_scattering_rE(scatterer1, Js, Ms, theta, np.ones_like(theta) * 0, frequency).squeeze()
        # rE_local_phi0.coords["phitheta"] = theta
        # rE_local_phi0 = rE_local_phi0.rename(phitheta="theta")

        # fig, ax = plt.subplots(subplot_kw=dict(projection="polar"))
        # rE_local_phi0.plot("theta", xfmt=np.deg2rad, yfmt="db20", polarization="phipol")
        # plt.show()

        # plot normalized rcs
        ka = 2 * np.pi * r_lam 

        rcs_expected = utils.sphere_mie_monostatic(r_lam * lam0, frequency)

        # check RCS is correct up to half a dB
        np.testing.assert_array_less(np.abs(conv.db10_lin(rcs_actual) - conv.db10_lin(rcs_expected)), 0.5)

if __name__ == "__main__":
    unittest.main()