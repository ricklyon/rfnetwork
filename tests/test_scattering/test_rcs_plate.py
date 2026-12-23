import pyvista as pv
import unittest
from parameterized import parameterized

from np_struct import ldarray
import numpy as np

import matplotlib.pyplot as plt
from rfnetwork import antennas, conv, const, pos


class TestPlateRCS(unittest.TestCase):

    @parameterized.expand(
        list(np.logspace(-1, 1, 21))
    )
    def test_plate_rcs(self, d_lam: float):
        """
        Test RCS of a flat plate. Expected RCS is (4pi / lam^2) * A

        Parameters
        ----------
        d_lam: float
            width of square plate normalized by the wavelength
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

        obj = pv.Rectangle(
            ((-1.0, -1, 0), (-1, 1, 0), (1, 1, 0))
        )
        # scale to desired size
        obj.points *= ((d_lam * lam0)/2)

        obj = pos.Scatterer(obj, max_edge_len=lam0 / 5, position=(0, 0, 100))

        scene = pos.Scene(rx_antenna=rx_patt, tx_antenna=tx_patt, frequency=frequency)

        rcs_actual = scene.rcs(obj, pol_basis="rectangular").sel(tx_polarization="y", rx_polarization="y").item()

        # analytical value of rcs
        plate_area = (d_lam * lam0)**2
        rcs_expected = ((4 * np.pi) / lam0**2) * plate_area**2

        # theta = np.arange(-180, 182, 2)
        # rE_local_phi0 = antennas.get_scattering_rE(obj, Js, Ms, theta, np.ones_like(theta) * 0, frequency).squeeze()
        # rE_local_phi0.coords["phitheta"] = theta
        # rE_local_phi0 = rE_local_phi0.rename(phitheta="theta")

        # fig, ax = plt.subplots(subplot_kw=dict(projection="polar"))
        # rE_local_phi0.plot("theta", xfmt=np.deg2rad, yfmt="db20", polarization="phipol")
        # plt.show()

        np.testing.assert_array_less(np.abs(conv.db10_lin(rcs_actual) - conv.db10_lin(rcs_expected)), 0.1)



if __name__ == "__main__":
    unittest.main()