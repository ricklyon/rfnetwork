from np_struct import ldarray
import numpy as np
import pyvista as pv
from copy import deepcopy as dcopy
from typing import Callable

from rfnetwork import const, core


def translate(pattern: ldarray, position: np.ndarray, flat: bool = False) -> ldarray:
    """
    Move the phase center of a pattern to a new location.

    Parameters
    ----------
    pattern : ldarray
        Pattern in spherical coordinates. Must have a frequency coordinate in Hz.
    positions : ldarray
        Element positions in meters. Positions can have more than one dimension if provided as a ldarray,
        "axis" dimension must be present with labels "x", "y" and "z".
    """

    # convert pattern coordinates to uvw
    spatial_dims = ("phi", "theta", "az", "el", "u", "v", "phitheta", "azel", "uv")
    ptn_dims = tuple(pattern.coords.keys())
    ptn_keys = ptn_dims + tuple(pattern.attrs.keys())

    if "phi" in ptn_keys and "theta" in ptn_keys:
        uvw = uvw_phitheta(pattern.phi, pattern.theta, flat="phitheta" in ptn_dims)
    elif "az" in ptn_keys and "el" in ptn_keys:
        uvw = uvw_azel(pattern.az, pattern.el, flat="azel" in ptn_dims)
    elif "u" in ptn_keys and "v" in ptn_keys:
        uvw = uvw_uv(pattern.u, pattern.v, flat="uv" in ptn_dims)
    else:
        raise NotImplementedError("Coordinate frame not supported")

    # replace uwv dimension with xyz 
    base_coords = {k: v for k, v in pattern.coords.items() if k in spatial_dims} # get all spatial coords from pattern
    uvw = ldarray(
        uvw, coords=dict(axis=("x", "y", "z"), **base_coords)
    )

    # cast position as ldarray if not already
    if not isinstance(position, ldarray):
        position = ldarray(position, coords=dict(axis=("x", "y", "z")))

    # dot product (r` r)
    r_dot = np.sum(uvw * position, axis="axis")

    # multiply by the wave number k
    lam = ldarray(const.c0 / pattern.frequency, coords=dict(frequency=pattern.frequency))
    k = 2 * np.pi / lam

    return pattern * np.exp(1j * k * r_dot)



def _create_meshgrid(*args):
    """ 
    create meshgrid from 1D vectors, pass through if args are already a matrix with more 
    than one dimension.
    """
    if np.all(np.array([a.ndim for a in args]) == 1):
        m_shape = tuple([a.shape[0] for a in args])
        return tuple([np.broadcast_to(a, m_shape) for a in np.ix_(*args)])
    else:
        return args

def uvw_phitheta(phi: np.ndarray, theta: np.ndarray, deg: bool = True, flat: bool = False):
    """
    Convert far-field spatial coordinates from (phi, theta) to (u, v, w).

    Parameters
    ----------
    phi : np.ndarray | float
        phi coordinates
    theta : np.ndarray | float
        theta coordinates
    deg : bool, default = True
        If True, phi and theta coordinates are interpreted in degrees, radians otherwise.

    Returns
    -------
    u, v, w : np.ndarray
    """

    phi, theta = np.atleast_1d(phi), np.atleast_1d(theta)
    # form into a meshgrid
    if not flat:
        phi_m, theta_m = _create_meshgrid(phi, theta)
    else:
        phi_m, theta_m = phi, theta

    if deg:
        phi_m, theta_m = np.deg2rad(phi_m), np.deg2rad(theta_m)

    u = np.sin(theta_m) * np.cos(phi_m)
    v = np.sin(theta_m) * np.sin(phi_m)
    w = np.cos(theta_m) * np.ones_like(phi_m)

    # return as labeled arrays, 
    if flat or (isinstance(u, ldarray) and isinstance(v, ldarray) and isinstance(w, ldarray)):
        return u, v, w
    else:
        coords = dict(phi=phi, theta=theta)
        return ldarray(u, coords=coords), ldarray(v, coords=coords), ldarray(w, coords=coords)


def phitheta_uvw(u: np.ndarray, v: np.ndarray, w: np.ndarray, deg: bool = True, flat: bool = False):
    """
    Convert far-field spatial coordinates from (u, v) to (phi, theta)

    Parameters
    ----------
    u : np.ndarray | float
        u coordinates
    v : np.ndarray | float
        v coordinates
    w : np.ndarray | float
        w coordinates
    deg : bool, default = True
        If True, returned coordinates are in degrees, radians otherwise.

    Returns
    -------
    phi, theta : np.ndarray
    """

    u, v, w = np.atleast_1d(u), np.atleast_1d(v), np.atleast_1d(w)
    # form into a meshgrid
    if not flat:
        u_m, v_m, w_m = _create_meshgrid(u, v, w)
    else:
         u_m, v_m, w_m = u, v, w

    with np.errstate(all='ignore'):
        phi = np.arctan2(v_m, u_m)
        theta = np.arccos(np.clip(w_m, -1, 1))

    if deg:
        phi, theta = np.rad2deg(phi), np.rad2deg(theta)

    # return phi, theta as labeled arrays, with u coordinates in the rows and v coordinates in the columns
    if flat or (isinstance(phi, ldarray) and isinstance(theta, ldarray)):
        return phi, theta
    else:
        coords = dict(u=u, v=v, w=w)
        return ldarray(phi, coords=coords), ldarray(theta, coords=coords)


def phitheta_uv(u: np.ndarray, v: np.ndarray, deg: bool = True, flat: bool = False):
    """
    Convert far-field spatial coordinates from (u, v) to (phi, theta)

    Parameters
    ----------
    u : np.ndarray | float
        u coordinates
    v : np.ndarray | float
        v coordinates
    deg : bool, default = True
        If True, returned coordinates are in degrees, radians otherwise.

    Returns
    -------
    phi, theta : np.ndarray
    """

    u, v = np.atleast_1d(u), np.atleast_1d(v)

    # form into a meshgrid
    if not flat:
        u_m, v_m = _create_meshgrid(u, v)
    else:
        u_m, v_m = u, v

    with np.errstate(all='ignore'):
        phi = np.arctan2(v_m, u_m)
        theta = np.arcsin(np.sqrt(u_m**2 + v_m**2))

    if deg:
        phi, theta = np.rad2deg(phi), np.rad2deg(theta)

    # return phi, theta as labeled arrays, with u coordinates in the rows and v coordinates in the columns
    if flat or (isinstance(phi, ldarray) and isinstance(theta, ldarray)):
        return phi, theta
    else:
        coords = dict(u=u, v=v)
        return ldarray(phi, coords=coords), ldarray(theta, coords=coords)

def uvw_azel(az: np.ndarray, el: np.ndarray, flat: bool = False):
    """
    Convert azimuth and elevation coordinates [degrees] to u, v, w.

    Parameters
    ----------
    az : np.ndarray
        azimuth coordinates
    el : np.ndarray
        elevation coordinates

    Returns
    -------
    u, v, w : np.ndarray

    """

    az, el = np.atleast_1d(az), np.atleast_1d(el)

    if not flat:
        # form into a meshgrid
        az_m, el_m = _create_meshgrid(az, el)
    else:
        az_m, el_m = az, el

    # convert to degrees
    az_m, el_m = np.deg2rad(az_m), np.deg2rad(el_m)

    u = np.cos(el_m) * np.sin(az_m)
    v = np.sin(el_m)
    w = np.cos(el_m) * np.cos(az_m)

    if flat or (isinstance(az, ldarray) and isinstance(el, ldarray)):
        return u, v, w
    else:
        coords = dict(az=az, el=el)
        return ldarray(u, coords=coords), ldarray(v, coords=coords), ldarray(w, coords=coords)


def azel_uv(u: np.ndarray, v: np.ndarray, flat: bool = False):
    """
    Convert u, v coordinates to az, el.

    Returns
    -------
    az, el : np.ndarray
    """

    return azel_uvw(*uvw_uv(u=u, v=v, flat=flat), flat=flat)

def azel_phitheta(phi: np.ndarray, theta: np.ndarray, flat: bool = False):
    """
    Convert phi, theta coordinates to az, el.

    Returns
    -------
    az : np.ndarray
        azimuth coordinates
    el : np.ndarray
        elevation coordinates
    """

    return azel_uvw(*uvw_phitheta(phi=phi, theta=theta, flat=flat), flat=flat)


def phitheta_azel(az: np.ndarray, el: np.ndarray, flat: bool = False):
    """
    Convert az, el coordinates to phi, theta

    Returns
    -------
    phi, theta : np.ndarray
    """

    return phitheta_uvw(*uvw_azel(az=az, el=el, flat=flat), flat=flat)


def azel_uvw(u: np.ndarray, v: np.ndarray, w: np.ndarray, flat: bool = False):
    """
    Convert u, v, w to azimuth and elevation coordinates [degrees].

    Parameters
    ----------
    u : np.ndarray
        u coordinate
    v : np.ndarray
        v coordinate
    w : np.ndarray
        w coordinate

    Returns
    -------
    az, el : np.ndarray

    """

    u, v, w = np.atleast_1d(u), np.atleast_1d(v), np.atleast_1d(w)
    # form into a meshgrid
    if not flat:
        u_m, v_m, w_m = _create_meshgrid(u, v, w)
    else:
        u_m, v_m, w_m = u, v, w

    with np.errstate(all='ignore'):
        el = np.arcsin(v_m)
        az = np.arctan2(u_m, w_m)

    # convert to degrees
    az, el = np.rad2deg(az), np.rad2deg(el)

    if flat or (isinstance(az, ldarray) and isinstance(el, ldarray)):
        return az, el
    else:
        coords = dict(u=u, v=v, w=w)
        return  ldarray(az, coords=coords), ldarray(el, coords=coords)

def uv_azel(az: np.ndarray, el: np.ndarray, flat: bool = False):
    """
    Convert az, el coordinates to u, v.

    Parameters
    ----------
    az : np.ndarray
        azimuth coordinates
    el : np.ndarray
        elevation coordinates

    Returns
    -------
    u, v : np.ndarray
    """

    return uvw_azel(az=az, el=el, flat=flat)[:2]

def uvw_uv(u: np.ndarray, v: np.ndarray, flat: bool = False):
    """
    Convert u, v to u, v, w defined in the upper hemisphere.

    Parameters
    ----------
    u : np.ndarray
        u coordinate
    v : np.ndarray
        v coordinate

    Returns
    -------
    u, v, w : np.ndarray
    """

    phi, theta = phitheta_uv(u, v, flat=flat)
    u_new, v_new, w_new = uvw_phitheta(phi, theta, flat=flat)

    if flat or (isinstance(u_new, ldarray) and isinstance(v_new, ldarray) and isinstance(w_new, ldarray)):
        return u_new, v_new, w_new
    else:
        coords = dict(u=u, v=v)
        return ldarray(u_new, coords=coords), ldarray(v_new, coords=coords), ldarray(w_new, coords=coords)


def rectangular_spherical(phi, theta, deg=True) -> np.ndarray:
    r"""
    Projection matrix that converts from A_theta, A_phi component vectors (along the columns) to
    rectangular polarization vectors (Ax, Ay, Az along the rows).
    """
    if deg:
        theta, phi = np.deg2rad(theta), np.deg2rad(phi)

    return np.array(
        [
            [np.cos(theta) * np.cos(phi), -np.sin(phi)],
            [np.cos(theta) * np.sin(phi), np.cos(phi)],
            [-np.sin(phi), np.zeros_like(phi)],
        ],
    )



def cp_spherical(phi, theta, deg=True):
    """
    Projection matrix that converts from A_theta, A_phi component vectors (along the columns) to
    rectangular polarization vectors (A_rhcp, A_lhcp along the rows).
    """

    # phi and theta are used for their shapes only, matrix is not dependent on the values.
    # This keeps the shape of the matrix consistent with the other projection matrices
    ones_shaped = np.ones_like(phi)

    return np.array([
        [ones_shaped / np.sqrt(2), 1j * ones_shaped / np.sqrt(2)],  # advance phi component by 90 deg for rhcp
        [ones_shaped / np.sqrt(2), -1j * ones_shaped / np.sqrt(2)]  # delay phi component by 90 deg for lhcp
    ])


def L2_spherical(phi, theta, deg: bool = True):
    """
    Projection matrix that converts from A_theta, A_phi component vectors (along the columns) to
    Ludwig's II definition polarization vectors (A_l2co, A_l2cross along the rows).
    """

    # convert to radians
    theta, phi = np.deg2rad(theta), np.deg2rad(phi)

    A = np.array(
        [[np.cos(phi), -np.cos(theta) * np.sin(phi)], 
         [np.cos(theta) * np.sin(phi), np.cos(phi)]],
    )
    with np.errstate(all='ignore'):
        cosEl = np.sqrt(1 - np.sin(theta) ** 2 * np.sin(phi) ** 2)
        A *= np.where(cosEl == 0, 0, 1 / cosEl)

    return A


def spherical_L2(phi, theta, deg: bool=True):
    """
    Projection matrix that converts from A_l2co, A_l2cross component vectors (along the columns) to
    A_theta, A_phi component vectors
    """
    # invert the orthogonal projection matrix
    return np.swapaxes(L2_spherical(phi, theta, deg=True), 0, 1)


def spherical_cp(phi, theta, deg: bool=True):
    """
    Projection matrix that converts from A_rhcp, A_lhcp component vectors (along the columns) to
    A_theta, A_phi component vectors
    """
    # invert the orthogonal projection matrix
    return np.swapaxes(cp_spherical(phi, theta, deg=True), 0, 1)


def spherical_rectangular(phi, theta, deg: bool=True):
    """
    Projection matrix that converts from A_rhcp, A_lhcp component vectors (along the columns) to
    A_theta, A_phi component vectors
    """
    # invert the orthogonal projection matrix
    return np.swapaxes(rectangular_spherical(phi, theta, deg=True), 0, 1)


def spherical_spherical(phi, theta, deg=True):
    """
    Identity projection matrix
    """
    return np.array(
        [[np.ones_like(phi), np.zeros_like(phi)], 
         [np.zeros_like(phi), np.ones_like(phi)]],
    )


def project_polarization(pattern: ldarray, basis: str) -> ldarray:
    """
    Project far-field polarization to a new basis.

    Parameters
    ----------
    pattern: ldarray
        labeled numpy array with a complete set of polarization vectors.
    basis: {"rectangular", "spherical", "L2", "cp"}
        desired polarization basis
    """
    sp_dims = [p for p in pattern.coords.keys() if p in ("phi", "theta", "az", "el", "u", "v", "w")]
    flat_sp_dims = [p for p in pattern.coords.keys() if p in ("phitheta", "azel", "uv", "uvw")]

    flat = bool(len(flat_sp_dims))

    # determine coordinate frame
    if flat:
        cf = flat_sp_dims[0]
    elif len(sp_dims):
        cf = "".join(sorted(sp_dims))
    # use spatial coordinates from attributes if not found in dimensional coordinates
    else:
        attr_sp_coords = [p for p in pattern.attrs.keys() if p in ("phi", "theta", "az", "el", "u", "v", "w")]

        cf = "".join(sorted(attr_sp_coords))
        pattern = pattern.expand(**{cf: 0})
        flat = True
        flat_sp_dims = [cf]

    # convert spatial coordinates to phi/theta
    if cf == "phitheta":
        if not flat:
            phi, theta = _create_meshgrid(pattern.phi, pattern.theta)
        else:
            phi, theta = pattern.phi, pattern.theta
    elif cf == "azel":
        phi, theta = phitheta_azel(pattern.az, pattern.el, flat=flat)
    elif cf == "uv":
        phi, theta = phitheta_uv(pattern.u, pattern.v, flat=flat)
    elif cf == "uvw":
        phi, theta = phitheta_uvw(pattern.u, pattern.v, pattern.w, flat=flat)

    # get projection matrix to convert to spherical polarization basis from current basis
    if set(("x", "y", "z")).issubset(pattern.polarization):
        Asp = spherical_rectangular(phi, theta)
    elif set(("L2_co", "L2_cross")).issubset(pattern.polarization):
        Asp = spherical_L2(phi, theta)
    elif set(("rhcp", "lhcp")).issubset(pattern.polarization):
        Asp = spherical_cp(phi, theta)
    else:
        Asp = spherical_spherical(phi, theta)

    # get projection matrix to convert to desired polarization from spherical
    A = dict(
        spherical = spherical_spherical(phi, theta),
        rectangular = rectangular_spherical(phi, theta),
        L2 = L2_spherical(phi, theta),
        cp = cp_spherical(phi, theta)
    )[basis]

    # combine projection matrices
    sp_axis = "abc"[:len(sp_dims) + len(flat_sp_dims)]
    A_proj = np.einsum(f"ij{sp_axis},jk{sp_axis}->ik{sp_axis}", A, Asp)

    # apply projection matrix
    pattern_t = pattern.transpose(("polarization", ..., *sp_dims, *flat_sp_dims))
    patt_projected = np.einsum(f"nm{sp_axis},m...{sp_axis}->n...{sp_axis}", A_proj, pattern_t)

    # add coordinates
    coords = dict(**pattern_t.coords)
    coords["polarization"] = dict(
        rectangular = ("x", "y", "z"),
        spherical = ("phipol", "thetapol"),
        L2=("L2_co", "L2_cross"),
        cp=("rhcp", "lhcp")
    )[basis]

    return ldarray(patt_projected, coords=coords, attrs=pattern.attrs)


def get_polarization_basis(polarization: str):
    return dict(
        rhcp = "cp",
        lhcp = "cp",
        L2_co = "L2",
        L2_cross = "L2_cross",
        x = "rectangular",
        y = "rectangular",
        z = "rectangular",
        phipol = "spherical",
        thetapol = "spherical"
    )[polarization]