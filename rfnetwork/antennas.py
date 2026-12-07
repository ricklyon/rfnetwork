from np_struct import ldarray
import numpy as np
import pyvista as pv
from copy import deepcopy as dcopy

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

    Returns
    -------
    pattern
        Labeled array of the pattern data translated to the new location.
        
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
        Tuple of three values, each is a 2D meshgrid of u, v, w values at each phi, theta angle. 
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
        Tuple of 2 values, each is a 2D meshgrid of phi, theta angles at each u, v coordinate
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
        Tuple of 2 values, each is a 2D meshgrid of phi, theta angles at each u, v coordinate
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
    u : ldarray
        u coordinate
    v : ldarray
        v coordinate
    w : ldarray
        w coordinate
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
    az : np.ndarray
        azimuth coordinates
    el : np.ndarray
        elevation coordinates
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
    az : np.ndarray
        azimuth coordinates
    el : np.ndarray
        elevation coordinates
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
    az : ldarray
        azimuth coordinate
    el : ldarray
        elevation coordinate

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
    u : ldarray
        u coordinate
    v : ldarray
        v coordinate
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
    u : ldarray
        u coordinate
    v : ldarray
        v coordinate
    w : ldarray
        w coordinate
    """

    phi, theta = phitheta_uv(u, v, flat=flat)
    u_new, v_new, w_new = uvw_phitheta(phi, theta, flat=flat)

    if flat or (isinstance(u_new, ldarray) and isinstance(v_new, ldarray) and isinstance(w_new, ldarray)):
        return u_new, v_new, w_new
    else:
        coords = dict(u=u, v=v)
        return ldarray(u_new, coords=coords), ldarray(v_new, coords=coords), ldarray(w_new, coords=coords)

def pattern_phitheta2azel(pattern: ldarray, az: np.ndarray, el: np.ndarray):
    """
    Convert a far-field pattern from phi, theta coordinates [degrees] to u, v coordinates.
    """
    u, v, w = uvw_azel(az, el)
    phi_i, theta_i = phitheta_uvw(u=u, v=v, w=w)
    return pattern.interpolate(theta=theta_i, phi=phi_i)

def pattern_uv2azel(pattern: ldarray, az: np.ndarray, el: np.ndarray):
    """
    Convert a far-field pattern from phi, theta coordinates [degrees] to u, v coordinates.
    """
    u, v, w = uvw_azel(az, el)
    return pattern.interpolate(u=u, v=v)

def pattern_phitheta2uv(pattern: ldarray, u: np.ndarray, v: np.ndarray):
    """
    Convert a far-field pattern from phi, theta coordinates [degrees] to u, v coordinates.
    """
    phi_i, theta_i = phitheta_uv(u=u, v=v)
    return pattern.interpolate(theta=theta_i, phi=phi_i)


def pattern_uv2phitheta(pattern: ldarray, phi: np.ndarray, theta: np.ndarray):
    """
    Convert a far-field pattern from u, v coordinates to phi, theta coordinates [degrees].
    """
    u_i, v_i, _ = uvw_phitheta(phi=phi, theta=theta)
    return pattern.interpolate(u=u_i, v=v_i)


def pattern_spherical2rectangular(pattern: ldarray):
    r"""
    Convert pattern defined with spherical polarization vectors to rectangular polarization.
    """

    if not all(pattern.polarization == ("thetapol", "phipol")):
        raise ValueError("Pattern polarization must be defined with spherical component vectors.")

    if "phitheta" in pattern.coords.keys():
        theta_m, phi_m = pattern.theta, pattern.phi 
    else:
        pattern = np.transpose(pattern, (..., "theta", "phi"))
        theta_m, phi_m = np.meshgrid(pattern.theta, pattern.phi, indexing="ij")

    # convert to radians
    theta_m, phi_m = np.deg2rad(theta_m), np.deg2rad(phi_m)

    # transformation matrix that converts from A_theta, A_phi component vectors (along the columns)
    # to Ax, Ay, Az (rows).
    A = np.array(
        [
            [np.cos(theta_m) * np.cos(phi_m), -np.sin(phi_m)],
            [np.cos(theta_m) * np.sin(phi_m), np.cos(phi_m)],
            [-np.sin(theta_m), np.zeros_like(phi_m)],
        ],
    )

    coords = dict(**pattern.coords)
    coords["polarization"] = ["x", "y", "z"]

    # use "t" for spatial axis if phi and theta are flattened into a single dimension, otherwise use "tp"
    tp_axis = "t" if "phitheta" in pattern.coords.keys() else "tp"
    # matrix multiply by the transformation matrix to get rectangular polarization vectors
    return ldarray(
        np.einsum(f"nm{tp_axis},m...{tp_axis}->n...{tp_axis}", A, pattern), coords=coords
    )


def pattern_rectangular2spherical(pattern: ldarray):
    """
    Project pattern from cartesian polarization vectors to spherical polarization.

    """
    if not all(pattern.polarization == ("x", "y", "z")):
        raise ValueError("Pattern polarization must be defined with cartesian component vectors.")

    pattern = np.transpose(pattern, (..., "theta", "phi"))

    theta_m, phi_m = np.meshgrid(pattern.theta, pattern.phi, indexing="ij")

    # convert to radians
    theta_m, phi_m = np.deg2rad(theta_m), np.deg2rad(phi_m)

    # transformation matrix that converts from Ax, Ay, Az component vectors (along the columns) 
    # to A_theta, A_phi (rows).
    A = np.array(
        [
            [np.cos(theta_m) * np.cos(phi_m), np.cos(theta_m) * np.sin(phi_m), -np.sin(theta_m)],
            [-np.sin(phi_m), np.cos(phi_m), np.zeros_like(phi_m)],
        ],
    )

    coords = dict(**pattern.coords)
    coords["polarization"] = ["thetapol", "phipol"]

    # matrix multiply by the transformation matrix to get spherical polarization vectors
    return ldarray(
        np.einsum("nmtp,m...tp->n...tp", A, pattern), coords=coords
    )

def pattern_spherical2cp(pattern: ldarray):
    """
    Project pattern from spherical polarization to circular polarization
    """
    if not all(pattern.polarization == ("thetapol", "phipol")):
        raise ValueError("Pattern polarization must be defined with spherical component vectors.")

    pattern = np.transpose(pattern, (..., "theta", "phi"))
    
    # project phi/theta to specified polarization. project vectors project from thetapol, phipol to 
    # rhcp, lhcp
    A = [
        [1 / np.sqrt(2), 1j / np.sqrt(2)],  # advance phi component by 90 deg for rhcp
        [1 / np.sqrt(2), -1j / np.sqrt(2)]  # delay phi component by 90 deg for lhcp
    ]

    coords = dict(**pattern.coords)
    coords["polarization"] = ["rhcp", "lhcp"]

    # matrix multiply by the transformation matrix to get spherical polarization vectors
    return ldarray(
        np.einsum("nm,m...tp->n...tp", A, pattern), coords=coords
    )

def pattern_spherical2azel(pattern: ldarray):
    """
    Project pattern from spherical polarization to Ludwig's II definition.
    """
    if not all(pattern.polarization == ("thetapol", "phipol")):
        raise ValueError("Pattern polarization must be defined with spherical component vectors.")

    pattern = np.transpose(pattern, (..., "theta", "phi"))
    
    theta_m, phi_m = np.meshgrid(pattern.theta, pattern.phi, indexing="ij")

    # convert to radians
    theta_m, phi_m = np.deg2rad(theta_m), np.deg2rad(phi_m)

    # rows are az, el; columns are thetapol, phipol
    A = np.array(
        [[np.cos(phi_m), -np.cos(theta_m) * np.sin(phi_m)], 
         [np.cos(theta_m) * np.sin(phi_m), np.cos(phi_m)]],
    )
    with np.errstate(all='ignore'):
        cosEl = np.sqrt(1 - np.sin(theta_m) ** 2 * np.sin(phi_m) ** 2)
        A *= np.where(cosEl == 0, 0, 1 / cosEl)

    coords = dict(**pattern.coords)
    coords["polarization"] = ["l2_az", "l2_el"]

    # matrix multiply by the transformation matrix to get new polarization vectors
    return ldarray(
        np.einsum("nmtp,m...tp->n...tp", A, pattern), coords=coords
    )

def pattern_azel2spherical(pattern: ldarray):
    """
    Project pattern from Ludwig's II definition to spherical polarization.
    """
    if not all(pattern.polarization == ("l2_az", "l2_el")):
        raise ValueError("Pattern polarization must be defined with spherical component vectors.")

    pattern = np.transpose(pattern, (..., "theta", "phi"))

    theta_m, phi_m = np.meshgrid(pattern.theta, pattern.phi, indexing="ij")

    # convert to radians
    theta_m, phi_m = np.deg2rad(theta_m), np.deg2rad(phi_m)
    
    # rows are az, el; columns are thetapol, phipol
    A = np.array(
        [[np.cos(phi_m), -np.cos(theta_m) * np.sin(phi_m)], 
         [np.cos(theta_m) * np.sin(phi_m), np.cos(phi_m)]],
    )
    with np.errstate(all='ignore'):
        cosEl = np.sqrt(1 - np.sin(theta_m) ** 2 * np.sin(phi_m) ** 2)
        A *= np.where(cosEl == 0, 0, 1 / cosEl)

    # take inverse of A to reverse the projection. Matrix is orthogonal.
    A_inv = np.transpose(A, (1, 0, 2, 3))

    coords = dict(**pattern.coords)
    coords["polarization"] = ["thetapol", "phipol"]

    # matrix multiply by the transformation matrix to get new polarization vectors
    return ldarray(
        np.einsum("nmtp,m...tp->n...tp", A_inv, pattern), coords=coords
    )