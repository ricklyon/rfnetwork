from __future__ import annotations

from np_struct import ldarray
import numpy as np
import pyvista as pv
from copy import deepcopy as dcopy
from scipy.spatial.transform import Rotation

from typing import Union, List

from rfnetwork import const, core, antennas, utils, conv

class TXAntenna(ldarray):
    """
    Antenna with far-field pattern defined in az/el coordinate frame.
    """

    def __new__(cls, pattern: ldarray, position: tuple, power: float = 1, name: str = "_src_"):

        # Todo: convert to azel/rectangular
        # antennas.pattern_spherical2rectangular

        obj = super().__new__(cls, pattern)

        return obj

    def __init__(self, pattern: ldarray, position: tuple, power: float = 1, name: str = "_src_", **kwargs):
        self.position = np.array(position)
        self.power = power
        self.name = name
        self.path = [[name]]

    def get_image(self):
        """
        Get image pattern. Assumes ground plane is at y=0.
        """

        # mirror elevation if image. The pattern flips in elevation because the object is being illuminated by the
        # ground bounce, which starts from the mirrored side of the antenna.
        # vertical currents remain in the same direction (y-pol)
        # horizontal currents parallel to ground flip direction in the image
        im_patt = dcopy(self)

        basis = antennas.get_polarization_basis(im_patt.polarization[0])
        im_patt_rect = antennas.project_polarization(im_patt, "rectangular")


        im_patt_rect[dict(polarization="x")] = -im_patt_rect.sel(polarization="x")
        im_patt_rect[dict(polarization="z")] = -im_patt_rect.sel(polarization="z")
        im_patt_rect = np.flip(im_patt, axis="el")

        # convert back to original polarization
        im_patt_basis = antennas.project_polarization(im_patt_rect, basis)
        im_pos = np.array(self.position)
        im_pos[1] *= -1

        return TXAntenna(im_patt_basis, im_pos, power=self.power, name=self.name + "_im")



class RXAntenna(ldarray):
    """
    Antenna or array of antennas with far-field pattern defined in az/el coordinate frame.
    """

    def __new__(cls, pattern: ldarray, position: Union[tuple, ldarray]):

        # Todo: convert to azel/rectangular
        # antennas.pattern_spherical2rectangular

        if not isinstance(position, ldarray):
            pattern = pattern.expand(ele=0)

        obj = super().__new__(cls, pattern)

        return obj

    def __init__(self, pattern: ldarray, position: Union[tuple, ldarray]):

        # cast position as ldarray if not already
        if not isinstance(position, ldarray):
            position = ldarray(position, coords=dict(axis=("x", "y", "z")))

        ele_keys = [k for k in position.coords.keys() if k not in ("axis")]
        self.position = position.transpose((..., "axis"))

        if len(ele_keys) > 1:
            raise ValueError("RX elements must be flattened into a single dimension.")

        self.ele_key = ele_keys[0] if len(ele_keys) else "ele"

        self.n_rx = len(self.coords[self.ele_key])

    def receive_from_scatterer(
        self, 
        obj: Scatterer,
        polarization: str = None
    ):
        """
        Compute received field at the terminals of an RX antenna, from a scattering object.
        Parameters
        ----------
        obj: Scatterer
            scattering pyvista object
        polarization: str, optional
            optional polarization in the coordinate frame of the antenna. If not provided, result is in rectangular
            polarization basis.
            
        Returns
        -------
        e_field: ldarray
            e-field values. labeled numpy array with dimensions (polarization, frequency). Values are normalized so
            that taking the square will give the power at the RX antenna terminal.
            
        """
        frequency = obj.frequency
        lam0 = const.c0 / frequency
        beta = 2 * np.pi / lam0

        # vector from center of scatterer to rx antennas
        obj_rx_p = self.position - obj.position
        # vector from center of scatterer to center rx antenna
        obj_rx_center_p = np.mean(self.position, axis=0) - obj.position
        # distance from scatterer to antenna
        obj_rx_r = np.linalg.norm(obj_rx_p, axis=-1)
        # distance from scatterer to center antenna
        obj_rx_center_r = np.linalg.norm(obj_rx_center_p, axis=-1)
        # normalized uvw position of rx antenna from the local coordinate frame of scatterer
        obj_rx_v = obj_rx_p / obj_rx_r

        # theta and phi angle back to the rx antenna from scatterer
        phi_rx, theta_rx = antennas.phitheta_uvw(*(obj_rx_v.T), flat=True)
        # evaluate far-field pattern of scatterer at the directions of the RX antennas
        rE_at_rx = obj.get_scattering_rE(theta_rx, phi_rx, flat=True)
        # convert to rectangular polarization
        rE_at_rx = antennas.project_polarization(rE_at_rx, "rectangular")
        rE_at_rx = rE_at_rx.rename(phitheta=self.ele_key)

        # propagate rE to get e-field at source
        e_inc_rx = rE_at_rx * np.exp(-1j * beta * obj_rx_r) / obj_rx_r

        # gain of rx pattern at incident direction from scatterer
        # convert pattern coordinates to uvw
        ptn_keys = self.coords.keys()

        if "phi" in ptn_keys and "theta" in ptn_keys:
            phi, theta = antennas.phitheta_uvw(*(-obj_rx_v.T), flat=True)
            interp_coords = dict(phi=phi, theta=theta)
        elif "az" in ptn_keys and "el" in ptn_keys:
            az, el = antennas.azel_uvw(*(-obj_rx_v.T), flat=True)
            interp_coords = dict(az=az, el=el)
        elif "u" in ptn_keys and "v" in ptn_keys:
            interp_coords = dict(u=obj_rx_v.sel(axis="x"), v=obj_rx_v.sel(axis="y"))
        else:
            raise NotImplementedError("Coordinate frame not supported")

        # add coordinates that map to each element
        interp_coords[self.ele_key] = self.coords[self.ele_key]

        # use rectangular pol basis because the vectors are the same from the scatterer coordinate frame and the rx antenna
        rx_patt_incident = antennas.project_polarization(self, "rectangular").sel(frequency=frequency).interpolate(**interp_coords, flat=True)

        # rename interpolated coord to just azel (or phitheta)
        interp_key = list(rx_patt_incident.coords.keys())[-1]
        interp_sp_key = interp_key.replace(self.ele_key, "")

        # rename interpolated coord element key
        rx_patt_incident = rx_patt_incident.rename(**{interp_key: self.ele_key})

        # effective voltage area of rx antenna
        # e_eff = G (lam^2 / 4pi)
        eff_area_rx = np.abs(rx_patt_incident) * np.sqrt(lam0**2 / (4 * np.pi))

        # received field at antenna terminals.
        # e_inc_rx is a peak phasor (same convention as the 2 * eta0 used for the tx field), so the incident
        # power density is |E|^2 / (2 eta0). Divide by sqrt(2 eta0) so the squared result is the received power.
        e_rx_terminal = eff_area_rx * e_inc_rx / np.sqrt(2 * const.eta0)

        # increment time delay from scatterer to rx antenna. Use distance to center element,
        # the phase captures the residual propagation delay between channels.
        e_rx_terminal.coords["td_ns"] += (obj_rx_center_r / const.c0) * 1e9

        # convert to desired polarization, basis is defined in teh rx antenna coordinate frame
        if polarization is not None:
            basis = antennas.get_polarization_basis(polarization)
            # change ele key to spatial name so the polarization can be projected properly
            e_rx_terminal = antennas.project_polarization(e_rx_terminal.rename(**{self.ele_key: interp_sp_key}), basis).sel(polarization=[polarization])
            # rename back to ele key
            e_rx_terminal = e_rx_terminal.rename(**{interp_sp_key: self.ele_key})

        return e_rx_terminal
    

class Scatterer(pv.PolyData):

    def __new__(
        cls, 
        obj: pv.PolyData, 
        position: tuple = None,
        rotation: Rotation = None,
        velocity: tuple = None,
        scale: float = 1,
        small: bool = False, 
        spherical: bool = False, 
        max_edge_len: float = None,
        **kwargs
    ):
        """
        Scattering object. 

        Parameters
        ----------

        """

        if not isinstance(obj, pv.PolyData):
            raise ValueError("Scatterer must be PolyData object.")

        if obj.n_points == 0 or obj.n_cells == 0:
            raise ValueError("Scatterer must have at least one face.")

        # obj = obj.compute_normals(
        #     consistent_normals=True,
        #     auto_orient_normals=True,
        #     inplace=False
        # )

        # if obj.n_open_edges != 0 or not obj.is_manifold:
        #     raise ValueError("Invalid surface mesh, must be closed surface.")

        return super().__new__(cls, obj, **kwargs)

    def __init__(
        self, 
        obj: pv.PolyData, 
        name: str = "_obj_",
        small: bool = False, 
        spherical: bool = False, 
        position: tuple = None,
        rotation: Rotation = None,
        scale: float = None,
        velocity: tuple = None, 
        max_edge_len: float = None,
        max_interactions: int = 1,
        use_as_source: bool = False,
        **kwargs
    ):

        super().__init__(obj, **kwargs)

        result = self.triangulate().clean()

        if scale is not None:
            # center object
            result.points -= np.average(result.points, axis=0)
            # first scale so maximum dimension is 1 meter
            result.points /= np.max(np.abs(result.points))
            # then scale to desired size
            result.points *= scale

        if max_edge_len:
            result = result.subdivide_adaptive(max_edge_len=max_edge_len,  max_n_passes=10)

        # rotate around object origin
        if rotation is not None:
            result = result.rotate(rotation)
            # result.points = np.einsum("ij,...j->...i", rotation.as_matrix(), obj.points)

        if position is not None:
            # move to position
            result.points += position

        result = result.compute_normals(
            consistent_normals=True,
            auto_orient_normals=True,
            inplace=False
        )

        result = result.clean()

        # pv.PolyData.__new__ doesn't use the obj argument to initialize the mesh. 
        # PyVista's PolyData constructor logic lives in __init__, not __new__.

        self.copy_from(result)
        
        self.small = small
        self.spherical = spherical

        # center of object
        self.base_position = np.array(self.position)

        # number of snapshots
        self.n_interactions = 0

        # magnetic and electric surface current density on each face
        self.set_max_interactions(max_interactions)

        self.frequency = None
        self.use_as_source = use_as_source
        self.name = name

        self._current_rot = None

        if velocity is None:
            self.velocity = np.array((0, 0, 0))
        else:
            self.velocity = np.array(velocity)

    @property
    def position(self):
        return np.average(self.cell_centers().points, axis=0)

    def move_to_time(self, time: float):
        # move back to base position
        self.points -= (self.position - self.base_position)
        # move from time 0 to desired time
        self.points += (self.velocity * time)

    def rotate_around_center(self, rotation: Rotation):
        """
        Rotate scatterer around its center position.
        """
        # undo the last rotation to restore the object to its original orientation, rotation is
        # relative to the baseline orientation.
        self.reset_rotation()
        self.rotate(rotation, inplace=True, point=self.position)

        # save rotation so object can be restored to original orientation later if needed
        self._current_rot = rotation
        self.reset_currents()

    def reset_rotation(self):
        """
        Restore object to original rotation, undoes any 'rotate_around_center` calls.
        """
        if self._current_rot:
            self.rotate(self._current_rot.inv(), inplace=True, point=self.position)

            self._current_rot = None
            self.reset_currents()
    
    def reset_currents(self):
        # magnetic and electric surface current density on each face
        self.set_frequency(None)

    def set_max_interactions(self, max_interactions):
        self.Ms = ldarray(
            np.zeros((max_interactions, self.n_cells, 3), order="C", dtype=np.complex64),
            coords = dict(td_ns=np.zeros(max_interactions), cells=range(self.n_cells), polarization=("x", "y", "z"))
        )
        self.Js = self.Ms.copy()

        self.path = [list() for i in range(max_interactions)]

    def set_frequency(self, frequency):
        """
        Set the frequency of the surface currents. Resets any existing data
        """
        self.Ms[:] = 0
        self.Js[:] = 0
        self.frequency = frequency
        self.n_interactions = 0
        self.path = [list() for i in range(len(self.Js))]

    def illuminate(
        self, src: Union[TXAntenna, Scatterer], interaction: int = 0
    ):
        """
        Illuminate the faces on an object from a source antenna and compute the resulting surface currents.
        
        Parameters
        ----------
        src: TXAntenna | Scatterer
            source object
        interaction: int, default: 0
            interaction index to use as the source current on the source object. 

        Returns
        -------
        Js: np.ndarray
            n_cells x 3 array of the electric surface current densities on each face.
        Ms: np.ndarray
            n_cells x 3 array of the magnetic surface current densities on each face.
        r: float
            propagation distance from source to object (including reflection if image is True), in meters
        
        """

        if self.n_interactions == len(self.Js):
            raise RuntimeError(f"Already reached maximum number of interactions: {len(self.Js)}")

        eta0 = const.eta0
        lam0 = const.c0 / self.frequency
        beta = 2 * np.pi / lam0

        pos = np.average(self.cell_centers().points, axis=0)
            
        # center of each scatterer face, shape (n_cells, 3)
        obj_centers = self.cell_centers().points
        # unit normal of each scatterer face, pointing out of the surface, shape (n_cells, 3)
        obj_face_normals = self.cell_normals
        # vector from source location to scatterer
        obj_src_p = obj_centers - src.position
        # distance r from source to center of each face
        obj_src_r = np.linalg.norm(obj_src_p, axis=-1)
        # normalized vectors from source to each face (direction only)
        poynting_v = (obj_src_p) / obj_src_r[..., None]

        # maximum distance of any face from midpoint normalized by the wavelength
        obj_max_r = np.max(np.linalg.norm(obj_centers - pos, axis=1)) / lam0

        if self.small:
            # azimuth angle of each face center from the z axis (antenna boresight), positive towards +x, in degrees
            obj_az = np.rad2deg(np.arctan2(pos[0], pos[2]))
            # elevation angle of each face center above the xz plane, positive towards +y, in degrees.
            obj_el = np.rad2deg(np.arctan2(pos[1], pos[2]))

        else:
            # azimuth angle of each face center from the z axis (antenna boresight), positive towards +x, in degrees
            obj_az = np.rad2deg(np.arctan2(obj_src_p[:, 0], obj_src_p[:, 2]))
            # elevation angle of each face center above the xz plane, positive towards +y, in degrees.
            obj_el = np.rad2deg(np.arctan2(obj_src_p[:, 1], obj_src_p[:, 2]))

        # evaluate tx pattern at scatterer faces, remove frequency axis. Flattened list of gain values at each objec
        # face
        if isinstance(src, TXAntenna):
            gain_at_faces = src.sel(frequency=self.frequency).interpolate(az=obj_az, el=obj_el, flat=True)
            r_phs = np.sqrt(src.power * (2 * eta0 / (4 * np.pi * obj_src_r**2))) * np.exp(-1j * beta * obj_src_r)

            e_inc = gain_at_faces.squeeze("azel") * ldarray(r_phs, coords=dict(azel=range(len(obj_src_r))))
            # expand td_ns dimension
            e_inc = e_inc.expand(td_ns = 0)
        # if source is scatterer
        else:
            phi, theta = antennas.phitheta_azel(az=obj_az, el=obj_el, flat=True)
            re_inc = src.get_scattering_rE(theta=theta, phi=phi, interaction=interaction, flat=True)
            # TODO: check this is correct
            e_inc = re_inc * (np.exp(-1j * beta * obj_src_r) / (obj_src_r**2))

        # ensure polarization is in rectangular basis
        # TODO: move this into the init function of TXantnna and scatterer.
        e_inc = antennas.project_polarization(e_inc, "rectangular")

        # scale the incident e-field by the effective area of the face that is facing towards the source.
        # cell is facing the source if the dot product between the face normal and poynting vector
        eff_area = np.einsum("ij,ij->i", obj_face_normals, poynting_v)

        if self.spherical:
            # allow surface currents to wrap around to the non-illuminated side. Coefficients are fit to the Mie series
            # backscatter of a PEC sphere (ka = 0.1 to 60).
            ka = 2 * np.pi * obj_max_r
            # angle past the shadow boundary, 0 at the shadow boundary and pi/2 at the back of the object
            psi = np.arcsin(np.clip(eff_area, 0, 1))
            # low frequency (Rayleigh / first resonance) wrap around, uses the straight through incident phase
            wrap_lf = (1 + 2.046 * ka**0.843) * np.exp(-(ka / 1.268)**4.073)
            # creeping wave launched from the opposite shadow boundary, travels an arc of a(pi - psi) to reach the face.
            # The straight through incident phase (ka sin(psi)) is removed and replaced with the arc length phase.
            creep_amp = (
                (1 - np.exp(-(ka / 1.717)**8.316)) * 0.540 * ka**-2.206 * np.exp((0.846 - 2.008j) * ka**(1 / 3) + 3.864j)
            )
            creep = creep_amp * np.exp(-1j * ka * (np.pi - psi)) * np.exp(1j * ka * np.sin(psi))
            eff_area = np.where(eff_area > 0, (wrap_lf + creep) * eff_area, -eff_area)
        else:
            # allow currents on the non-illuminated side for very small objects, approximates Rayleigh scattering.
            eff_area = np.abs(np.where(eff_area > 0, np.exp(-1.6 * obj_max_r) * eff_area, eff_area))

        # the gain is related to the e-field strength by
        # G = (4pi / 2 eta0) (|rE|^2 / Pin)
        # E = sqrt(Pin G (2 eta0 / 4pi r^2))
        # the tx_patt is already complex voltage gain (sqrt(G))
        # E = g * sqrt(Pin (2 eta0 / 4pi r^2))
        
        e_inc = e_inc * eff_area
        # transpose to faces, polarization
        e_inc = e_inc.transpose((..., "polarization"))
        # remove unitary frequency dimension
        if "frequency" in e_inc.coords.keys():
            e_inc = e_inc.squeeze("frequency")

        # cross product with propagation direction vector to get incident h field, H = k^ x E / eta0
        h_inc = np.cross(poynting_v, e_inc) / eta0

        # physical optics electric surface current on the PEC scatterer, Js = n^ x H_inc on lit faces.
        js_at_faces = np.cross(obj_face_normals, h_inc)
        ms_at_faces = np.cross(obj_face_normals, e_inc)

        # distance from source to object center
        r = np.linalg.norm(self.position - src.position)
        # time delay in nanoseconds from source to scatterer center
        td_ns = (r / const.c0) * 1e9

        # create new interaction on the receiving object
        td_ns_base = e_inc.td_ns[0]
        self.Js[self.n_interactions] = js_at_faces
        self.Ms[self.n_interactions] = ms_at_faces
        self.Js.coords["td_ns"][self.n_interactions] = td_ns_base + td_ns
        self.Ms.coords["td_ns"][self.n_interactions] = td_ns_base + td_ns

        # append to the bounce path of the source and add new interaction path
        self.path[self.n_interactions] += src.path[interaction] + [self.name]

        self.n_interactions += 1

    def get_scattering_rE(
        self,
        theta: np.ndarray, 
        phi: np.ndarray, 
        n_threads: int = 8,
        flat: bool = False,
        interaction: int = None
    ) -> ldarray:
        """
        Compute far-field scattering pattern for the surface currents on an object.

        E-field values are returned for thetapol and phipol, with the  e^(-jBr) / r term omitted. To compute the true 
        field values at a distance r, multiply the result by e^(-jBr) / r. 

        Parameters
        ----------
        theta : np.ndarray | float
            spatial theta values in degrees. These are pair-wise points with phi and must have the same length.
        phi : np.ndarray | float
            spatial phi values in degrees. These are pair-wise points with phi and must have the same length.
        interaction: int, optional
            interaction index to get scattering data for. If not provided, patterns for all available interactions 
            on the object will be computed.

        Returns
        -------
        ldarray
            rE field values. labeled numpy array with dimensions (polarization, frequency, phitheta)
        """

        if interaction is None:
            interaction = np.arange(self.n_interactions)
        else:
            interaction = np.atleast_1d(interaction)

        if np.max(interaction) >= self.n_interactions or self.frequency is None:
            raise ValueError("Did not find surface current data.")
        
        frequency = np.atleast_1d(self.frequency)

        # form into meshgrid, then flatten
        if flat:
            theta_f, phi_f = theta.flatten(), phi.flatten()
        else:
            theta = np.unique(theta)
            phi = np.unique(phi)
            th_m, phi_m = np.meshgrid(theta, phi, indexing="ij")
            theta_f = th_m.flatten()
            phi_f = phi_m.flatten()

        if len(theta_f) != len(phi_f):
            raise ValueError("theta and phi vector must be equal length when flat=True.")

        cell_pos = np.array(self.cell_centers().points.T, order="C", dtype=np.float32)
        # compute pattern centered with the scatterer at the origin of the scatterer
        cell_pos -= np.average(cell_pos, axis=-1)[..., None]

        # area of each face
        sized = self.compute_cell_sizes(length=False, area=True, volume=False)
        cell_ds = np.array(sized.cell_data["Area"], order="C", dtype=np.float32)

        # max grid length for temporary working grid
        n_cells = int(self.n_cells)

        ff_data = dict(
            beta = np.array(2 * np.pi * frequency / const.c0, dtype=np.float32, order="C"),
            theta = np.array(np.deg2rad(theta_f), dtype=np.float32, order="C"),
            phi = np.array(np.deg2rad(phi_f), dtype=np.float32, order="C"),
            data = np.zeros((2, 1, len(theta_f)), dtype=np.complex64, order="C"),
            working_grid_cmplx = np.zeros((n_threads, n_cells), dtype=np.complex64, order="C"),
            working_grid_float = np.zeros((n_threads, n_cells), dtype=np.float32, order="C")
        )

        # transpose surface currents so shape is 3 x n_cell. Use currents for selected interaction index
        J_xyz = np.array(np.swapaxes(self.Js[interaction], -1, -2), order="C", dtype=np.complex64)
        M_xyz = np.array(np.swapaxes(self.Ms[interaction], -1, -2), order="C", dtype=np.complex64)

        snapshot_td = [self.Js.coords["td_ns"][i] for i in interaction]
        result = ldarray(
            np.zeros((len(interaction), 2, 1, len(theta_f)), dtype=np.complex64),
            coords=dict(
                td_ns=snapshot_td, polarization=["thetapol", "phipol"], frequency=frequency, phitheta=range(len(theta_f))
            ),
            attrs=dict(theta=theta_f, phi=phi_f)
        )

        # compute far-field for each interaction
        for i, s in enumerate(interaction):
            ff_data["data"][:] = 0
            core.core_func.nf2ff_flat(J_xyz[i], M_xyz[i], cell_pos, cell_ds, ff_data, n_threads)

            result[i] = ff_data["data"].copy()

        # reshape into theta/phi
        if not flat:
            result = result.reshape_axis(phitheta=dict(phi=phi, theta=theta))

        return result


class Scene():

    def __init__(
        self, 
        rx_antenna: RXAntenna, 
        tx_antenna: TXAntenna, 
        frequency: float, 
        objects: List[Scatterer] = list(),
        ground_plane: bool = False
    ):
        """
        
        """
        self.rx_ant = rx_antenna

        # include image source if there is a ground plane present
        if ground_plane:
            self.tx_ant = [tx_antenna, tx_antenna.get_image()]
        else:
            self.tx_ant = [tx_antenna]

        self.frequency = frequency

        if isinstance(objects, Scatterer):
            objects = [objects]

        self.objects = {obj.name: obj for obj in objects}

        # current time of all objects
        self.time = 0

        # check for duplicate names
        if len(self.objects) < len(objects):
            raise ValueError("Objects must have unique names.")


    def illuminate(self, time: float = 0, n_interactions: int = 0):
        """
        Illuminate all objects in the scene from the TX antenna.

        Parameters
        ----------
        time: float, default: 0
            time at which to compute the channel model. Objects will be moved in the scene to match the given time
            using their velocity vectors. 
        n_interactions: int, default: 0
            number of allowed interactions (or bounces) allowed between objects before truncating the simulation.
            Default is 0, which computes the path between the source and the objects only, with no interactions between
            objects.
        """

        n_interactions_w_tx = n_interactions + len(self.tx_ant)
        self.time = time

        # TODO: use dot product of position vectors to mask faces that are blocked, 
        # do this during the transmit step first, then work on interactions
        for obj in self.objects.values():
            # set all objects to base position (time zero)
            obj.move_to_time(time)

            obj.set_max_interactions(n_interactions_w_tx)
            obj.set_frequency(self.frequency)

            # illuminate objects from the source antennas
            for src in self.tx_ant:
                obj.illuminate(src)

        # objects that can act as a source
        obj_sources = [obj_src for obj_src in self.objects.values() if obj_src.use_as_source]

        # Propagate fields from source objects to the other objects in the scene. 
        # The number of interactions on each object. does not include transmit source
        for n in range(n_interactions):
            for obj_src in obj_sources:
                # objects that have interaction slots open
                obj_open_slots = [obj for obj in self.objects.values() if obj.n_interactions < n_interactions_w_tx and obj is not obj_src]

                for obj in obj_open_slots:
                    obj.illuminate(obj_src, interaction=n)


    def receive_from_scatterer(self, obj: str):
        """
        Compute complex e-field values returned from a single object in the scene.s
        """
        return self.rx_ant.receive_from_scatterer(self.objects[obj])


    def receive(self, polarization: str = None):
        """
        Compute complex e-field values returned from all objects in the scene. 
        """

        if any([obj.frequency is None for obj in self.objects.values()]):
            raise RuntimeError("Scene must be illuminated before receive() can be called.")

        e_at_rx = []
        # propagate scattering fields back to the receiver
        for i, obj in enumerate(self.objects.values() ):
            # propagate the scattered fields back to the RX antennas
            e_at_rx += [self.rx_ant.receive_from_scatterer(obj, polarization).transpose(("td_ns", ...))]

        # concatenate interactions from all objects
        cat_dim = "td_ns"
        cat_data = np.concatenate(e_at_rx, axis=0)
        cat_coords = np.round(np.concatenate([e.coords[cat_dim] for e in e_at_rx]), decimals=6)

        # Find unique values and the "inverse", which is a list of indices of the first value
        # in the list it is equal to.
        unique_coords, inverse, counts = np.unique(
            cat_coords, return_inverse=True, return_counts=True
        )
        
        # sum rows with the same time delay
        summed = np.zeros((len(unique_coords),)+ cat_data.shape[1:], dtype=e_at_rx[0].dtype)
        np.add.at(summed, inverse, cat_data)

        channel_model = ldarray(
            summed,
            coords = {cat_dim: unique_coords, **{k: v for k, v in tuple(e_at_rx[0].coords.items())[1:]}},
            attrs = dict(time=self.time)
        )

        return channel_model
                

    def rcs(
        self,
        obj: Scatterer,
        pol_basis: str = "spherical"
    ):
        """
        Compute RCS of scatterer illuminated by the TX antenna in the scene.

        Parameters
        ----------
        obj: pv.PolyData
            pyvista object with n_cells, cell sizes must be sufficiently small (around 1/10th of wavelength) for good 
            results.
        src_pos: tuple
            3-tuple of xyz position of source antenna, in meters
        src_pwr: float
            input power to tx antenna, in watts.
        e_rx: np.ndarray
            e-field at RX antenna, in rectangular polarization.
        frequency: float, list
            frequency values to compute surface currents for, in Hz. 
        tx_patt: ldarray
            labeled array in rectangular polarization basis of the tx antenna. Coordinate frame must be az/el.
        rx_patt: ldarray
            labeled array in rectangular polarization basis of the rx antenna. Coordinate frame must be az/el.

        Returns
        -------
        rcs: ldarray
            RCS values in rectangular polarization basis
        """
        lam0 = const.c0 / self.frequency

        # use first antenna for the gain value in the direction of the scatterer. If there is a second
        # antenna, assumes it is an image.
        tx_ant = self.tx_ant[0]

        # obj positions as if the tx antenna was at the origin
        obj_mid_p = obj.position - tx_ant.position

        # impose surface currents on scatterer from sources
        obj.set_frequency(self.frequency)
        for src in self.tx_ant:
            obj.illuminate(src)

        # received power at rx antennas
        e_rx = self.rx_ant.receive_from_scatterer(obj)

        # convert to desired polarization.
        e_rx = antennas.project_polarization(e_rx, pol_basis)

        # solve radar equation for radar cross section
        #  {P_{r}={{P_{t}G_{t}} \over {4\pi r^{2}}}\sigma {{1} \over {4\pi r^{2}}}A_{\mathrm {eff} }}
        # power received
        pwr_rx = np.abs(e_rx)**2

        # azimuth and elevation angle object is at from antenna position
        tx_obj_r = np.linalg.norm(obj_mid_p)
        tx_obj_v = obj_mid_p / tx_obj_r
        tx_az, tx_el = antennas.azel_uvw(*tx_obj_v, flat=True)
        # tx antenna gain pointing towards object
        tx_gain_v = tx_ant.sel(frequency=self.frequency).interpolate(az=tx_az, el=tx_el, flat=True)
        # project to desired basis
        tx_gain_v = antennas.project_polarization(tx_gain_v, pol_basis)

        # gain of rx pattern at incident direction from scatterer
        rx_gain_v = self.rx_ant.sel(frequency=self.frequency).interpolate(az=tx_az, el=tx_el, flat=True)
        rx_gain_v = antennas.project_polarization(rx_gain_v, pol_basis)

        # radar range equation for each polarization
        eff_area_rx = np.abs(rx_gain_v) * np.sqrt(lam0**2 / (4 * np.pi))

        # compute rcs for all combinations of rx/tx polarizations in the basis
        pwr_rx = pwr_rx.rename(polarization="rx_polarization")
        eff_area_rx = eff_area_rx.rename(polarization="rx_polarization")
        tx_gain_v = tx_gain_v.rename(polarization="tx_polarization")
        sig_rcs = (pwr_rx / (tx_ant.power * np.abs(tx_gain_v)**2 * eff_area_rx**2)) * ((4 * np.pi * tx_obj_r**2)**2) 

        return sig_rcs

    def _default_tx_render(self):

        tx_x, tx_y, tx_z = (0, 0, 0)
        w, wz = 0.1, 0.3
        tx_ant = pv.Pyramid(
            ((tx_x- w, tx_y- w, tx_z+wz), (tx_x- w, tx_y+ w, tx_z+wz), (tx_x+ w, tx_y+ w, tx_z+wz), (tx_x+ w, tx_y- w, tx_z+wz),
            (tx_x, tx_y, tx_z))
        )

        return tx_ant

    def render(
        self, 
        interaction: int = None, 
        cpos: pv.CameraPosition = None, 
        tx_render: pv.PolyData = None, 
        scalars="Js", 
        polarization=None,
        cmap="nipy_spectral",
        clim: tuple = None
    ):
        """
        Render the objects in the scene. Distances are not to scale.
        """

        plotter = pv.Plotter()

        # add antenna rendering for transmitter
        if tx_render is None:
            tx_render = self._default_tx_render()

        tx_render.points += self.tx_ant[0].position
        plotter.add_mesh(tx_render, color="tan")

        # maximum distance of any object in each axis
        max_obj_p = np.max(np.abs([obj.position for obj in self.objects.values()]), axis=0)

        plt_bounds = np.array((5, 5, 5))

        scale_factor = plt_bounds / max_obj_p
        # draw objects
        for name, obj in self.objects.items():
            # scale object position so entire scene can be viewed easily
            
            obj_center_plot = obj.position * scale_factor

            obj_center_plot[2] = np.clip(obj_center_plot[2], 0.5, 5)
        
            # move obj to scaled position
            obj_plot = pv.PolyData(obj).copy()
            obj_plot.points -= (obj.position - obj_center_plot)

            pos_label = "Position: (" + ", ".join([f"{p:.1f}" for p in obj.position]) + ")"
            v_label = "Velocity: (" + ", ".join([f"{v:.1f}" for v in obj.velocity]) + ")"
    
            # show speed and range
            plotter.add_point_labels(
                [obj_center_plot],
                [name + "\n" + pos_label + "\n" + v_label],
                font_size=12,
                point_size=0,
                shape=None,
                always_visible=True
            )

            if interaction is not None:
                if polarization is not None:

                    Ms_pol = obj.Ms[interaction].sel(polarization=polarization)
                    Js_pol = obj.Js[interaction].sel(polarization=polarization)

                else:
                    Ms_pol = np.linalg.norm(obj.Ms[interaction], axis=-1)
                    Js_pol = np.linalg.norm(obj.Js[interaction], axis=-1)
   
                obj_plot.cell_data["Ms"] = conv.db20_lin(Ms_pol) 
                obj_plot.cell_data["Js"] = conv.db20_lin(Js_pol) 
                obj_plot.cell_data["Ms_deg"] = np.angle(Ms_pol, deg=True) 
                obj_plot.cell_data["Js_deg"] = np.angle(Js_pol, deg=True) 

                plotter.add_mesh(obj_plot, cmap=cmap, scalars=scalars, clim=clim, opacity=1)

            else:
                plotter.add_mesh(obj_plot, color="grey")

        # add ground plane
        if len(self.tx_ant) > 1:
            gnd = pv.Rectangle(((-5, 0, 0), (5, 0, 0), (5, 0, 8)))
            gnd = gnd.triangulate().subdivide_adaptive(max_edge_len=0.01, max_n_passes=6)

            gnd.cell_data["values"] = np.random.normal(0, 1, gnd.n_faces)
            plotter.add_mesh(gnd,  color="green", opacity=0.5, scalars="values", show_scalar_bar=False, cmap="grey")

        cpos = pv.CameraPosition(
            (-7.3, 3, -11.2), (0, 3, 3.8), (0, 1, 0)
        )
        plotter.camera_position = cpos
        plotter.add_axes()

        return plotter