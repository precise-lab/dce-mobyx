"""Respiratory/cardiac mesh deformation (DOLFINx port).

Port of ``moby/meshMover.py``.  The displacement field stored on a Cartesian
grid is interpolated onto the mesh, smoothed by a linear-elasticity-like
extension problem, and used to move the mesh nodes.

Porting notes
-------------
* ``hippylib.NumpyVectorExpression3D`` / ``NumpyScalarExpression3D`` are
  replaced by :func:`mobyx.numpy2fem.trilinear_sampler`.
* ``dolfin.ALE.move`` has no DOLFINx counterpart.  DOLFINx stores mesh node
  coordinates in the writable array ``mesh.geometry.x``, and for the affine P1
  meshes used here the dofs of a ``("Lagrange", 1, (gdim,))`` space are laid out
  in exactly that order, so moving the mesh is a direct array update.  The
  layout is asserted rather than assumed.
* ``mesh.coordinates()[:] = orig_coords`` becomes a restore from a saved copy of
  ``mesh.geometry.x``, preserving the legacy semantics that each ``move`` is
  measured from the *undeformed* configuration, not accumulated.
"""

import h5py
import numpy as np
import scipy.ndimage
import ufl
from dolfinx import fem, la
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

from .numpy2fem import trilinear_sampler
from .petsc_utils import KrylovSolver

__all__ = ["MeshMover"]


class MeshMover:
    """Deforms a mesh according to a gridded motion field.

    Parameters
    ----------
    msh
        The DOLFINx mesh to deform, modified in place.
    fname
        HDF5 file holding the ``motion`` and ``interpolated`` datasets.
    verbose
        Print the largest nodal displacement on each move.
    """

    def __init__(self, msh, fname, verbose=False):
        self.mesh = msh
        self.comm = msh.comm
        self.gdim = msh.geometry.dim
        self.orig_coords = np.copy(msh.geometry.x)
        self.fname = fname
        self.verbose = verbose

        self.ref_Vh = fem.functionspace(msh, ("Lagrange", 1, (self.gdim,)))
        self.vDG0 = fem.functionspace(msh, ("DG", 0, (self.gdim,)))
        self.ref_Vh_scalar = fem.functionspace(msh, ("DG", 0))

        n_nodes = msh.geometry.x.shape[0]
        n_dofs = self.ref_Vh.dofmap.index_map.size_local + self.ref_Vh.dofmap.index_map.num_ghosts
        if n_dofs != n_nodes:
            raise RuntimeError(
                "MeshMover requires a P1 mesh whose vector CG1 dofs match the "
                f"geometry nodes ({n_dofs} dofs vs {n_nodes} nodes)."
            )

        self._dt = None
        self._spacing = None
        self._nframes = None

    # ------------------------------------------------------------------
    # metadata
    # ------------------------------------------------------------------
    def _fetch_attrs(self):
        with h5py.File(self.fname, "r") as fid:
            dset = fid["motion"]
            self._dt = dset.attrs["dt"]
            self._spacing = dset.attrs["spacing"]
            _, _, _, _, self._nframes = dset.shape

    @property
    def dt(self):
        if self._dt is None:
            self._fetch_attrs()
        return self._dt

    @property
    def nframes(self):
        if self._nframes is None:
            self._fetch_attrs()
        return self._nframes

    @property
    def spacing(self):
        if self._spacing is None:
            self._fetch_attrs()
        return self._spacing

    # ------------------------------------------------------------------
    # gridded data -> finite element fields
    # ------------------------------------------------------------------
    def get_imposed(self, time):
        """Indicator of voxels where the motion field is prescribed, on DG0."""
        dt = self.dt
        h = self.spacing
        nframes = self.nframes
        iframe = int(np.floor(time / dt)) % nframes

        with h5py.File(self.fname, "r") as fid:
            interp_array = fid["interpolated"][:, :, :, iframe]

        imposed_array = (interp_array == 0).astype(np.float64)

        imposed = fem.Function(self.ref_Vh_scalar, name="Imposed")
        imposed.interpolate(trilinear_sampler(imposed_array, h[:3]))
        imposed.x.scatter_forward()
        return imposed

    def get_disp_array(self, time, n_smooth=0):
        """Read, and optionally smooth, the gridded displacement for ``time``."""
        with h5py.File(self.fname, "r") as fid:
            dset = fid["motion"]
            dt = dset.attrs["dt"]

            _, _, _, ncomp, nframes = dset.shape
            assert ncomp == 3
            iframe = int(np.floor(time / dt)) % nframes

            disp_array = dset[:, :, :, :, iframe]
            interp_array = fid["interpolated"][:, :, :, iframe]

        imposed_array = interp_array == 0
        requested_shape = interp_array.shape + (ncomp,)
        imposed_array = np.broadcast_to(
            imposed_array[:, :, :, np.newaxis], requested_shape
        )

        for _ in range(n_smooth):
            disp_array_new = scipy.ndimage.uniform_filter(disp_array, size=[3, 3, 3, 1])
            disp_array_new[imposed_array] = disp_array[imposed_array]
            disp_array = disp_array_new

        return disp_array

    def get_displacement(self, time, Vh=None, n_smoothing_steps=1):
        """Interpolate the gridded displacement onto ``Vh`` (default: vector CG1)."""
        if Vh is None:
            Vh = self.ref_Vh

        disp_array = self.get_disp_array(time, n_smoothing_steps)
        h = self.spacing

        d = fem.Function(Vh, name="Displacement")
        d.interpolate(trilinear_sampler(disp_array, h[:3], ncomp=3))
        d.x.scatter_forward()
        return d

    # ------------------------------------------------------------------
    # displacement extension problems
    # ------------------------------------------------------------------
    def _solve_extension(self, a, L):
        """Solve the (symmetric, BC-free) extension problem for a displacement."""
        A = fem_petsc.assemble_matrix(fem.form(a))
        A.assemble()
        b = fem_petsc.assemble_vector(fem.form(L))
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

        disp = fem.Function(self.ref_Vh, name="Displacement")
        solver = KrylovSolver(self.comm, "cg", "petsc_amg")
        solver.set_operator(A)
        solver.solve(disp.x.petsc_vec, b)
        disp.x.scatter_forward()

        reason = solver.converged_reason
        if reason < 0 and self.comm.rank == 0:
            print(
                f"MeshMover: displacement solve did not converge, PETSc reason {reason}"
            )

        A.destroy()
        b.destroy()
        solver.destroy()
        return disp

    def compute_displacement(self, time):
        """Extend the imposed displacement using the ``interpolated`` mask."""
        imposed = self.get_imposed(time)
        disp_DG0 = self.get_displacement(time, self.vDG0, n_smoothing_steps=3)

        uh, vh = ufl.TrialFunction(self.ref_Vh), ufl.TestFunction(self.ref_Vh)
        ten = fem.Constant(self.mesh, PETSc.ScalarType(10.0))

        a = (
            ufl.inner(ufl.sym(ufl.grad(uh)), ufl.sym(ufl.grad(vh))) * ufl.dx
            + ufl.inner(ufl.div(uh), ufl.div(vh)) * ufl.dx
            + ufl.inner(uh, vh) * ten * imposed * ufl.dx
        )
        L = ufl.inner(disp_DG0, vh) * ten * imposed * ufl.dx

        return self._solve_extension(a, L)

    def compute_displacement2(self, time, dx):
        """Extend the imposed displacement using tissue labels instead of a mask.

        ``dx`` must be a ``ufl.Measure`` carrying the cell labels as
        ``subdomain_data``.
        """
        disp_DG0 = self.get_displacement(time, self.vDG0, n_smoothing_steps=3)

        # lung, airway, liver, gall_bladder, spleen, kidney, st_wall, st_cnts, rib
        # (the legacy comment also listed "spine" here, but 94/spine is in
        #  ids_still below -- the comment had ten names for nine ids.)
        ids = [22, 23, 29, 30, 37, 34, 31, 32, 82]
        # spine, femur
        ids_still = [94, 88]

        uh, vh = ufl.TrialFunction(self.ref_Vh), ufl.TestFunction(self.ref_Vh)
        ten = fem.Constant(self.mesh, PETSc.ScalarType(10.0))

        a = (
            ufl.inner(ufl.sym(ufl.grad(uh)), ufl.sym(ufl.grad(vh))) * dx
            + ufl.inner(ufl.div(uh), ufl.div(vh)) * dx
        )
        # The legacy code seeded this form with inner(disp, vh)*10*dx where disp
        # was the still-zero solution function, contributing nothing; the sum
        # below starts from the first labelled term instead.
        L = None
        for id_ in ids:
            a += ufl.inner(uh, vh) * ten * dx(id_)
            term = ufl.inner(disp_DG0, vh) * ten * dx(id_)
            L = term if L is None else L + term

        for id_ in ids_still:
            a += ufl.inner(uh, vh) * ten * dx(id_)

        return self._solve_extension(a, L)

    # ------------------------------------------------------------------
    # moving the mesh
    # ------------------------------------------------------------------
    def _apply(self, d):
        """Move the mesh to ``orig_coords + d``, then report the cell volumes."""
        if self.verbose:
            d_np = np.abs(d.x.array.reshape(-1, self.gdim))
            nd_np = np.sqrt(np.sum(d_np * d_np, axis=1))
            local_max = np.concatenate(
                ([nd_np.max() if nd_np.size else 0.0], d_np.max(axis=0) if d_np.size else np.zeros(self.gdim))
            )
            global_max = np.empty_like(local_max)
            self.comm.Allreduce(local_max, global_max, op=MPI.MAX)
            if self.comm.rank == 0:
                print("--> ", global_max[0], " ", *[f"{v} " for v in global_max[1:]])

        disp_nodes = d.x.array.reshape(-1, self.gdim)
        self.mesh.geometry.x[:, : self.gdim] = (
            self.orig_coords[:, : self.gdim] + disp_nodes
        )

        DG0 = fem.functionspace(self.mesh, ("DG", 0))
        test = ufl.TestFunction(DG0)
        vol = fem.assemble_vector(fem.form(test * ufl.dx))
        vol.scatter_reverse(la.InsertMode.add)
        n_owned = DG0.dofmap.index_map.size_local
        owned = vol.array[:n_owned]

        vmin = self.comm.allreduce(owned.min() if owned.size else np.inf, op=MPI.MIN)
        vmax = self.comm.allreduce(owned.max() if owned.size else -np.inf, op=MPI.MAX)
        if self.comm.rank == 0:
            print(vmin, " ", vmax)

    def move(self, time):
        """Move the mesh using the mask-based displacement extension."""
        self._apply(self.compute_displacement(time))

    def move2(self, time, dx):
        """Move the mesh using the label-based displacement extension."""
        self._apply(self.compute_displacement2(time, dx))

    def reset(self):
        """Restore the undeformed configuration."""
        self.mesh.geometry.x[:] = self.orig_coords
