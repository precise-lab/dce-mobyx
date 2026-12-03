"""Optical and functional property maps on the phantom mesh (DOLFINx port).

Port of ``moby/femPhantom.py``.  The physics is unchanged; the differences are
mechanical:

* ``dolfin.assemble_system`` is replaced by separate matrix/vector assembly --
  there are no Dirichlet conditions anywhere here, so the two agree.
* ``hippylib.PETScKrylovSolver`` is replaced by :class:`mobyx.KrylovSolver`.
* The DG0 mass matrix is *diagonal* (entry ``i`` is the volume of cell ``i``),
  so the legacy ``solve(M_DG0, out, b, 'cg', 'jacobi')`` is carried out by
  division instead.  That is exact, not an approximation: CG with a Jacobi
  preconditioner converges on a diagonal system in a single iteration to the
  same answer.
"""

import csv
import sys

import ufl
from dolfinx import fem, la
from mpi4py import MPI
from petsc4py import PETSc

from .chromophore_decomposition import Chromophore, ChromophoreDecomposition
from .petsc_utils import KrylovSolver
from .pkModel import PKModel
from .tissue_composition import TissueComposition

__all__ = ["FEMPhantom"]


class FEMPhantom:
    """Assembles absorption/scattering maps for the MOBY phantom.

    Parameters
    ----------
    Vh_DG0
        Piecewise-constant space carrying the optical property maps.
    Vh_CG1
        Continuous linear space used for the oxygen-saturation field.
    cell_labels
        :class:`dolfinx.mesh.MeshTags` over cells, tagging each cell with its
        tissue label.
    tissue_composition, chromophore_decomposition, pk_model
        Property providers, unchanged from the legacy package.
    solver_rtol
        Relative tolerance for the oxygen-saturation solve.  The legacy code
        left this at PETSc's default of ``1e-5``; ``1e-9`` here is a tighter
        default, cheap for this small symmetric problem.
    """

    def __init__(
        self,
        Vh_DG0,
        Vh_CG1,
        cell_labels,
        tissue_composition: TissueComposition,
        chromophore_decomposition: ChromophoreDecomposition,
        pk_model: PKModel,
        solver_rtol: float = 1e-9,
    ):
        self.solver_rtol = solver_rtol
        self.Vh_DG0 = Vh_DG0
        self.Vh_CG1 = Vh_CG1
        self.cell_labels = cell_labels
        self.mesh = Vh_DG0.mesh
        self.comm = self.mesh.comm
        self.tissueComposition = tissue_composition
        self.chromophoreDecomposition = chromophore_decomposition
        self.pkModel = pk_model

        # Used chromophores
        self.chromophore_list = [
            Chromophore.HB,
            Chromophore.HBO2,
            Chromophore.WATER,
            Chromophore.CA,
        ]

        # Subdomain measure driven by the cell tags
        self.dx = ufl.Measure("dx", domain=self.mesh, subdomain_data=self.cell_labels)

        one = fem.Constant(self.mesh, PETSc.ScalarType(1.0))
        labels = self.tissueComposition.tissue2label
        self.vols = [
            self.comm.allreduce(
                fem.assemble_scalar(fem.form(one * self.dx(labels[key]))), op=MPI.SUM
            )
            for key in labels.keys()
        ]

        # The DG0 mass matrix is diagonal: its entries are the cell volumes.
        test_DG = ufl.TestFunction(self.Vh_DG0)
        self._cell_volumes = self._assemble(one * test_DG * self.dx)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _assemble(self, form):
        """Assemble a linear form into a ghost-reduced numpy array."""
        b = fem.assemble_vector(fem.form(form))
        b.scatter_reverse(la.InsertMode.add)
        b.scatter_forward()
        return b.array

    def _project_DG0(self, form, name):
        """L2-project a form onto DG0 by dividing by the cell volumes."""
        out = fem.Function(self.Vh_DG0, name=name)
        out.x.array[:] = self._assemble(form) / self._cell_volumes
        out.x.scatter_forward()
        return out

    def _labelled_terms(self, term_fn):
        """Sum ``term_fn(key) * dx(label)`` over tissues present in the mesh."""
        labels = self.tissueComposition.tissue2label
        total = None
        for key, vol in zip(labels.keys(), self.vols):
            if vol <= 0:
                continue
            term = term_fn(key)
            if term is None:
                continue
            contribution = term * self.dx(labels[key])
            total = contribution if total is None else total + contribution
        return total

    # ------------------------------------------------------------------
    # property maps
    # ------------------------------------------------------------------
    def compute_oxygen_saturation(self, tissue_oxygen_saturation: dict):
        """Solve a lightly-diffused interpolation of per-tissue sO2 values."""
        labels = self.tissueComposition.tissue2label
        sO2diff = fem.Constant(self.mesh, PETSc.ScalarType(1e-4))

        uh, vh = ufl.TrialFunction(self.Vh_CG1), ufl.TestFunction(self.Vh_CG1)
        a = sO2diff * ufl.inner(ufl.grad(uh), ufl.grad(vh)) * self.dx
        L = None

        for tissue, sat in tissue_oxygen_saturation.items():
            label = labels[tissue]
            a += uh * vh * self.dx(label)
            sat_c = fem.Constant(self.mesh, PETSc.ScalarType(float(sat)))
            term = sat_c * vh * self.dx(label)
            L = term if L is None else L + term

        if L is None:
            raise ValueError("compute_oxygen_saturation: empty saturation map")

        A = fem.petsc.assemble_matrix(fem.form(a))
        A.assemble()
        b = fem.petsc.assemble_vector(fem.form(L))
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

        out = fem.Function(self.Vh_CG1, name="Saturation")
        solver = KrylovSolver(self.comm, "cg", "hypre_amg", rtol=self.solver_rtol)
        solver.set_operator(A)
        solver.solve(out.x.petsc_vec, b)
        reason = solver.converged_reason

        if reason < 0:
            if self.comm.rank == 0:
                print(
                    "femPhantom.compute_oxygen_saturation: Solver failed to "
                    f"converge! PETSc Reason code: {reason}"
                )
            sys.exit(reason)

        out.x.scatter_forward()

        A.destroy()
        b.destroy()
        solver.destroy()

        return out

    def compute_mu_sp(self, wavelength):
        """Reduced scattering coefficient at ``wavelength``."""
        labels = self.tissueComposition.tissue2label
        test = ufl.TestFunction(self.Vh_DG0)

        def term(key):
            mu_sp_tissue = self.tissueComposition.getReducedScattering(
                labels[key], wavelength
            )
            return fem.Constant(self.mesh, PETSc.ScalarType(mu_sp_tissue)) * test

        return self._project_DG0(self._labelled_terms(term), "mu_sp")

    def compute_mu_a(self, wavelength, time, sO2):
        """Absorption coefficient at ``wavelength`` and ``time``.

        ``sO2`` is the oxygen-saturation field from
        :meth:`compute_oxygen_saturation`.
        """
        labels = self.tissueComposition.tissue2label
        test = ufl.TestFunction(self.Vh_DG0)

        ca_aif, ca_viabletumor_perf, ca_core_perf, ca_liver_perf = self.pkModel(time)
        pure_mu_a = self.chromophoreDecomposition.get_pure_mu_a(
            wavelength, self.chromophore_list
        )

        def term(key):
            label = labels[key]
            f_b = self.tissueComposition.getVolumeFraction(label, "blood")
            f_w = self.tissueComposition.getVolumeFraction(label, "water")
            f_ca = f_b * ca_aif
            if key == "tumor":
                f_ca += (1.0 - f_b) * ca_viabletumor_perf
            if key == "tumor_core":
                f_ca += (1.0 - f_b) * ca_core_perf
            if key == "liver":
                f_ca += (1.0 - f_b) * ca_liver_perf

            s_coeff = (pure_mu_a[Chromophore.HBO2] - pure_mu_a[Chromophore.HB]) * f_b
            c_coeff = (
                pure_mu_a[Chromophore.HB] * f_b
                + pure_mu_a[Chromophore.WATER] * f_w
                + pure_mu_a[Chromophore.CA] * f_ca
            )
            s_c = fem.Constant(self.mesh, PETSc.ScalarType(float(s_coeff)))
            c_c = fem.Constant(self.mesh, PETSc.ScalarType(float(c_coeff)))
            return (s_c * sO2 + c_c) * test

        return self._project_DG0(self._labelled_terms(term), "mu_a")

    def computeIndicatorFunction(self, key):
        """Characteristic function of the tissue ``key``, as a DG0 field."""
        labels = self.tissueComposition.tissue2label
        test = ufl.TestFunction(self.Vh_DG0)
        return self._project_DG0(test * self.dx(labels[key]), "indicator_" + key)

    def dumpTissueVolumes(self, fname):
        """Write per-tissue volumes to CSV (rank 0 only)."""
        if self.comm.rank != 0:
            return

        labels = self.tissueComposition.tissue2label
        fieldnames = ["tissue", "label", "volume"]
        with open(fname, "w") as fid:
            writer = csv.DictWriter(fid, fieldnames=fieldnames)
            writer.writeheader()
            rows = [
                {"tissue": key, "label": labels[key], "volume": vol}
                for key, vol in zip(labels.keys(), self.vols)
            ]
            writer.writerows(rows)
