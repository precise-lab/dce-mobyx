"""Thin petsc4py helpers standing in for legacy ``dolfin``/``hippylib`` utilities.

``hippylib.PETScKrylovSolver`` has no ``hippylibX`` counterpart -- in DOLFINx one
drives ``petsc4py``'s ``KSP`` directly.  :class:`KrylovSolver` keeps the handful
of call sites in this package readable and preserves the legacy preconditioner
spellings (``"hypre_amg"``, ``"petsc_amg"``, ``"jacobi"``) used by ``moby``.
"""

from petsc4py import PETSc

__all__ = ["KrylovSolver"]


#: Legacy ``dolfin`` preconditioner names -> (PETSc PC type, extra options).
_PC_ALIASES = {
    "hypre_amg": ("hypre", {"pc_hypre_type": "boomeramg"}),
    "amg": ("hypre", {"pc_hypre_type": "boomeramg"}),
    "petsc_amg": ("gamg", {}),
    "jacobi": ("jacobi", {}),
    "sor": ("sor", {}),
    "ilu": ("ilu", {}),
    "none": ("none", {}),
}


class KrylovSolver:
    """A ``PETSc.KSP`` with the ergonomics of ``hippylib.PETScKrylovSolver``.

    Parameters
    ----------
    comm
        MPI communicator.
    method
        Krylov method, e.g. ``"cg"``, ``"gmres"``.
    preconditioner
        PETSc PC type, or one of the legacy ``dolfin`` aliases in
        :data:`_PC_ALIASES`.
    rtol, atol, max_it
        Convergence controls.
    error_on_nonconvergence
        When ``True``, :meth:`solve` raises on divergence.  When ``False``
        (the default, matching how ``moby`` configured its solvers) the caller
        is expected to inspect :attr:`converged_reason`.
    """

    def __init__(
        self,
        comm,
        method="cg",
        preconditioner="hypre_amg",
        rtol=1e-9,
        atol=1e-12,
        max_it=1000,
        error_on_nonconvergence=False,
    ):
        pc_type, pc_opts = _PC_ALIASES.get(preconditioner, (preconditioner, {}))

        self.ksp = PETSc.KSP().create(comm)
        self.ksp.setType(method)
        self.ksp.setTolerances(rtol=rtol, atol=atol, max_it=max_it)
        self.ksp.setNormType(PETSc.KSP.NormType.NORM_PRECONDITIONED)

        pc = self.ksp.getPC()
        pc.setType(pc_type)
        if pc_opts:
            opts = PETSc.Options()
            prefix = f"mobyx_{id(self)}_"
            self.ksp.setOptionsPrefix(prefix)
            for key, val in pc_opts.items():
                opts[f"{prefix}{key}"] = val
            self.ksp.setFromOptions()

        self.error_on_nonconvergence = error_on_nonconvergence

    def set_operator(self, A):
        self.ksp.setOperators(A)
        return self

    def solve(self, x, b):
        """Solve ``A x = b``; ``x`` and ``b`` are ``PETSc.Vec``."""
        self.ksp.solve(b, x)
        x.ghostUpdate(
            addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
        )
        if self.error_on_nonconvergence and self.converged_reason < 0:
            raise RuntimeError(
                f"KSP failed to converge, PETSc reason {self.converged_reason}"
            )
        return self.its

    @property
    def converged_reason(self):
        return self.ksp.getConvergedReason()

    @property
    def its(self):
        return self.ksp.getIterationNumber()

    def destroy(self):
        self.ksp.destroy()
