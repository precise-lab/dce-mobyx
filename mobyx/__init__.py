"""mobyx -- DOLFINx/FEniCSx port of the ``moby`` package.

Same API as the legacy ``moby`` package built on FEniCS 2019.1 + hIPPYlib, with
the pieces that have no DOLFINx counterpart reimplemented:

* ``source.cpp`` (JIT-compiled ``dolfin::Expression`` subclasses) is now pure
  UFL -- see :mod:`mobyx.source`.
* ``hippylib``'s compiled numpy<->FEM transfer helpers are now vectorised NumPy
  -- see :mod:`mobyx.numpy2fem`.
* ``hippylib.PETScKrylovSolver`` is now a thin ``petsc4py`` wrapper -- see
  :mod:`mobyx.petsc_utils`.

See ``mobyx/README.md`` for the behavioural differences worth knowing about
before comparing output against the legacy pipeline.
"""

from .tissue_composition import TissueComposition
from .pkModel import PKModel, AIF
from .chromophore_decomposition import ChromophoreDecomposition, Chromophore

from .femPhantom import FEMPhantom
from .source import (
    ConeBeam,
    SlitBeam,
    SlitGaussianBeam,
    SlitDivergentBeam,
    BoundaryQ0Source,
)
from .cartesianGridResampler import CartesianGridResampler, cartesian_grid_resample
from .meshMover import MeshMover

# DOLFINx-specific utilities with no legacy equivalent
from .numpy2fem import trilinear_sampler, numpy2MeshTags
from .boundary import fresnel_reflectance, effective_reflection, robin_coefficient
from .petsc_utils import KrylovSolver

__all__ = [
    "TissueComposition",
    "PKModel",
    "AIF",
    "ChromophoreDecomposition",
    "Chromophore",
    "FEMPhantom",
    "ConeBeam",
    "SlitBeam",
    "SlitGaussianBeam",
    "SlitDivergentBeam",
    "BoundaryQ0Source",
    "CartesianGridResampler",
    "MeshMover",
    "trilinear_sampler",
    "numpy2MeshTags",
    "KrylovSolver",
    "fresnel_reflectance",
    "effective_reflection",
    "robin_coefficient",
]
