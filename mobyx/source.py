"""Light sources and the boundary influx they induce, as UFL expressions.

This is the DOLFINx port of ``moby/source.cpp``.  The legacy package shipped a
pybind11 module that was JIT-compiled through ``dolfin.compile_cpp_code`` and
exposed ``dolfin::Expression`` subclasses; DOLFINx has no ``Expression`` class
to subclass, so the sources are expressed symbolically instead.  Nothing is
compiled by this module -- FFCx folds the expressions into the generated
integration kernels.

The beams are analytic functions of position, so they translate directly into
UFL in terms of :func:`ufl.SpatialCoordinate`.  The boundary source

.. math::  Q_0(x) = \\sum_i \\max(-n(x) \\cdot S_i(x),\\, 0)

needs the outward normal, which is :func:`ufl.FacetNormal` -- see the note in
:class:`BoundaryQ0Source` about how this differs from the legacy behaviour.
"""

import numpy as np
import ufl

__all__ = ["ConeBeam", "SlitBeam", "BoundaryQ0Source"]

#: Guards the 1/distance factors against a source sitting exactly on a mesh
#: point.  Sources are placed well outside the domain, so this never perturbs a
#: physical value; it only stops a degenerate configuration from poisoning the
#: assembled vector with NaNs.
_EPS = 1.0e-30


class ConeBeam:
    """A cone beam light source in 3D.

    Photons are emitted from ``x`` into the cone of half-angle ``theta_max``
    about ``d``, attenuated by ``exp(-mua * r)`` over the distance travelled
    through the coupling medium.

    Parameters
    ----------
    x
        Apex of the cone (source location).
    d
        Direction of the cone axis.  Normalised internally, as the legacy
        ``ConeBeam::set`` did.
    theta_max
        Cone half-angle in radians.
    intensity
        Beam intensity.
    mua
        Absorption coefficient of the coupling medium, in units of 1/L with L
        the length unit of the mesh coordinates.
    """

    def __init__(self, x, d, theta_max, intensity, mua):
        self.x = np.asarray(x, dtype=np.float64).flatten()
        d = np.asarray(d, dtype=np.float64).flatten()
        self.d = d / np.linalg.norm(d)
        self.theta_max = float(theta_max)
        self.cos_theta_max = float(np.cos(theta_max))
        self.intensity = float(intensity)
        self.mua = float(mua)

    def __call__(self, x):
        """Return the UFL vector field S(x) for this beam.

        Parameters
        ----------
        x
            A :func:`ufl.SpatialCoordinate` (or any UFL vector of the same
            shape).
        """
        r = x - ufl.as_vector(self.x)
        dist2 = ufl.dot(r, r) + _EPS
        dist = ufl.sqrt(dist2)
        cos_theta = ufl.dot(r, ufl.as_vector(self.d)) / dist

        magnitude = (
            self.intensity
            / (4.0 * np.pi * dist2 * dist)
            * ufl.exp(-self.mua * dist)
            * cos_theta
        )
        inside = ufl.ge(cos_theta, self.cos_theta_max)

        return ufl.conditional(inside, 1.0, 0.0) * magnitude * r


class SlitBeam:
    """A slit source in 3D, parallel to the z-axis.

    Photons are emitted perpendicularly to the slit and propagate only in the
    x-y plane; illumination is non-zero inside the prism of height ``height``
    centred on ``x`` and within ``theta_max`` of ``d`` in-plane.

    Parameters
    ----------
    x
        Centre of the slit.
    d
        In-plane direction of propagation.  Must be a unit vector perpendicular
        to the z-axis.
    height
        Height of the slit in the z-direction.
    theta_max
        Maximum in-plane angle in radians.
    intensity
        Maximum illumination.
    mua
        Absorption coefficient of the coupling medium (1/L).
    """

    def __init__(self, x, d, height, theta_max, intensity, mua):
        self.x = np.asarray(x, dtype=np.float64).flatten()
        self.d = np.asarray(d, dtype=np.float64).flatten()

        # The legacy C++ asserted these rather than normalising.
        if abs(self.d[-1]) > 1e-16:
            raise ValueError(
                "SlitBeam: direction of propagation must lie in the x-y plane, "
                f"got d = {self.d}"
            )
        if abs(float(self.d @ self.d) - 1.0) > 1e-8:
            raise ValueError(f"SlitBeam: direction must be a unit vector, got d = {self.d}")

        self.half_height = 0.5 * float(height)
        self.theta_max = float(theta_max)
        self.cos_theta_max = float(np.cos(theta_max))
        self.intensity = float(intensity)
        self.mua = float(mua)

    def __call__(self, x):
        """Return the UFL vector field S(x) for this beam."""
        r = x - ufl.as_vector(self.x)
        z_diff = r[2]
        # Rays only propagate in the x-y plane.
        r_xy = ufl.as_vector([r[0], r[1], 0.0])

        dist2 = ufl.dot(r_xy, r_xy) + _EPS
        dist = ufl.sqrt(dist2)
        cos_theta = ufl.dot(r_xy, ufl.as_vector(self.d)) / dist

        magnitude = (
            self.intensity
            / (2.0 * np.pi * dist2)
            * ufl.exp(-self.mua * dist)
            * cos_theta
        )
        inside = ufl.And(
            ufl.le(abs(z_diff), self.half_height),
            ufl.ge(cos_theta, self.cos_theta_max),
        )

        return ufl.conditional(inside, 1.0, 0.0) * magnitude * r_xy


class BoundaryQ0Source:
    """Inward photon flux on the boundary, summed over a collection of beams.

    Evaluates ``Q0 = sum_i max(-n . S_i, 0)``: each beam contributes only where
    it points *into* the domain.

    Notes
    -----
    The legacy ``moby`` implementation computed the normal itself, in
    ``BoundaryNormal::eval``, by iterating over the facets of the current cell
    and keeping whichever exterior facet came last.  That made the value
    ambiguous for cells with more than one exterior facet, and undefined for
    cells with none.  Here the normal is :func:`ufl.FacetNormal`, which inside
    an exterior-facet integral is exactly the outward normal of the facet being
    integrated -- unambiguous by construction.  Expect small differences from
    the legacy pipeline on cells that touch the boundary with several facets.
    """

    def __init__(self, msh):
        self.mesh = msh
        self.sources = []

    def append(self, source):
        """Add a beam.  ``source`` must be callable as ``source(x) -> UFL vector``."""
        self.sources.append(source)
        return self

    def __call__(self):
        """Return the scalar UFL expression for Q0 on exterior facets."""
        if not self.sources:
            raise ValueError("BoundaryQ0Source: no sources appended")

        x = ufl.SpatialCoordinate(self.mesh)
        n = ufl.FacetNormal(self.mesh)

        total = None
        for source in self.sources:
            influx = ufl.max_value(-ufl.dot(n, source(x)), 0.0)
            total = influx if total is None else total + influx

        return total

    def __len__(self):
        return len(self.sources)
