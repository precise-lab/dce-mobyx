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

__all__ = [
    "ConeBeam",
    "SlitBeam",
    "SlitGaussianBeam",
    "SlitDivergentBeam",
    "BoundaryQ0Source",
]

#: Guards the 1/distance factors against a source sitting exactly on a mesh
#: point.  Sources are placed well outside the domain, so this never perturbs a
#: physical value; it only stops a degenerate configuration from poisoning the
#: assembled vector with NaNs.
_EPS = 1.0e-30

#: Lower clamp on the along-beam distance of a diverging slit, whose field
#: carries 1/s and t/s factors.  Large enough that the clamped reciprocal stays
#: a tame finite number rather than overflowing.
_SMALL = 1.0e-12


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


class SlitGaussianBeam:
    """A collimated slit beam with a Gaussian transverse profile.

    This is the source model that corresponds to an MCX ``srctype="pattern"``
    launch over a rectangle whose weights are uniform along the slit and
    Gaussian across it: photons leave the source plane **collimated** along
    ``d``, so the irradiance does not fall off with distance -- it is attenuated
    only by absorption in the coupling medium.

    .. math::

       S(x) = I_0 \\,
              \\exp\\!\\left(-\\frac{t^2}{2\\sigma^2}\\right)\\,
              \\exp(-\\mu_a s)\\; \\hat d ,
       \\qquad |z - z_s| \\le H/2, \\quad s > 0

    where :math:`s = (x - x_s)\\cdot\\hat d` is the distance travelled from the
    source plane and :math:`t = (x - x_s)\\cdot\\hat p` is the in-plane offset
    from the slit axis (:math:`\\hat p = \\hat z \\times \\hat d`).

    Contrast with :class:`SlitBeam`, which models a *diverging* line source with
    a :math:`1/(2\\pi s^2)` falloff and a hard angular cutoff.  That geometry
    does not correspond to any MCX source type, and its falloff is dimensionally
    wrong for a line source besides (a line radiating into 3D falls off as
    :math:`1/s`, not :math:`1/s^2`).  Prefer this class when matching MCX.

    Parameters
    ----------
    x
        A point on the slit axis, in the source plane.
    d
        Propagation direction.  Must be a unit vector perpendicular to the
        z-axis, so that the slit itself is parallel to z.
    height
        Length of the slit along z.
    sigma
        Standard deviation of the Gaussian profile across the slit, in the same
        length units as the mesh.
    intensity
        Peak irradiance :math:`I_0`, i.e. the value at :math:`t = 0, s = 0`.
    mua
        Absorption coefficient of the coupling medium (1/L).  Scattering in the
        coupling medium is neglected, as it is for water.

    Notes
    -----
    The total power through the source plane is
    ``intensity * sigma * sqrt(2*pi) * height``; :meth:`normalised_intensity`
    returns the ``intensity`` that makes it unity, which is what you want when
    comparing against an MCX run normalised per unit launched energy.
    """

    def __init__(self, x, d, height, sigma, intensity, mua):
        self.x = np.asarray(x, dtype=np.float64).flatten()
        self.d = np.asarray(d, dtype=np.float64).flatten()

        if abs(self.d[-1]) > 1e-12:
            raise ValueError(
                "SlitGaussianBeam: the slit must be parallel to the z-axis, so "
                f"the propagation direction must lie in the x-y plane; got d = {self.d}"
            )
        norm = float(np.linalg.norm(self.d))
        if abs(norm - 1.0) > 1e-8:
            raise ValueError(
                f"SlitGaussianBeam: direction must be a unit vector, got |d| = {norm}"
            )
        if sigma <= 0:
            raise ValueError(f"SlitGaussianBeam: sigma must be positive, got {sigma}")

        # In-plane unit normal to the propagation direction: p = z x d
        self.p = np.array([-self.d[1], self.d[0], 0.0])

        self.half_height = 0.5 * float(height)
        self.sigma = float(sigma)
        self.intensity = float(intensity)
        self.mua = float(mua)

    @staticmethod
    def normalised_intensity(height, sigma):
        """Peak intensity giving unit total power through the source plane."""
        return 1.0 / (float(height) * float(sigma) * np.sqrt(2.0 * np.pi))

    def total_power(self):
        """Total power through the source plane (before any attenuation)."""
        return (
            self.intensity * 2.0 * self.half_height * self.sigma * np.sqrt(2.0 * np.pi)
        )

    def __call__(self, x):
        """Return the UFL vector field S(x) for this beam."""
        r = x - ufl.as_vector(self.x)
        s = ufl.dot(r, ufl.as_vector(self.d))  # along the beam
        t = ufl.dot(r, ufl.as_vector(self.p))  # across the slit
        z_diff = r[2]

        magnitude = (
            self.intensity
            * ufl.exp(-t * t / (2.0 * self.sigma * self.sigma))
            * ufl.exp(-self.mua * s)
        )
        # Downstream of the source plane, and within the slit's z-extent.
        inside = ufl.And(
            ufl.le(abs(z_diff), self.half_height),
            ufl.gt(s, 0.0),
        )

        return ufl.conditional(inside, 1.0, 0.0) * magnitude * ufl.as_vector(self.d)


class SlitDivergentBeam:
    r"""A slit of zero width whose spot is produced by an angular spread.

    This is the source model that corresponds to an MCX ``srctype="slit"``
    launch with ``srcparam2 = [sigma, 0, 0, 0]``: photons leave a *line* along
    z, collimated along ``d`` apart from a Gaussian spread of the launch slope
    across the slit, and none along it.  The illuminated width therefore grows
    linearly with distance instead of staying fixed, which is what
    :class:`SlitGaussianBeam` assumes.

    Geometry.  Write :math:`s = (x - x_s)\cdot\hat d` for the distance along
    the beam axis, :math:`t = (x - x_s)\cdot\hat p` for the offset across the
    slit (:math:`\hat p = \hat z \times \hat d`), and :math:`u = t/s`.  Rays
    do not mix in z, so the ray through a point left the slit at that point's
    own height with slope exactly :math:`u`, having travelled
    :math:`\sqrt{s^2 + t^2}` -- simply its distance from the slit line.  Its
    direction is :math:`\hat v = (\hat d + u\hat p)/\sqrt{1+u^2}`.

    The energy flux vector is then

    .. math::

       S(x) = \frac{P}{H}\,
              \frac{g_\sigma(u)}{s}\,
              \exp\!\left(-\mu_a\sqrt{s^2+t^2}\right)
              \left(\hat d + u\,\hat p\right),
       \qquad |z - z_s| \le H/2, \quad s > 0

    with :math:`g_\sigma` the unit Gaussian of standard deviation
    :math:`\sigma`.  The factor :math:`\sqrt{1+u^2}` that lengthens an
    off-axis ray's path cancels against the one that normalises
    :math:`\hat d + u\hat p`, which is why it does not appear.  The transverse
    profile at distance :math:`s` is a Gaussian of standard deviation
    :math:`\sigma s`, and the flux through any plane normal to :math:`\hat d`
    integrates to :math:`P` before attenuation.

    Contrast with :class:`SlitBeam`, which also diverges but with a
    :math:`1/(2\pi s^2)` falloff and a hard angular cutoff.  That falloff is
    dimensionally wrong for a line source -- a line radiating into 3D falls off
    as :math:`1/s` -- and the hard cutoff matches no MCX source type.

    Parameters
    ----------
    x
        Centre of the slit.
    d
        Mean propagation direction.  Must be a unit vector perpendicular to the
        z-axis, so that the slit itself is parallel to z.
    height
        Length of the slit along z.
    divergence
        Standard deviation of the launch *slope* :math:`\tan\theta` across the
        slit.  This is dimensionless, and is exactly MCX's ``srcparam2[0]``.
        Use :meth:`divergence_from_theta_1e2` to get it from a quoted
        :math:`1/e^2` half-angle.
    power
        Total power radiated by the slit, before attenuation.
    mua
        Absorption coefficient of the coupling medium (1/L).  Scattering in the
        coupling medium is neglected, as it is for water.

    Notes
    -----
    There is no ``normalised_intensity`` counterpart to
    :meth:`SlitGaussianBeam.normalised_intensity`: a line source has no finite
    peak irradiance, so the beam is parametrised by its total power directly.
    """

    def __init__(self, x, d, height, divergence, power, mua):
        self.x = np.asarray(x, dtype=np.float64).flatten()
        self.d = np.asarray(d, dtype=np.float64).flatten()

        if abs(self.d[-1]) > 1e-12:
            raise ValueError(
                "SlitDivergentBeam: the slit must be parallel to the z-axis, so "
                f"the propagation direction must lie in the x-y plane; got d = {self.d}"
            )
        norm = float(np.linalg.norm(self.d))
        if abs(norm - 1.0) > 1e-8:
            raise ValueError(
                f"SlitDivergentBeam: direction must be a unit vector, got |d| = {norm}"
            )
        if divergence <= 0:
            raise ValueError(
                f"SlitDivergentBeam: divergence must be positive, got {divergence}"
            )
        if height <= 0:
            raise ValueError(f"SlitDivergentBeam: height must be positive, got {height}")

        # In-plane unit normal to the propagation direction: p = z x d
        self.p = np.array([-self.d[1], self.d[0], 0.0])

        self.height = float(height)
        self.half_height = 0.5 * float(height)
        self.divergence = float(divergence)
        self.power = float(power)
        self.mua = float(mua)

    @staticmethod
    def divergence_from_theta_1e2(theta):
        """Slope standard deviation giving a 1/e^2 half-angle of ``theta``.

        A Gaussian in the slope, ``p(u) = exp(-u^2 / 2 sigma^2)``, falls to
        1/e^2 of its peak at ``u = 2 sigma``, so ``sigma = tan(theta) / 2``.
        """
        return 0.5 * float(np.tan(theta))

    def theta_1e2(self):
        """Half-angle at which the angular profile has fallen to 1/e^2."""
        return float(np.arctan(2.0 * self.divergence))

    def spot_sigma(self, distance):
        """Transverse standard deviation of the spot at ``distance`` from the slit."""
        return self.divergence * float(distance)

    def total_power(self):
        """Total power radiated by the slit (before any attenuation)."""
        return self.power

    def __call__(self, x):
        """Return the UFL vector field S(x) for this beam."""
        r = x - ufl.as_vector(self.x)
        s = ufl.dot(r, ufl.as_vector(self.d))  # along the beam
        t = ufl.dot(r, ufl.as_vector(self.p))  # across the slit
        z_diff = r[2]

        # The source sits well outside the domain, so s is never small in
        # practice; the guard only keeps a degenerate placement from putting
        # infinities into the assembled vector through the 1/s and t/s factors.
        s_pos = ufl.conditional(ufl.gt(s, _SMALL), s, _SMALL)
        u = t / s_pos
        dist = ufl.sqrt(s * s + t * t)  # distance from the slit line

        g = ufl.exp(-u * u / (2.0 * self.divergence**2)) / (
            self.divergence * np.sqrt(2.0 * np.pi)
        )
        magnitude = (
            self.power / self.height * g / s_pos * ufl.exp(-self.mua * dist)
        )
        direction = ufl.as_vector(self.d) + u * ufl.as_vector(self.p)

        # Downstream of the slit, and within the slit's z-extent.
        inside = ufl.And(
            ufl.le(abs(z_diff), self.half_height),
            ufl.gt(s, 0.0),
        )

        return ufl.conditional(inside, 1.0, 0.0) * magnitude * direction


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
