"""Robin (partial-current) boundary condition for the diffusion approximation.

The ``moby`` pipeline assumes the medium outside the tissue is index-matched,
giving the familiar

.. math::  D\\,\\partial_\\nu \\phi + \\tfrac{1}{2}\\phi = \\tfrac{1}{2} Q_0 .

When the outside medium has a different refractive index -- water against mouse
tissue, say -- part of the diffuse flux reaching the surface is reflected back
in, and the coefficient changes.  Writing the diffuse partial currents at the
boundary (with :math:`\\nu` the **outward** normal)

.. math::
   J^- = \\tfrac{\\phi}{4} + \\tfrac{D}{2}\\partial_\\nu\\phi, \\qquad
   J^+ = \\tfrac{\\phi}{4} - \\tfrac{D}{2}\\partial_\\nu\\phi,

and imposing that the inward diffuse flux is the externally incident flux
:math:`S` plus the internally reflected part, :math:`J^- = S + R_{\\rm eff}J^+`,
gives

.. math::
   D\\,\\partial_\\nu\\phi + \\frac{\\phi}{2A} = \\frac{2S}{1 + R_{\\rm eff}},
   \\qquad A = \\frac{1 + R_{\\rm eff}}{1 - R_{\\rm eff}} .

:math:`A = 1` recovers the index-matched case.

:math:`R_{\\rm eff}` is the angle-averaged Fresnel reflectance combination of
Haskell et al. (1994), computed here by direct quadrature of the Fresnel
coefficients rather than via the usual polynomial fit; :func:`effective_reflection`
can report both so the fit can be checked.

References
----------
Haskell et al., "Boundary conditions for the diffusion equation in radiative
transfer", JOSA A 11(10), 1994.
Schweiger et al., "The finite element method for the propagation of light in
scattering media: boundary and source conditions", Med. Phys. 22(11), 1995.
"""

import numpy as np

__all__ = [
    "fresnel_reflectance",
    "effective_reflection",
    "robin_coefficient",
]


def fresnel_reflectance(n_in, n_out, theta):
    """Unpolarised Fresnel reflectance for light hitting the interface from inside.

    Parameters
    ----------
    n_in, n_out
        Refractive indices of the inner (tissue) and outer (coupling) media.
    theta
        Angle of incidence from the surface normal, in radians.  Array-like.

    Returns
    -------
    numpy.ndarray
        Reflectance in ``[0, 1]``; exactly 1 beyond the critical angle.
    """
    theta = np.asarray(theta, dtype=np.float64)
    n = n_in / n_out

    sin_t = n * np.sin(theta)
    tir = sin_t >= 1.0  # total internal reflection

    # cos of the transmitted angle, guarded against the TIR branch
    cos_t = np.sqrt(np.clip(1.0 - np.where(tir, 0.0, sin_t) ** 2, 0.0, None))
    cos_i = np.cos(theta)

    rs = (n_in * cos_i - n_out * cos_t) / (n_in * cos_i + n_out * cos_t)
    rp = (n_in * cos_t - n_out * cos_i) / (n_in * cos_t + n_out * cos_i)
    r = 0.5 * (rs**2 + rp**2)

    return np.where(tir, 1.0, r)


def effective_reflection(n_in, n_out, n_quad=20001, polynomial=False):
    """Effective reflection coefficient ``R_eff`` at a refractive-index mismatch.

    .. math::
       R_\\phi = \\int_0^{\\pi/2} 2\\sin\\theta\\cos\\theta\\, R_F\\,d\\theta,
       \\qquad
       R_j = \\int_0^{\\pi/2} 3\\sin\\theta\\cos^2\\theta\\, R_F\\,d\\theta,
       \\qquad
       R_{\\rm eff} = \\frac{R_\\phi + R_j}{2 - R_\\phi + R_j}

    Parameters
    ----------
    n_in, n_out
        Inner and outer refractive indices.
    n_quad
        Number of quadrature points for the angular integrals.
    polynomial
        If ``True``, return the Groenhuis/Egan-Hilgeman polynomial fit
        ``R_eff = -1.440/n^2 + 0.710/n + 0.668 + 0.0636 n`` (``n = n_in/n_out``)
        instead of the quadrature.  Provided for cross-checking; the fit was
        derived for an index-matched-to-air range and drifts outside it.
    """
    if polynomial:
        n = n_in / n_out
        return -1.440 / n**2 + 0.710 / n + 0.668 + 0.0636 * n

    theta = np.linspace(0.0, 0.5 * np.pi, n_quad)
    r_f = fresnel_reflectance(n_in, n_out, theta)

    r_phi = np.trapezoid(2.0 * np.sin(theta) * np.cos(theta) * r_f, theta)
    r_j = np.trapezoid(3.0 * np.sin(theta) * np.cos(theta) ** 2 * r_f, theta)

    return (r_phi + r_j) / (2.0 - r_phi + r_j)


def robin_coefficient(n_in, n_out, **kwargs):
    """Return ``(A, R_eff)`` for the Robin boundary condition.

    The boundary terms of the weak form are then

    ``+ (1/(2A)) * phi * v * ds``  on the left-hand side, and
    ``+ (2/(1 + R_eff)) * S * v * ds``  on the right, with ``S`` the incident
    irradiance normal to the surface.

    With ``n_in == n_out`` this gives ``A = 1``, ``R_eff = 0``, i.e. the
    index-matched ``0.5 * phi * v * ds`` the legacy pipeline uses.
    """
    r_eff = effective_reflection(n_in, n_out, **kwargs)
    return (1.0 + r_eff) / (1.0 - r_eff), r_eff
