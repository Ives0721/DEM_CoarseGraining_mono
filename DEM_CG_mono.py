"""
Function to convert 3D DEM simulation data into coarse graining field.

NOTE:
    This module is used for a granular system which consists of a single
    type of particles.  The computationally expensive loops are compiled by
    Numba and parallelised over coarse-graining nodes.

    The public workflow is:

        cg = CG_mono_3D(...)
        cg.set_domain(...)
        rho, U, sigma = cg.get_CG_data(points, w)

    where ``points`` is a sequence of 3-vectors (or an ``(M, 3)`` array).
"""

import math
import sys as _sys
from typing import Tuple, Union, Optional, Sequence

import numpy as np
import numba as nb
import numpy.typing as npt


# ====================== #
# === Configurations === #
# ====================== #

# Number of intervals used by the composite Simpson rule for the contact
# weight integral.  The original implementation used 200 intervals (201
# sample points); keeping the same rule makes the results directly
# comparable while avoiding Python/SciPy overhead.
_SIMPSON_INTERVALS = 200

# Numba's on-disk cache is useful for normal imports.  It is disabled when
# the module is executed through an importlib spec that was not registered in
# ``sys.modules`` (as some test scripts do), because Numba cannot reload such
# a dynamically named module when it later tries to read the cache.
_USE_NUMBA_CACHE = __name__ in _sys.modules


# ========================= #
# === Numba subroutines === #
# ========================= #

@nb.njit(inline="always")
def _gaussian_norm_factor(w: float) -> float:
    r"""Return the normalisation coefficient ``V_w``.

    This is the Numba implementation of

    .. math::
        V_w = 2\sqrt{2}\,w^3\pi^{3/2}
        \operatorname{erf}\left(\frac{c\sqrt{2}}{2w}\right)
        - 4c w^2\pi
        \exp\left(-\frac{c^2}{2w^2}\right),

    with cut-off radius ``c = 3 w``.

    Parameters
    ---
    w: float
        Coarse grain width ``w``.
                                  
    Return
    ---
    V_w: float
        The coefficient of Gaussian Coarse Graining function.
    """
    c = 3.0 * w
    root_two = math.sqrt(2.0)
    return (
        math.sqrt(8.0) * math.pi**1.5 * w**3
        * math.erf(c / w / root_two)
        - 4.0 * c * w**2 * math.pi * math.exp(-c * c / (2.0 * w * w))
    )


@nb.njit(inline="always")
def CG_Gaussian(r: npt.NDArray[np.double],
                w: float,
                V_w: float) -> float:
    r"""Gaussian coarse-graining function.

    Parameters
    ---
    r: numpy.NDArray[double]
        Relative position vector, whose shape is ``(3,)``.
    w: float
        Coarse grain width ``w``.
    V_w: float
        The coefficient of the Gaussian coarse-graining function.

    Return
    ---
    W: float
        Average weight.

    Note
    ---
    .. math::
        W(\boldsymbol{r}) =
        \begin{cases}
        \frac{1}{V_w}\exp\left(
        -\frac{\|\boldsymbol{r}\|^2}{2w^2}
        \right), & \|\boldsymbol{r}\| < c,\\
        0, & \text{otherwise},
        \end{cases}

    where the cut-off radius ``c = 3 w``.
    """
    c = 3.0 * w
    c_2 = c * c
    r_norm = r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
    if r_norm < c_2:
        return math.exp(-r_norm / (2.0 * w * w)) / V_w
    return 0.0


@nb.njit(inline="always")
def SIGMA_q_k(mass_i: float,
              W_i: float,
              vel_i: npt.NDArray[np.double],
              U: npt.NDArray[np.double]) -> npt.NDArray[np.double]:
    r"""Calculate the kinetic-stress contribution of ball ``i``.

    ``SIGMA_q_k`` is simply the outer product

    .. math::
        m_i W_i (\boldsymbol{u}_i-\boldsymbol{U}) \otimes (\boldsymbol{u}_i-\boldsymbol{U}).

    The returned object is a 3x3 matrix.  The hot batch kernel below expands
    this outer product into scalar operations to avoid allocating a small
    matrix for every particle.

    Parameters
    ---
    mass_i: float
        Mass of ball i.
    W_i: float
        Weight coefficient of ball i.
    vel_i: numpy.NDArray[double]
        Velocity vector of ball i ``(vel_ix, vel_iy, vel_iz)``, with shape (3,).
    U: numpy.NDArray[double]
        Coarse-grained velocity ``(Ux, Uy, Uz)``, with shape (3,).
    """
    res = np.empty((3, 3), dtype=np.double)
    deltaU = vel_i - U
    for a in range(3):
        for b in range(3):
            res[a, b] = mass_i * W_i * deltaU[a] * deltaU[b]
    return res


@nb.njit(inline="always")
def SIGMA_q_c(F_ij: npt.NDArray[np.double],
              l_ij: npt.NDArray[np.double],
              W_ij: float) -> npt.NDArray[np.double]:
    r"""Calculate the contact-stress contribution of one contact end.

    ``SIGMA_q_c`` is simply the outer product

    .. math::
        \boldsymbol{F}_{ij} \otimes \boldsymbol{l}_{ij} W_{ij}.

    The returned object is a 3x3 matrix.  The hot batch kernel below expands
    this outer product into scalar operations to avoid temporary arrays.

    Parameters
    ---
    F_ij: numpy.NDArray[double]
        Contact force from ball ``i`` to ball ``j``:
        ``(F_xij, F_yij, F_zij)``, with shape (3,).
    l_ij: numpy.NDArray[double]
        Contact vector from ball ``i`` to ball ``j``:
        ``(l_xij, l_yij, l_zij)``, with shape (3,).
    W_ij: float
        Weight coefficient of the contact branch. Calculated by
        :meth:`_contact_weight`.
    """
    res = np.empty((3, 3), dtype=np.double)
    for a in range(3):
        for b in range(3):
            res[a, b] = F_ij[a] * l_ij[b] * W_ij
    return res


@nb.njit(inline="always")
def _distance_dR_xyz(Rx: float, Ry: float, Rz: float,
                     rix: float, riy: float, riz: float,
                     lims: npt.NDArray[np.double],
                     has_periodic: bool,
                     is_periodic: npt.NDArray[np.bool_]) -> tuple[float, float, float]:
    """Return ``R - r_i`` with the minimum-image convention applied.

    The returned vector is the same quantity as in the original code:
    ``dR = R - r_i``.  A component is wrapped only when the corresponding
    axis is marked as periodic.

    Parameters
    ----
    Rx, Ry, Rz: float
        Coarse-grained position of the domain.
    rix, riy, riz: float
        Position of ball i.
    lims: numpy.NDArray[double]
        Boundary limits of the domain, whose shape is `(3, 2)`.
        Each row is the boundary limit of one axis.
    has_periodic: bool
        Whether the domain is periodic in any direction.
    is_periodic: numpy.NDArray[bool]
        Boolean array of shape (3, ).
        Whether each axis is periodic.
    
    Return
    ---
    dR: tuple[float, float, float]
        Distance vector ``(dx, dy, dz)``.
    """
    # Return the nearest periodic image of R - r_i.  Using an explicit modulo 
    # operation (instead of comparing distances to the two box faces) works 
    # for points outside the reference cell as well, and does not depend on R 
    # and r_i having been placed on a particular side.
    dx = Rx - rix
    dy = Ry - riy
    dz = Rz - riz
    if has_periodic:
        if is_periodic[0]:
            length = lims[0, 1] - lims[0, 0]
            dx -= length * math.floor(dx / length + 0.5)
        if is_periodic[1]:
            length = lims[1, 1] - lims[1, 0]
            dy -= length * math.floor(dy / length + 0.5)
        if is_periodic[2]:
            length = lims[2, 1] - lims[2, 0]
            dz -= length * math.floor(dz / length + 0.5)
    return dx, dy, dz


@nb.njit(inline="always")
def _contact_weight(dRx: float, dRy: float, dRz: float,
                    lx: float, ly: float, lz: float,
                    w: float, V_w: float) -> float:
    r"""Integrate the Gaussian weight along one contact branch.

    The original code evaluated

    .. math::
        W_{ij} = \int_0^1
        W(\boldsymbol{r}-\boldsymbol{r}_i+s\boldsymbol{l}_{ij})
        \, \mathrm{d}s

    with a 200-interval composite Simpson rule and SciPy. This function
    uses exactly the same quadrature nodes and weights, but runs entirely in
    compiled Numba code without allocating arrays.
    """
    c = 3.0 * w
    c_2 = c * c
    inv_two_w2 = 0.5 / (w * w)
    inv_V_w = 1.0 / V_w

    h = 1.0 / _SIMPSON_INTERVALS
    total = 0.0

    for k in range(_SIMPSON_INTERVALS + 1):
        s = k * h
        x = dRx + s * lx
        y = dRy + s * ly
        z = dRz + s * lz
        r_2 = x * x + y * y + z * z

        if r_2 < c_2:
            value = math.exp(-r_2 * inv_two_w2) * inv_V_w
        else:
            value = 0.0

        if k == 0 or k == _SIMPSON_INTERVALS:
            total += value
        elif k & 1:
            total += 4.0 * value
        else:
            total += 2.0 * value

    return total * h / 3.0


@nb.njit(inline="always")
def _max_image_shift(radius: float, length: float) -> int:
    """Return a safe integer bound for periodic images inside ``radius``.

    The base displacement returned by :func:`_distance_dR_xyz` is already
    wrapped to ``[-length/2, length/2)``.  Consequently, image shifts
    outside ``[-K, K]`` are farther away than ``radius`` and cannot
    contribute to a compactly supported kernel.
    """
    return int(math.floor(radius / length + 0.5))


@nb.njit(inline="always")
def _periodic_gaussian_weight(dRx: float, dRy: float, dRz: float,
                              w: float, V_w: float,
                              kx: int, ky: int, kz: int,
                              Lx: float, Ly: float, Lz: float) -> float:
    """Sum the Gaussian weights of all periodic images of one particle."""
    c = 3.0 * w
    c_2 = c * c
    inv_two_w2 = 0.5 / (w * w)
    inv_V_w = 1.0 / V_w
    total = 0.0

    # Here, `x,y,z` are shifted for periodicity.
    # If x direction is periodic and in a small box, 
    # then `kx=1`. So `mx=[-1,0,1]`.
    # Otherwise, `kx=0` and `mx=[0]`.
    for mx in range(-kx, kx + 1):
        x = dRx + mx * Lx
        for my in range(-ky, ky + 1):
            y = dRy + my * Ly
            for mz in range(-kz, kz + 1):
                z = dRz + mz * Lz
                r_2 = x * x + y * y + z * z
                if r_2 < c_2:
                    total += math.exp(-r_2 * inv_two_w2) * inv_V_w

    return total


@nb.njit(inline="always")
def _periodic_contact_weight(dRx: float, dRy: float, dRz: float,
                             lx: float, ly: float, lz: float,
                             w: float, V_w: float, reach: float,
                             kx: int, ky: int, kz: int,
                             Lx: float, Ly: float, Lz: float) -> float:
    """Sum a contact's integrated weights over all periodic images."""
    reach_2 = reach * reach
    total = 0.0

    # Here, `x,y,z` are shifted for periodicity.
    # [The same way in `_periodic_gaussian_weight(...)`]
    for mx in range(-kx, kx + 1):
        x = dRx + mx * Lx
        for my in range(-ky, ky + 1):
            y = dRy + my * Ly
            for mz in range(-kz, kz + 1):
                z = dRz + mz * Lz
                if x * x + y * y + z * z < reach_2:
                    total += _contact_weight(
                        x, y, z, lx, ly, lz, w, V_w
                    )

    return total


@nb.njit(parallel=True, cache=_USE_NUMBA_CACHE)
def _compute_cg_batch(points: npt.NDArray[np.double],
                      pos: npt.NDArray[np.double],
                      vel: npt.NDArray[np.double],
                      mass: npt.NDArray[np.double],
                      c_end_id: npt.NDArray[np.intc],
                      c_force: npt.NDArray[np.double],
                      branch_0: npt.NDArray[np.double],
                      branch_1: npt.NDArray[np.double],
                      inflow: npt.NDArray[np.bool_],
                      has_inflow: bool,
                      lims: npt.NDArray[np.double],
                      has_periodic: bool,
                      is_periodic: npt.NDArray[np.bool_],
                      w: float,
                      V_w: float):
    r"""Compiled batch kernel written in numba.

    Each outer iteration handles one coarse-graining point.  Since every
    iteration writes only to its own output entry, ``nb.prange`` provides
    thread-level parallelism without locks or reductions.

    For each point, the density and momentum are

    .. math::
        \rho(\boldsymbol{r}) =
        \sum_i m_i W(\boldsymbol{r} - \boldsymbol{r}_i),

    .. math::
        \boldsymbol{j}(\boldsymbol{r}) =
        \sum_i m_i \boldsymbol{u}_i
        W(\boldsymbol{r} - \boldsymbol{r}_i),

    and the coarse-grained velocity is
    ``U = j / rho``.  The kinetic stress is accumulated as a raw second
    moment and then transformed by the identity

    .. math::
        \sigma_{\alpha\beta}^{(k)}
        = \sum_i m_i W_i (u_{i,\alpha}-U_\alpha) (u_{i,\beta}-U_\beta)
        = \sum_i m_i W_i u_{i,\alpha}u_{i,\beta} - \rho U_\alpha U_\beta.

    The contact stress is

    .. math::
        \sigma_{\alpha\beta}^{(c)}
        = \sum_i\sum_{j \neq i}
        F_{ij,\alpha} l_{ij,\beta}
        \int_0^1
        W(\boldsymbol{r}-\boldsymbol{r}_i + s \boldsymbol{l}_{ij})
        \,\mathrm{d}s.

    The two contact ends are handled separately, exactly as in the
    original implementation.
    """
    n_points = points.shape[0]
    n_particles = pos.shape[0]
    n_contacts = c_force.shape[0]

    rho_out = np.empty(n_points, dtype=np.double)
    U_out = np.empty((n_points, 3), dtype=np.double)
    sigma_out = np.empty((n_points, 3, 3), dtype=np.double)

    c = 3.0 * w
    c_2 = c * c

    # Length of bounding box
    Lx = lims[0, 1] - lims[0, 0]
    Ly = lims[1, 1] - lims[1, 0]
    Lz = lims[2, 1] - lims[2, 0]

    # Image bounds for the particle kernel. The base displacement returned
    # by _distance_dR_xyz is already in the nearest-image cell.
    if is_periodic[0]:
        kx = _max_image_shift(c, Lx)
    else:
        kx = 0
    if is_periodic[1]:
        ky = _max_image_shift(c, Ly)
    else:
        ky = 0
    if is_periodic[2]:
        kz = _max_image_shift(c, Lz)
    else:
        kz = 0

    # A contact branch can enter the Gaussian support even when its ball
    # centre is farther than c from R. The triangle inequality gives the
    # conservative reach c + |l| for each contact end.
    max_branch_2 = 0.0
    for ci in range(n_contacts):
        l2 = (
            branch_0[ci, 0] * branch_0[ci, 0]
            + branch_0[ci, 1] * branch_0[ci, 1]
            + branch_0[ci, 2] * branch_0[ci, 2]
        )
        if l2 > max_branch_2:
            max_branch_2 = l2
        l2 = (
            branch_1[ci, 0] * branch_1[ci, 0]
            + branch_1[ci, 1] * branch_1[ci, 1]
            + branch_1[ci, 2] * branch_1[ci, 2]
        )
        if l2 > max_branch_2:
            max_branch_2 = l2

    contact_reach = c + math.sqrt(max_branch_2)

    if is_periodic[0]:
        ckx = _max_image_shift(contact_reach, Lx)
    else:
        ckx = 0
    if is_periodic[1]:
        cky = _max_image_shift(contact_reach, Ly)
    else:
        cky = 0
    if is_periodic[2]:
        ckz = _max_image_shift(contact_reach, Lz)
    else:
        ckz = 0


    for p in nb.prange(n_points):
        # For each coarse-grained point ...

        Rx = points[p, 0]
        Ry = points[p, 1]
        Rz = points[p, 2]

        # ------------------------------------------------------------------
        # Density, momentum, and raw velocity second moments.
        # ------------------------------------------------------------------
        rho = 0.0
        Jx = 0.0
        Jy = 0.0
        Jz = 0.0

        # These are :math:`sum_i m_i W_i u_{i,a} u_{i,b}`.  Keeping only the six
        # independent components is enough because the tensor is symmetric.
        Mxx = 0.0
        Myy = 0.0
        Mzz = 0.0
        Mxy = 0.0
        Mxz = 0.0
        Myz = 0.0

        for i in range(n_particles):
            # Skip particles not in the flow group.
            if has_inflow and not inflow[i]: continue

            # dR = R - r_i, considering periodic boundaries.
            dRx, dRy, dRz = _distance_dR_xyz(
                Rx, Ry, Rz,
                pos[i, 0], pos[i, 1], pos[i, 2],
                lims, has_periodic, is_periodic
            )

            # The Gaussian has compact support |r| < 3w.  The wrapped
            # displacement is the nearest image, so no other image can be
            # closer; skip the image sum when even this one is outside it.
            r_2 = dRx * dRx + dRy * dRy + dRz * dRz
            if r_2 >= c_2: continue

            # Sum over all periodic images inside the Gaussian support.
            # This is required when a periodic box is narrower than 2*3w.
            W_i = _periodic_gaussian_weight(
                dRx, dRy, dRz, w, V_w,
                kx, ky, kz, Lx, Ly, Lz
            )
            mW = mass[i] * W_i

            vx = vel[i, 0]
            vy = vel[i, 1]
            vz = vel[i, 2]

            # Density (zero order moment) and momentum (first order moment).
            rho += mW
            Jx += mW * vx; Jy += mW * vy; Jz += mW * vz

            # Second order moment (related to kinetic stress tensor).
            Mxx += mW * vx * vx
            Myy += mW * vy * vy
            Mzz += mW * vz * vz
            Mxy += mW * vx * vy
            Mxz += mW * vx * vz
            Myz += mW * vy * vz

        # Coarse-grained velocity U = j / rho.
        if rho != 0.0:
            Ux = Jx / rho
            Uy = Jy / rho
            Uz = Jz / rho
        else:
            # Directly assign zero when no particle found.
            Ux = 0.0; Uy = 0.0; Uz = 0.0
            sigma_out[p] = np.zeros((3, 3), dtype=np.double)

        rho_out[p] = rho
        U_out[p, 0] = Ux
        U_out[p, 1] = Uy
        U_out[p, 2] = Uz

        # Notice: If `rho_out[p]==0`, there's no particles.
        # So the calculation of `sigma_out[p]` is be zero.
        if rho == 0.0: continue

        # Kinetic stress: 
        # .. math::
        #     \sum_{i} m_i W_i (\vec{u}_i - \vec{U}) (\vec{u}_i-\vec{U}) 
        #     = (\sum_{i} m_i W_i \vec{u}_i \otimes \vec{u}_i) - \rho \vec{U} \otimes \vec{U}
        sxx = Mxx - rho * Ux * Ux
        syy = Myy - rho * Uy * Uy
        szz = Mzz - rho * Uz * Uz
        sxy = Mxy - rho * Ux * Uy
        sxz = Mxz - rho * Ux * Uz
        syz = Myz - rho * Uy * Uz

        # The kinetic-stress tensor is symmetric.
        syx = sxy
        szx = sxz
        szy = syz

        # ------------------------------------------------------------------
        # Contact contribution to the stress tensor.
        # ------------------------------------------------------------------
        for ci in range(n_contacts):
            # Get the contact end ball IDs.
            i1 = c_end_id[ci, 0]
            i2 = c_end_id[ci, 1]

            # Contact force from i1 to i2.
            Fx = c_force[ci, 0]
            Fy = c_force[ci, 1]
            Fz = c_force[ci, 2]

            # ---- First end (ball i1) ------------------------------------
            dRx, dRy, dRz = _distance_dR_xyz(
                Rx, Ry, Rz,
                pos[i1, 0], pos[i1, 1], pos[i1, 2],
                lims, has_periodic, is_periodic
            )
            lx = branch_0[ci, 0]
            ly = branch_0[ci, 1]
            lz = branch_0[ci, 2]
            reach = c + math.sqrt(lx * lx + ly * ly + lz * lz)
            if dRx * dRx + dRy * dRy + dRz * dRz < reach * reach:
                W_ij = _periodic_contact_weight(
                    dRx, dRy, dRz, lx, ly, lz,
                    w, V_w, reach, ckx, cky, ckz, Lx, Ly, Lz
                )
                if W_ij != 0.0:
                    # sigma_qc += F_i1,i2 (outer) l_i1 * W.
                    # The contact stress tensor is generally not symmetric,
                    # so all nine components must be kept.
                    sxx += Fx * lx * W_ij
                    sxy += Fx * ly * W_ij
                    sxz += Fx * lz * W_ij
                    syx += Fy * lx * W_ij
                    syy += Fy * ly * W_ij
                    syz += Fy * lz * W_ij
                    szx += Fz * lx * W_ij
                    szy += Fz * ly * W_ij
                    szz += Fz * lz * W_ij

            # ---- Second end (ball i2) -----------------------------------
            dRx, dRy, dRz = _distance_dR_xyz(
                Rx, Ry, Rz,
                pos[i2, 0], pos[i2, 1], pos[i2, 2],
                lims, has_periodic, is_periodic
            )
            lx = branch_1[ci, 0]
            ly = branch_1[ci, 1]
            lz = branch_1[ci, 2]
            reach = c + math.sqrt(lx * lx + ly * ly + lz * lz)
            if dRx * dRx + dRy * dRy + dRz * dRz < reach * reach:
                W_ij = _periodic_contact_weight(
                    dRx, dRy, dRz, lx, ly, lz,
                    w, V_w, reach, ckx, cky, ckz, Lx, Ly, Lz
                )
                if W_ij != 0.0:
                    # sigma_qc += -F_i1,i2 (outer) l_i2 * W.
                    # NOTE: Use negative sign because the action of this
                    # force is reciprocal.
                    sxx += -Fx * lx * W_ij
                    sxy += -Fx * ly * W_ij
                    sxz += -Fx * lz * W_ij
                    syx += -Fy * lx * W_ij
                    syy += -Fy * ly * W_ij
                    syz += -Fy * lz * W_ij
                    szx += -Fz * lx * W_ij
                    szy += -Fz * ly * W_ij
                    szz += -Fz * lz * W_ij

        # Assign final value of stress tensor
        sigma_out[p, 0, 0] = sxx
        sigma_out[p, 0, 1] = sxy
        sigma_out[p, 0, 2] = sxz
        sigma_out[p, 1, 0] = syx
        sigma_out[p, 1, 1] = syy
        sigma_out[p, 1, 2] = syz
        sigma_out[p, 2, 0] = szx
        sigma_out[p, 2, 1] = szy
        sigma_out[p, 2, 2] = szz

    return rho_out, U_out, sigma_out


@nb.njit(parallel=True, cache=_USE_NUMBA_CACHE)
def _get_all_distances(R: npt.NDArray[np.double],
                       pos: npt.NDArray[np.double],
                       lims: npt.NDArray[np.double],
                       has_periodic: bool,
                       is_periodic: npt.NDArray[np.bool_]):
    """Return all minimum-image vectors ``R - r_i`` as an ``(N, 3)`` array.
    """
    n = pos.shape[0]
    out = np.empty((n, 3), dtype=np.double)
    for i in nb.prange(n):
        dx, dy, dz = _distance_dR_xyz(
            R[0], R[1], R[2],
            pos[i, 0], pos[i, 1], pos[i, 2],
            lims, has_periodic, is_periodic
        )
        out[i, 0] = dx
        out[i, 1] = dy
        out[i, 2] = dz
    return out


class CG_mono_3D:
    """Coarse-grain a mono-disperse 3-D DEM particle system.

    The constructor pre-processes the particle/contact arrays once.  Repeated
    calls to :meth:`get_CG_data` then run a parallel Numba kernel over all
    requested coarse-graining points.
    """

    def __init__(self,
                 rho: float,
                 pos: npt.NDArray[np.double],
                 vel: npt.NDArray[np.double],
                 radius: npt.NDArray[np.double],
                 ball_id: npt.NDArray[np.int_],
                 contact_force: npt.NDArray[np.double],
                 contact_branch: npt.NDArray[np.double],
                 contact_end_ball: npt.NDArray[np.int_],
                 in_flow: Optional[npt.NDArray[np.bool_]] = None,
                 dp: Optional[float] = None) -> None:
        """
        Parameters
        ---
        rho: float
            Density of all particles.
        pos: numpy.NDArray[double]
            Position vector, whose shape is ``(particle_num, 3)``.
        vel: numpy.NDArray[double]
            Velocity vector, whose shape is ``(particle_num, 3)``.
        radius: numpy.NDArray[double]
            Radius list, whose shape is ``(particle_num,)``.
        ball_id: numpy.NDArray[int]
            ID number of all balls, whose shape is ``(particle_num,)``.
        contact_force: numpy.NDArray[double]
            Contact force list, whose shape is ``(contact_num, 3)``.
        contact_branch: numpy.NDArray[double]
            List of contact branch vectors, whose shape is
            ``(contact_num, 3)``.  Each row points from the first contact
            end ball to the second contact end ball.
        contact_end_ball: numpy.NDArray[int]
            List of contacted ball-ID pairs, whose shape is
            ``(contact_num, 2)``.
        in_flow: numpy.NDArray[np.bool_], optional
            Mask array of ball-in-flow, whose shape is ``(particle_num,)``.
        dp: float, optional
            Mean diameter of all particles.
            Calculated from ``radius`` if not provided.

        Note
        ---
        1. Take the ``i``-th ball for example, its ball ID is ``ball_id[i]``.
           Its radius and velocity are ``radius[i]`` and ``vel[i, :]``, 
           respectively.  Note that ``ball_id[i]`` is not
           necessarily equal to ``i``.
        2. For the ``j``-th contact, the IDs of the two contacted balls are
           ``b1 = contact_end_ball[j, 0]`` and
           ``b2 = contact_end_ball[j, 1]``.
        """
        # Store contiguous arrays.  Numba can use these directly without
        # hidden copies or Python-level boxing.

        # Position vector
        self.pos = np.ascontiguousarray(pos, dtype=np.double)

        # Velocity vector
        self.vel = np.ascontiguousarray(vel, dtype=np.double)

        # Ball radius
        self.radius = np.ascontiguousarray(radius, dtype=np.double)

        # Ball id in PFC
        self._id = np.ascontiguousarray(ball_id)

        # Contact force
        self.c_force = np.ascontiguousarray(contact_force, dtype=np.double)

        # Contact branch
        self.c_branch = np.ascontiguousarray(contact_branch, dtype=np.double)

        # Contact end ball tuple
        self.c_ends = np.ascontiguousarray(contact_end_ball)

        self.particle_num = self.pos.shape[0]
        self.contact_num = self.c_force.shape[0]

        if self.pos.shape != (self.particle_num, 3):
            raise ValueError("`pos` must have shape (particle_num, 3)")
        if self.vel.shape != (self.particle_num, 3):
            raise ValueError("`vel` must have shape (particle_num, 3)")
        if self.radius.shape != (self.particle_num,):
            raise ValueError("`radius` must have shape (particle_num,)")
        if self._id.shape != (self.particle_num,):
            raise ValueError("`ball_id` must have shape (particle_num,)")
        if self.c_force.shape != (self.contact_num, 3):
            raise ValueError("`contact_force` must have shape (contact_num, 3)")
        if self.c_branch.shape != (self.contact_num, 3):
            raise ValueError("`contact_branch` must have shape (contact_num, 3)")
        if self.c_ends.shape != (self.contact_num, 2):
            raise ValueError("`contact_end_ball` must have shape (contact_num, 2)")

        # Ball density. The system is mono-disperse and rho is constant.
        self.rho = float(rho)

        # Optional ball-in-flow mask.
        if in_flow is None:
            self.inflow = None
            self._has_inflow = False
        else:
            self.inflow = np.ascontiguousarray(in_flow, dtype=np.bool_)
            if self.inflow.shape != (self.particle_num,):
                raise ValueError("`in_flow` must have shape (particle_num,)")
            self._has_inflow = True

        # Mean particle diameter.
        self.dp = (
            2.0 * float(np.mean(self.radius))
            if dp is None else float(dp)
        )

        # Mass array.
        self.mass = 4.0 / 3.0 * np.pi * self.radius**3 * self.rho

        # => Ball-ID position array.
        #    For example, `self.c_end_id[j,0]` corresponds to the first end
        #    ball of `j`-th contact (whose ID is `self.c_ends[j,0]`).
        #    And we have `self.c_ends[j,0] = self._id[self.c_end_id[j,0]]`.
        #
        # Efficiently map contact-end ball IDs to row indices of the
        # particle arrays.  The original implementation used a Python list
        # of O(particle_num) ``np.where`` calls per contact, which is
        # prohibitively expensive for large contact sets.
        order = np.argsort(self._id)
        sorted_ids = self._id[order]
        positions = np.searchsorted(sorted_ids, self.c_ends)
        if (
            np.any(positions >= self.particle_num)
            or np.any(sorted_ids[positions] != self.c_ends)
        ):
            raise ValueError("`contact_end_ball` contains an unknown ball ID")
        self.c_end_id = np.ascontiguousarray(
            order[positions], dtype=np.intc
        )

        # Real contact branch vectors, pointing from the contact point to
        # each ball centre.
        self.contact_norm, self.branch_vector_list = self._get_branch_vector()

        # Domain configuration, should be initializeed by :meth:`set_domain`.
        self._domain_init = False
        self._hasPeriodic = False
        self._lims = np.zeros((3, 2), dtype=np.double)
        self._isPeriodic = np.zeros(3, dtype=np.bool_)

        # Legacy search-width coefficient, retained for API compatibility.
        # Periodic images are enumerated from the exact support radius 3w.
        self._MAX_width = 7.0
        pass

    def set_domain(self,
                   xlim: Tuple[float, float],
                   ylim: Tuple[float, float],
                   zlim: Tuple[float, float],
                   periodic_flag: Tuple[bool, bool, bool]) -> None:
        """Set the cuboid domain used for periodic-image distances.

        Parameters
        ---
        xlim, ylim, zlim: (float, float)
            ``(min, max)`` bounds of each coordinate.
        periodic_flag: (bool, bool, bool)
            Whether each axis is periodic.

        Notes
        ---
        Along a periodic axis the limits must describe exactly one period.
        The particle coordinates may start anywhere in the periodic
        direction, but their total extent must fit in that period.  A
        common configuration error is to pass the half-width of the
        simulation box; this is rejected instead of silently producing
        non-periodic density artefacts.
        """
        if self._domain_init is True:
            raise ValueError("Domain have already set.")

        # NOTE: In the previous version, have actually made a mistake of
        # forgetting recheck everything. So I add them at this time.
        periodic = np.ascontiguousarray(periodic_flag, dtype=np.bool_)
        if periodic.shape != (3,):
            raise ValueError("`periodic_flag` must contain three values")

        lims = np.ascontiguousarray([
            (min(*xlim), max(*xlim)),
            (min(*ylim), max(*ylim)),
            (min(*zlim), max(*zlim)),
        ], dtype=np.double)

        # Check the length of the bounding box. If smaller than the range of
        # input particles, then raise error to remind me.
        for axis in range(3):
            length = lims[axis, 1] - lims[axis, 0]
            if periodic[axis] and length <= 0.0:
                raise ValueError("A periodic axis must have positive length")
            if periodic[axis] and self.particle_num > 0:
                coord = self.pos[:, axis]
                span = float(coord.max() - coord.min())
                scale = max(
                    1.0, float(length), float(np.max(np.abs(coord)))
                )
                tol = 1.0e-9 * scale
                if span > length + tol:
                    raise ValueError(
                        "Particles span {:.12g} along periodic axis {}, "
                        "but the declared period is {:.12g}; pass the "
                        "full period to `set_domain`, not its half-width."
                        .format(span, axis, length)
                    )

        self._lims = lims
        self._isPeriodic = periodic
        self._hasPeriodic = bool(np.any(periodic))
        self._domain_init = True

    def get_CG_data(self,
                    R: Union[
                        npt.NDArray[np.double],
                        Sequence[npt.NDArray[np.double]]
                    ],
                    w: float):
        r"""Get coarse-graining data at one or many centre points.

        Parameters
        ---
        R: sequence of numpy.NDArray[double] | numpy.NDArray[double]
            Coarse-graining centre(s).  A list/tuple of length-3 vectors is
            preferred for the batch interface.  An ``(M, 3)`` array is also
            accepted.  For backward compatibility, a single ``(3,)`` vector
            returns one scalar/vector/tensor result.
        w: float
            Coarse-graining width.

        Return
        ---
        rho: float | numpy.NDArray[double]
            Coarse-grained density.  Batch output has shape ``(M,)``.
        U: numpy.NDArray[double]
            Coarse-grained velocity.  Batch output has shape ``(M, 3)``.
        sigma: numpy.NDArray[double]
            Coarse-grained stress tensor.  Batch output has shape
            ``(M, 3, 3)``.

        Notes
        ---
        The calculation is fully vectorised over points by a parallel Numba
        kernel.  The relevant formulae are

        .. math::
            \rho(\boldsymbol{r}) = \sum_i m_i
            W(\boldsymbol{r}-\boldsymbol{r}_i),

        .. math::
            \boldsymbol{U}(\boldsymbol{r}) =
            \frac{\sum_i m_i \boldsymbol{u}_i
            W(\boldsymbol{r}-\boldsymbol{r}_i)}{\rho},

        .. math::

            \sigma_{\alpha\beta}^{(k)} =
            \sum_i m_i (u_{i,\alpha}-U_\alpha)
            (u_{i,\beta}-U_\beta)
            W(\boldsymbol{r}-\boldsymbol{r}_i),

        .. math::
            \sigma_{\alpha\beta}^{(c)} =
            \sum_i\sum_{j\neq i}F_{ij,\alpha}
            l_{ij,\beta} \int_0^1
            W(\boldsymbol{r}-\boldsymbol{r}_i + s \boldsymbol{l}_{ij})
            \,\mathrm{d}s,

        and stress tensor :math:`\sigma = \sigma^{(k)} + \sigma^{(c)}`.

        On periodic axes, each particle and contact end is summed over all
        periodic images whose support overlaps the coarse-graining point.
        """
        if not self._domain_init:
            raise RuntimeError(
                "`self.set_domain` must be called before `get_CG_data`."
            )
        if w <= 0:
            raise ValueError("`w` must be positive.")

        # Accept a single vector as well as a batch.  Using np.asarray on a
        # list of 3-vectors gives the desired (M, 3) array.
        R_arr = np.asarray(R, dtype=np.double)
        single_point = False
        if R_arr.ndim == 1:
            if R_arr.shape != (3,):
                raise ValueError("A single coarse-graining point must have shape (3,)")
            R_arr = R_arr.reshape(1, 3)
            single_point = True
        elif R_arr.ndim != 2 or R_arr.shape[1] != 3:
            raise ValueError(
                "`R` must be a (3,) vector or an (M, 3) array/list of vectors"
            )
        R_arr = np.ascontiguousarray(R_arr, dtype=np.double)

        V_w = self.get_CG_factors(w)

        rho, U, sigma = _compute_cg_batch(
            R_arr,
            self.pos,
            self.vel,
            self.mass,
            self.c_end_id,
            self.c_force,
            self.branch_vector_list[0],
            self.branch_vector_list[1],
            self.inflow if self.inflow is not None else np.empty(0, dtype=np.bool_),
            self._has_inflow,
            self._lims,
            self._hasPeriodic,
            self._isPeriodic,
            float(w),
            V_w,
        )

        if single_point:
            return float(rho[0]), U[0].copy(), sigma[0].copy()

        return rho, U, sigma

    # ========================== #
    # === Auxiliary functions === #
    # ========================== #
    def get_distance(self,
                     R: npt.NDArray[np.double]) -> npt.NDArray[np.double]:
        """Return minimum-image vectors ``R - r_i`` for all particles.
        """
        R_arr = np.ascontiguousarray(R, dtype=np.double)
        if R_arr.shape != (3,):
            raise ValueError("`R` must have shape (3,)")
        return _get_all_distances(
            R_arr,
            self.pos,
            self._lims,
            self._hasPeriodic,
            self._isPeriodic,
        )

    @property
    def search_width_coef(self) -> float:
        """Legacy coefficient of the search radius.

        It is retained for API compatibility and must remain larger than
        the Gaussian cut-off coefficient (3.0).  Periodic images are now
        enumerated from the exact compact support ``3*w``, so this setting
        no longer controls correctness.
        """
        return self._MAX_width

    @search_width_coef.setter
    def search_width_coef(self, value: float) -> None:
        value = float(value)
        if value <= 0:
            raise ValueError("`search_width_coef` should be positive")
        if value <= 3:
            raise ValueError(
                "`search_width_coef` should be larger than the cut-off "
                "width coefficient (3.0)"
            )
        self._MAX_width = value

    def get_CG_factors(self, w: float) -> float:
        """Calculate the coefficient ``V_w`` of the Gaussian weight."""
        return _gaussian_norm_factor(float(w))

    def _get_branch_vector(
        self
    ) -> Tuple[npt.NDArray[np.double],
               Tuple[npt.NDArray[np.double],
                     npt.NDArray[np.double]]]:
        """Calculate real contact branch vectors.

        ``self.c_branch`` only stores the centre-to-centre distance vector.
        The actual branch vector used by the contact-stress integral points
        from the contact point to each ball centre.

        Returns
        ---
        N: numpy.NDArray[double]
            Normal direction vector (from i to j).
        [l_i, l_j]: list[numpy.NDArray[double]]
            Distance vector from the contact point to ball ``i``
            and to ball ``j``, respectively.
        """
        id_i = self.c_end_id[:, 0]
        id_j = self.c_end_id[:, 1]
        r_i = self.radius[id_i]
        r_j = self.radius[id_j]

        # Distance of the two spherical centres (from i to j).
        l_ij = self.c_branch
        l_norm = np.linalg.norm(l_ij, axis=1)
        if np.any(l_norm == 0.0):
            raise ValueError("A contact branch vector has zero length")

        N = l_ij / l_norm[:, None]
        """Normal direction vector (from i to j)"""

        delta = r_i + r_j - l_norm
        l_i = -N * (r_i - delta / 2.0)[:, None]
        l_j = N * (r_j - delta / 2.0)[:, None]

        return N, (np.ascontiguousarray(l_i), np.ascontiguousarray(l_j))
